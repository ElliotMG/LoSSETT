"""Reference global spherical LES filtering and transfer decomposition."""

import argparse
from pathlib import Path

import numpy as np
import xarray as xr

from lossett.calc.compute_group_increments import _open_velocity, _solid_angles
from lossett.calc.group_filter import group_filter_shell, les_transfer_decomposition
from lossett.calc.group_increments import full_velocity_gradient, hydrostatic_radius, latlon_shell_fields
from lossett.calc.transfer_orientation import les_transfer_orientation


def les_dataset(
    ds, *, time_index, level_dim, coordinate_type, coordinate_unit, radii,
    reference_density=None, gravity=None, heat_time=None, mollifier_scale=None,
    normalization="none", quadrature_tolerance=0.01,
):
    """Filter global shells, then differentiate filtered velocity in three dimensions.

    Pressure is converted hydrostatically using the supplied reference profile;
    fields on pressure surfaces are treated as fields on reference-radius shells.
    The implementation is a costly all-pairs reference, not a production backend.
    """
    units = {"height": {"m": 1.}, "pressure": {"Pa": 1., "hPa": 100.}}
    if coordinate_type not in units or coordinate_unit not in units[coordinate_type]:
        raise ValueError("coordinate unit must be m for height or Pa/hPa for pressure")
    if level_dim not in ds.dims or "time" not in ds.dims:
        raise ValueError("input requires time and the selected level dimension")
    aliases = {"pa": "Pa", "hpa": "hPa", "mbar": "hPa", "millibar": "hPa",
               "millibars": "hPa", "m": "m", "meter": "m", "metre": "m",
               "meters": "m", "metres": "m"}
    declared = str(ds[level_dim].attrs.get("units", "")).strip().lower()
    if declared in aliases and aliases[declared] != coordinate_unit:
        raise ValueError("coordinate unit conflicts with input metadata")
    selected = ds.isel(time=time_index)
    if any(name not in selected or set(selected[name].dims) != {level_dim, "latitude", "longitude"}
           for name in ("u", "v", "w")):
        raise ValueError("velocity variables must have level, latitude and longitude dimensions")
    for name in ("u", "v", "w"):
        velocity_unit = str(selected[name].attrs.get("units", "")).replace(" ", "").lower()
        if velocity_unit and velocity_unit not in {"m/s", "ms-1", "ms^-1", "ms**-1", "ms**(-1)", "m.s-1"}:
            raise ValueError(f"{name} units must describe velocity in m/s, not {velocity_unit!r}")
    coord = np.asarray(selected[level_dim].values, dtype=float) * units[coordinate_type][coordinate_unit]
    radius = np.asarray(radii, dtype=float)
    if (coord.ndim != 1 or coord.size < 3 or radius.shape != coord.shape
            or not np.all(np.isfinite(coord)) or not np.all(np.isfinite(radius)) or np.any(radius <= 0)
            or not (np.all(np.diff(coord) > 0) or np.all(np.diff(coord) < 0))):
        raise ValueError("coordinate and radii must be finite ordered profiles with at least three levels")
    rho = None
    if coordinate_type == "height":
        if reference_density is not None or gravity is not None:
            raise ValueError("reference density and gravity are only used for pressure coordinates")
        if not np.allclose(np.diff(coord), np.diff(radius), rtol=1e-9, atol=1e-8):
            raise ValueError("height and radii must increase together by the same amount")
        derivative_factor = np.ones_like(coord)
    else:
        if reference_density is None or gravity is None:
            raise ValueError("pressure coordinates require a reference density and gravity")
        rho = np.asarray(reference_density, dtype=float)
        expected = hydrostatic_radius(coord, rho, gravity, radius[0])
        if not np.allclose(radius, expected, rtol=1e-9, atol=1e-4):
            raise ValueError("radii do not match the reference hydrostatic profile")
        derivative_factor = -rho * gravity
    if (heat_time is None) == (mollifier_scale is None):
        raise ValueError("specify exactly one of heat_time and mollifier_scale")
    if heat_time is not None:
        kernel_parameter = float(heat_time)
    elif mollifier_scale is not None:
        kernel_parameter = float(mollifier_scale)
    else:
        raise ValueError("a filter kernel parameter is required")
    lat = np.asarray(selected.latitude.values, dtype=float)
    lon = np.asarray(selected.longitude.values, dtype=float)
    latitude, longitude = np.deg2rad(lat), np.deg2rad(lon)
    weights = _solid_angles(latitude, longitude)
    arrays = [np.asarray(selected[name].transpose(level_dim, "latitude", "longitude").values, dtype=float)
              for name in ("u", "v", "w")]
    shells = [latlon_shell_fields(latitude, longitude, *(a[i] for a in arrays), radius=radius[i])
              for i in range(len(coord))]
    points = shells[0][0]
    shape = (len(coord), len(lat), len(lon))
    filtered = np.empty(shape + (3,))
    stress = np.empty(shape + (3, 3))
    mass = np.empty(shape)
    targets = points.reshape(-1, 3)
    for level, shell in enumerate(shells):
        values = shell[1].reshape(-1, 3)
        tensors = values[..., :, None] * values[..., None, :]
        for i in range(len(lat)):
            for j in range(len(lon)):
                result = group_filter_shell(
                    points[i, j], targets, values, tensors, weights.ravel(),
                    heat_time=heat_time, mollifier_scale=mollifier_scale,
                    normalization=normalization, quadrature_tolerance=quadrature_tolerance,
                )
                filtered[level, i, j] = result["vector"]
                tensor = result["tensor"]
                stress[level, i, j] = (tensor + tensor.T) / 2 - np.outer(result["vector"], result["vector"])
                mass[level, i, j] = result["kernel_mass"]
    _, lon2 = np.meshgrid(latitude, longitude, indexing="ij")
    east = np.stack((-np.sin(lon2), np.cos(lon2), np.zeros_like(lon2)), axis=-1)
    north = np.cross(points, east)
    radial_derivative = np.gradient(filtered, coord, axis=0, edge_order=2) * derivative_factor[:, None, None, None]
    gradients = []
    for level in range(len(coord)):
        u = np.sum(filtered[level] * east, axis=-1)
        v = np.sum(filtered[level] * north, axis=-1)
        w = np.sum(filtered[level] * points, axis=-1)
        _, _, horizontal, gradw = latlon_shell_fields(latitude, longitude, u, v, w, radius=radius[level])
        gradients.append(full_velocity_gradient(points, filtered[level], horizontal, gradw,
                                                radial_derivative[level], radius[level]))
    gradient = np.stack(gradients)
    normals = np.broadcast_to(points, shape + (3,))
    parts = les_transfer_decomposition(stress, gradient, normals)
    factors = les_transfer_orientation(stress, gradient, normals)
    dims = ("level", "latitude", "longitude")
    result = xr.Dataset(
        {"filtered_velocity": (dims + ("component",), filtered),
         "stress": (dims + ("component", "derivative_component"), stress),
         "velocity_gradient": (dims + ("component", "derivative_component"), gradient),
         "kernel_mass": (dims, mass),
         "total": (dims, -np.einsum("...ij,...ij->...", stress, gradient)),
         "radius": (("level",), radius),
         **{name: (dims, value) for name, value in parts.items()},
         **{name: (dims, value) for name, value in factors.items()}},
        coords={"level": coord, "latitude": lat, "longitude": lon,
                "component": ["x", "y", "z"], "derivative_component": ["x", "y", "z"]},
        attrs={"diagnostic": "coherent SO(3) LES transfer", "sign_convention": "positive downscale",
               "coordinate_type": coordinate_type, "kernel": "heat" if heat_time is not None else "mollifier",
               "kernel_parameter": kernel_parameter,
               "normalization": normalization, "quadrature_tolerance": quadrature_tolerance,
               "time_value": str(selected.time.values),
               "gradient": "second-order finite differences in latitude, longitude and vertical coordinate"},
    )
    result.level.attrs["units"] = "m" if coordinate_type == "height" else "Pa"
    result.radius.attrs["units"] = "m"
    result.latitude.attrs["units"] = "degrees_north"
    result.longitude.attrs["units"] = "degrees_east"
    result.kernel_mass.attrs["units"] = "1"
    result.filtered_velocity.attrs["units"] = "m s-1"
    result.stress.attrs["units"] = "m2 s-2"
    result.velocity_gradient.attrs["units"] = "s-1"
    result.total.attrs["units"] = "m2 s-3"
    for name in parts:
        result[name].attrs["units"] = "m2 s-3"
    for name in ("horizontal_energy", "deviatoric_stress_magnitude", "mixed_stress_magnitude"):
        result[name].attrs["units"] = "m2 s-2"
    for name in ("deviatoric_strain_magnitude", "mixed_strain_magnitude"):
        result[name].attrs["units"] = "s-1"
    for name in ("horizontal_anisotropy", "cos_twice_principal_angle", "cos_principal_angle", "cos_mixed_angle"):
        result[name].attrs["units"] = "1"
    if rho is not None and gravity is not None:
        result["reference_density"] = (("level",), rho)
        result.reference_density.attrs["units"] = "kg m-3"
        result.attrs["gravity_m_s-2"] = float(gravity)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--velocity-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--time-index", type=int, required=True)
    parser.add_argument("--level-dim", default="pressure")
    parser.add_argument("--levels", type=float, nargs="+", help="selected coordinate values in input units")
    parser.add_argument("--coordinate-type", choices=("height", "pressure"), required=True)
    parser.add_argument("--coordinate-unit", choices=("m", "Pa", "hPa"), required=True)
    parser.add_argument("--radii", type=float, nargs="+", required=True, help="shell radii in metres")
    parser.add_argument("--density", type=float, nargs="+", help="reference densities in level order, kg/m3")
    parser.add_argument("--gravity", type=float, help="reference gravity in m/s2")
    kernel = parser.add_mutually_exclusive_group(required=True)
    kernel.add_argument("--heat-time", type=float)
    kernel.add_argument("--mollifier-scale", type=float)
    parser.add_argument("--normalization", choices=("none", "row"), default="none")
    parser.add_argument("--quadrature-tolerance", type=float, default=0.01)
    args = parser.parse_args(argv)
    if Path(args.output).exists():
        raise FileExistsError(f"output already exists: {args.output}")
    with _open_velocity(args.velocity_file) as ds:
        if args.levels is not None:
            ds = ds.sel({args.level_dim: args.levels})
        out = les_dataset(
            ds, time_index=args.time_index, level_dim=args.level_dim, coordinate_type=args.coordinate_type,
            coordinate_unit=args.coordinate_unit, radii=args.radii, reference_density=args.density,
            gravity=args.gravity, heat_time=args.heat_time, mollifier_scale=args.mollifier_scale,
            normalization=args.normalization, quadrature_tolerance=args.quadrature_tolerance,
        )
        out.attrs["velocity_source"] = str(Path(args.velocity_file).resolve())
    out.to_zarr(args.output, mode="w-", zarr_version=2)


if __name__ == "__main__":
    main()

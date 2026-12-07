"""Compute spherical-harmonic kinetic-energy transfer from three pressure levels."""

import argparse
from pathlib import Path
import warnings

import ducc0
import numpy as np
import xarray as xr

from lossett.calc.compute_group_increments import _open_velocity
from lossett.calc.group_increments import hydrostatic_radius
from lossett.calc.harmonic_increment_filter import calculate_increment
from lossett.calc.harmonic_les_filter import calculate_les
from lossett.calc.harmonic_vector_filter import _validate_filter, _validate_velocity
from lossett.calc.transfer_output import write_transfer_dataset

COMPONENTS = ("total", "horizontal_isotropic", "horizontal_deviatoric", "vertical_normal", "mixed")


def harmonic_transfer_dataset(
    ds, *, time_index, level_dim, levels, pressure_unit, density, gravity,
    initial_radius, scales, lmax, threads=1, formulations=("increment", "les"),
    velocity_source,
):
    """Calculate transfer at the middle of three explicitly selected pressure levels.

    The input has time, level, latitude and longitude coordinates and ``u``,
    ``v``, ``w`` velocities in m/s. Latitude/longitude are degrees; latitude
    runs south to north including both poles, and longitude is periodic without
    a duplicate endpoint. ``levels`` are in ``pressure_unit`` (Pa or hPa).
    ``density`` is in kg/m3 in level order, ``gravity`` in m/s2, and
    ``initial_radius`` is the first level's reference radius in metres. Radii
    are reconstructed hydrostatically using trapezoidal integration.

    ``scales`` are angular H mollifier parameters in radians, not physical
    wavelengths. Their H and G support radii are 2 and 4 times the scale
    multiplied by the central radius, before spectral truncation. ``lmax``
    controls the input spectral projection. The output is a self-describing
    xarray dataset; calculations use float64. ``velocity_source`` records
    input provenance.
    """
    if pressure_unit not in ("Pa", "hPa"):
        raise ValueError("pressure_unit must be Pa or hPa")
    if not isinstance(velocity_source, str) or not velocity_source.strip():
        raise ValueError("velocity_source must describe the input")
    if level_dim not in ds.dims or "time" not in ds.dims:
        raise ValueError("input requires time and the selected level dimension")
    declared = str(ds[level_dim].attrs.get("units", "")).strip().lower()
    aliases = {"pa": "Pa", "hpa": "hPa", "mbar": "hPa", "millibar": "hPa", "millibars": "hPa"}
    if declared and (declared not in aliases or aliases[declared] != pressure_unit):
        raise ValueError("pressure unit conflicts with input metadata")
    levels = np.asarray(levels, dtype=float)
    if levels.shape != (3,) or not np.isfinite(levels).all() or len(set(levels)) != 3:
        raise ValueError("levels must contain three distinct finite pressure values")
    selected = ds.isel(time=time_index).sel({level_dim: levels})
    for name in ("u", "v", "w"):
        if name not in selected or set(selected[name].dims) != {level_dim, "latitude", "longitude"}:
            raise ValueError(f"{name} must have level, latitude and longitude dimensions")
        units = str(selected[name].attrs.get("units", "")).replace(" ", "").lower()
        if units and units not in {"m/s", "ms-1", "ms^-1", "ms**-1", "ms**(-1)", "m.s-1"}:
            raise ValueError(f"{name} units must describe velocity in m/s")
    lat = np.asarray(selected.latitude.values, dtype=float)
    lon = np.asarray(selected.longitude.values, dtype=float)
    latitude, longitude = np.deg2rad(lat), np.deg2rad(lon)
    scales = np.asarray(scales, dtype=float)
    if (scales.ndim != 1 or not scales.size or not np.isfinite(scales).all()
            or np.any(scales <= 0) or np.any(scales >= np.pi / 4)
            or len(np.unique(scales)) != len(scales)):
        raise ValueError("scales must be distinct angular values between 0 and pi/4")
    _validate_filter(latitude, longitude, float(scales[0]), lmax, "increment", threads, 2)
    formulations = tuple(formulations)
    if not formulations or len(set(formulations)) != len(formulations) or any(
        name not in ("increment", "les") for name in formulations
    ):
        raise ValueError("formulations must contain distinct increment and/or les choices")
    pressure = levels * (100.0 if pressure_unit == "hPa" else 1.0)
    density = np.asarray(density, dtype=float)
    radii = hydrostatic_radius(pressure, density, gravity, initial_radius)
    if not np.issubdtype(selected.time.dtype, np.datetime64):
        raise ValueError("time must be a decoded datetime64 coordinate")
    timestamp = np.datetime64(selected.time.values, "ns")
    if np.isnat(timestamp):
        raise ValueError("time must be a valid timestamp")
    fields = [np.asarray(selected[name].transpose(level_dim, "latitude", "longitude").values, dtype=float)
              for name in ("u", "v", "w")]
    for level in range(3):
        _validate_velocity(latitude, longitude, *(field[level] for field in fields))
    spacing = max(np.pi / (len(lat) - 1), 2 * np.pi / len(lon))
    if np.any(8 * scales / spacing < 10):
        warnings.warn("G support diameter is below 10 grid spacings for at least one scale; "
                      "this sampling heuristic is not an accuracy guarantee.", UserWarning, stacklevel=2)
    results = []
    for scale in scales:
        values = []
        for formulation in formulations:
            args = (latitude, longitude, radii, pressure, density, gravity, *fields, float(scale))
            if formulation == "increment":
                transfer = calculate_increment(*args, lmax=lmax, threads=threads)
            else:
                transfer = calculate_les(*args, lmax=lmax, threads=threads)[0]
            values.append(transfer.transpose(2, 0, 1))
        results.append(np.stack(values))
    radius = radii[1]
    out = xr.Dataset(
        {"transfer": (("time", "pressure", "mollifier_scale", "formulation", "component",
                       "latitude", "longitude"), np.stack(results)[None, None]),
         "reference_density": (("reference_level",), density),
         "reference_radius": (("reference_level",), radii)},
        coords={"time": [timestamp], "pressure": [pressure[1]], "mollifier_scale": scales,
                "formulation": list(formulations), "component": list(COMPONENTS),
                "latitude": lat, "longitude": lon, "reference_level": np.arange(3),
                "reference_pressure": (("reference_level",), pressure),
                "shell_radius": (("pressure",), [radius]),
                "mollifier_length_m": (("pressure", "mollifier_scale"), radius * scales[None, :]),
                "g_support_radius_m": (("pressure", "mollifier_scale"), 4 * radius * scales[None, :]),
                "h_support_radius_m": (("pressure", "mollifier_scale"), 2 * radius * scales[None, :])},
        attrs={"Conventions": "CF-1.10", "title": "Spherical harmonic kinetic-energy transfer",
               "output_schema": "lossett_harmonic_transfer_v1", "velocity_source": velocity_source,
               "sign_convention": "positive transfer is downscale",
               "filter": "central SO(3) compact matched mollifier pair, G = H * H",
               "normalization": "harmonic kernel response normalized to unity at degree zero",
               "component_comparison": "increment and LES components are not generally termwise equivalent",
               "horizontal_derivatives": "spherical harmonic", "vertical_derivatives": "three-point pressure stencil",
               "reference_geometry": "hydrostatic reference-radius shells; trapezoidal integration of dp/(rho*g)",
               "gravity_m_s-2": float(gravity), "input_lmax": lmax, "filtered_moment_lmax": lmax,
               "increment_product_analysis_lmax": 3 * lmax, "les_product_analysis_lmax": 2 * lmax,
               "harmonic_threads": threads, "harmonic_backend": "ducc0",
               "ducc0_version": ducc0.__version__, "input_time_index": time_index,
               "limitations": "finite spectral bandwidth; sampling heuristic does not guarantee accuracy"},
    )
    for name, units in {"pressure": "Pa", "reference_pressure": "Pa", "reference_density": "kg m-3",
                        "reference_radius": "m", "shell_radius": "m", "mollifier_scale": "rad",
                        "mollifier_length_m": "m", "g_support_radius_m": "m", "h_support_radius_m": "m",
                        "latitude": "degrees_north", "longitude": "degrees_east", "transfer": "m2 s-3"}.items():
        out[name].attrs["units"] = units
    out.pressure.attrs.update(standard_name="air_pressure", positive="down")
    out.reference_pressure.attrs.update(standard_name="air_pressure", positive="down")
    out.latitude.attrs["standard_name"] = "latitude"
    out.longitude.attrs["standard_name"] = "longitude"
    out.mollifier_scale.attrs["description"] = "Angular H mollifier parameter, not a wavelength."
    out.mollifier_length_m.attrs["description"] = "Angular parameter times shell radius; not a wavelength."
    for name in ("g_support_radius_m", "h_support_radius_m"):
        out[name].attrs["description"] = (
            "Nominal compact-kernel support before spectral truncation; the band-limited filter can have tails."
        )
    out.transfer.attrs["long_name"] = "local kinetic-energy transfer"
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--velocity-file", required=True, help="NetCDF or Zarr input with u, v, w in m/s")
    parser.add_argument("--output", required=True, help="new .nc or .zarr output")
    parser.add_argument("--time-index", type=int, required=True)
    parser.add_argument("--level-dim", default="pressure")
    parser.add_argument("--levels", type=float, nargs=3, required=True, help="three pressure values in input order")
    parser.add_argument("--pressure-unit", choices=("Pa", "hPa"), required=True)
    parser.add_argument("--density", type=float, nargs=3, required=True, help="reference densities in kg/m3")
    parser.add_argument("--gravity", type=float, required=True, help="reference gravity in m/s2")
    parser.add_argument("--initial-radius", type=float, required=True, help="first level reference radius in m")
    parser.add_argument("--scales", type=float, nargs="+", required=True, help="angular H parameters in radians")
    parser.add_argument("--lmax", type=int, required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--formulations", nargs="+", choices=("increment", "les"), default=("increment", "les"))
    args = parser.parse_args(argv)
    if Path(args.output).exists():
        raise FileExistsError(f"output already exists: {args.output}")
    if Path(args.output).suffix not in (".nc", ".zarr"):
        raise ValueError("output must end in .nc or .zarr")
    with _open_velocity(args.velocity_file) as ds:
        out = harmonic_transfer_dataset(
            ds, time_index=args.time_index, level_dim=args.level_dim, levels=args.levels,
            pressure_unit=args.pressure_unit, density=args.density, gravity=args.gravity,
            initial_radius=args.initial_radius, scales=args.scales, lmax=args.lmax, threads=args.threads,
            formulations=args.formulations, velocity_source=str(Path(args.velocity_file).resolve()),
        )
    write_transfer_dataset(out, args.output)


if __name__ == "__main__":
    main()

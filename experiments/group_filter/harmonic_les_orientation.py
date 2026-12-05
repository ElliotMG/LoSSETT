"""Harmonic spherical LES transfer with magnitude and orientation factors."""

import argparse
from pathlib import Path

import numpy as np
import xarray as xr

from experiments.group_filter.harmonic_derivatives import spectral_shell_fields
from experiments.group_filter.harmonic_les_filter import calculate_les
from experiments.group_filter.harmonic_vector_filter import _basis
from experiments.group_filter.regional_pairwise_map import COMPONENTS
from lossett.calc.group_increments import full_velocity_gradient, hydrostatic_radius, latlon_shell_fields
from lossett.calc.transfer_orientation import les_transfer_orientation
from tools.benchmark_real_fields import standard_atmosphere


def calculate_les_with_orientation(latitude, longitude, radii, pressure, density, gravity,
                                   eastward, northward, radial, scale, *, lmax, threads=1,
                                   derivatives="spectral"):
    """Return standard LES transfers, geometric factors, and factorized transfers.

    The reconstruction repeats the central derivative calculation because the
    existing harmonic calculator returns the filtered fields but not its stress
    or full velocity gradient. Both reconstructions are checked pointwise.
    """
    transfer, vectors, tensors = calculate_les(
        latitude, longitude, radii, pressure, density, gravity, eastward, northward, radial,
        scale, lmax=lmax, threads=threads, derivatives=derivatives,
    )
    latitude, longitude = np.asarray(latitude), np.asarray(longitude)
    radii, pressure, density = np.asarray(radii), np.asarray(pressure), np.asarray(density)
    theta, east, normal = _basis(latitude, longitude)
    north = -theta
    middle = vectors[1]
    u = np.sum(middle * east, axis=-1)
    v = np.sum(middle * north, axis=-1)
    w = np.sum(middle * normal, axis=-1)
    if derivatives == "spectral":
        normal, middle, horizontal, gradw = spectral_shell_fields(
            latitude, longitude, u, v, w, radius=radii[1], lmax=lmax, threads=threads,
        )
    else:
        normal, middle, horizontal, gradw = latlon_shell_fields(
            latitude, longitude, u, v, w, radius=radii[1],
        )
    radial_derivative = np.gradient(vectors, pressure, axis=0, edge_order=2)[1] * (-density[1] * gravity)
    gradient = full_velocity_gradient(normal, middle, horizontal, gradw, radial_derivative, radii[1])
    stress = (tensors + np.swapaxes(tensors, -1, -2)) / 2 - middle[..., :, None] * middle[..., None, :]
    factors = les_transfer_orientation(stress, gradient, normal)
    factors.pop("cos_principal_angle")
    strain = (gradient + np.swapaxes(gradient, -1, -2)) / 2
    projection = np.eye(3) - normal[..., :, None] * normal[..., None, :]
    factors["horizontal_divergence"] = np.einsum("...ij,...ij->...", projection, strain)
    factors["vertical_stress"] = np.einsum("...i,...ij,...j->...", normal, stress, normal)
    factors["vertical_strain"] = np.einsum("...i,...ij,...j->...", normal, strain, normal)

    dev_magnitude = factors["deviatoric_stress_magnitude"] * factors["deviatoric_strain_magnitude"]
    mixed_magnitude = factors["mixed_stress_magnitude"] * factors["mixed_strain_magnitude"]
    deviatoric = np.where(dev_magnitude == 0, 0., -2 * dev_magnitude * factors["cos_twice_principal_angle"])
    mixed = np.where(mixed_magnitude == 0, 0., -2 * mixed_magnitude * factors["cos_mixed_angle"])
    parts = np.stack((
        -factors["horizontal_energy"] * factors["horizontal_divergence"],
        deviatoric,
        -factors["vertical_stress"] * factors["vertical_strain"],
        mixed,
    ), axis=-1)
    factorized = np.concatenate((parts.sum(axis=-1, keepdims=True), parts), axis=-1)
    if not np.isfinite(factorized).all():
        raise ArithmeticError("nonfinite factorized LES transfer")
    np.testing.assert_allclose(factorized, transfer, rtol=2e-8, atol=1e-14,
                               err_msg="geometric factors do not reconstruct the standard LES decomposition")
    return transfer, factors, factorized


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lmax", type=int, required=True)
    parser.add_argument("--support-km", type=float, default=1000.)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--derivatives", choices=("spectral", "finite_difference"), default="spectral")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not np.isfinite(args.support_km) or args.support_km <= 0:
        parser.error("support must be positive and finite")
    with xr.open_dataset(args.input, decode_timedelta=False) as dataset:
        field = dataset.sel(pressure=[150., 200., 250.]).isel(time=0).load()
    pressure = np.asarray(field.pressure.values, dtype=float) * 100
    density, height, gravity = standard_atmosphere(pressure)
    radii = hydrostatic_radius(pressure, density, gravity, 6371000. + height[0])
    latitude, longitude = np.deg2rad(field.latitude.values), np.deg2rad(field.longitude.values)
    arrays = [np.asarray(field[name].transpose("pressure", "latitude", "longitude"), dtype=float)
              for name in ("u", "v", "w")]
    scale = args.support_km * 1000 / (4 * radii[1])
    transfer, factors, factorized = calculate_les_with_orientation(
        latitude, longitude, radii, pressure, density, gravity, *arrays, scale,
        lmax=args.lmax, threads=args.threads, derivatives=args.derivatives,
    )
    dims = ("latitude", "longitude")
    output = xr.Dataset(
        {"transfer": (dims + ("component",), transfer),
         "factorized_transfer": (dims + ("component",), factorized),
         **{name: (dims, value) for name, value in factors.items()}},
        coords={"latitude": field.latitude.values, "longitude": field.longitude.values,
                "component": list(COMPONENTS)},
        attrs={"source": str(args.input.resolve()), "time_utc": str(field.time.values),
               "pressure_pa": float(pressure[1]), "g_support_radius_m": args.support_km * 1000,
               "input_projection_lmax": args.lmax, "horizontal_derivatives": args.derivatives,
               "normalization": "continuous", "sign_convention": "positive is downscale",
               "undefined_factors": "NaN for zero normalization; zero-magnitude transfer terms are zero"},
    )
    for name in ("transfer", "factorized_transfer"):
        output[name].attrs["units"] = "m2 s-3"
    for name in ("horizontal_energy", "deviatoric_stress_magnitude", "mixed_stress_magnitude", "vertical_stress"):
        output[name].attrs["units"] = "m2 s-2"
    for name in ("deviatoric_strain_magnitude", "mixed_strain_magnitude", "horizontal_divergence",
                 "vertical_strain"):
        output[name].attrs["units"] = "s-1"
    for name in ("horizontal_anisotropy", "cos_twice_principal_angle", "cos_mixed_angle"):
        output[name].attrs["units"] = "1"
    output.latitude.attrs["units"] = "degrees_north"
    output.longitude.attrs["units"] = "degrees_east"
    output.to_netcdf(args.output, mode="x")
    with xr.open_dataset(args.output) as saved:
        for name in output.data_vars:
            np.testing.assert_array_equal(saved[name].values, output[name].values)
    print(f"Verified and wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()

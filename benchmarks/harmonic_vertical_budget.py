"""Compare observed and reconstructed five-level pressure stencils in a shell budget."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import xarray as xr

from benchmarks.harmonic_scaling import file_hash
from experiments.group_filter.harmonic_transfer_budget import _mean, calculate_budget
from lossett.calc.group_increments import hydrostatic_radius


PRESSURES = np.array([150., 175., 200., 225., 250.])
MAPS = ("increment", "les", "flux_divergence", "horizontal_flux_divergence",
        "radial_flux_divergence", "endpoint", "continuity", "residual", "continuity_defect")
ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="prepared five-level NetCDF input")
    parser.add_argument("--output", type=Path, required=True, help="new NetCDF output file")
    parser.add_argument("--case", required=True,
                        choices=("observed-wide", "observed-narrow", "reconstructed-narrow"))
    parser.add_argument("--support-km", type=float, required=True)
    parser.add_argument("--lmax", type=int, required=True)
    parser.add_argument("--gravity", type=float, default=9.80665, help="reference gravity in m s-2")
    parser.add_argument("--reference-density-scale", type=float, default=1.,
                        help="multiply the entire reference density profile (default: 1)")
    args = parser.parse_args()
    if args.output.suffix != ".nc":
        parser.error("--output must have the .nc suffix")
    if not np.isfinite(args.support_km) or args.support_km <= 0:
        parser.error("--support-km must be finite and positive")
    if not np.isfinite(args.gravity) or args.gravity <= 0:
        parser.error("--gravity must be finite and positive")
    if not np.isfinite(args.reference_density_scale) or args.reference_density_scale <= 0:
        parser.error("--reference-density-scale must be finite and positive")
    if args.lmax < 1:
        parser.error("--lmax must be positive")
    summary_path = args.output.with_suffix(".json")
    for path in (args.output, summary_path):
        if path.exists():
            raise FileExistsError(path)

    with xr.open_dataset(args.input, decode_timedelta=False) as dataset:
        if dataset.sizes.get("time") != 1:
            raise ValueError("input must contain exactly one time")
        if dataset.pressure.attrs.get("units") != "hPa" or not np.array_equal(dataset.pressure, PRESSURES):
            raise ValueError("input must contain the 150/175/200/225/250 hPa levels in order")
        if dataset.attrs.get("reference_pressure_hpa") != PRESSURES[0]:
            raise ValueError("reference_pressure_hpa must be 150, matching the reference radius")
        field = dataset.isel(time=0).load()
    latitude = np.deg2rad(field.latitude.values)
    longitude = np.deg2rad(field.longitude.values)
    pressure = PRESSURES * 100
    density = np.asarray(field.reference_density.transpose("pressure"), dtype=float) * args.reference_density_scale
    radius = float(field.attrs["reference_radius_m"])
    radii = hydrostatic_radius(pressure, density, args.gravity, radius)
    wind = [np.asarray(field[name].transpose("pressure", "latitude", "longitude"), dtype=float)
            for name in ("u", "v", "w")]
    indices = [0, 2, 4] if args.case == "observed-wide" else [1, 2, 3]
    if args.case == "reconstructed-narrow":
        weights = np.array([[0.375, 0.75, -0.125], [0., 1., 0.], [-0.125, 0.75, 0.375]])
        wind = [np.einsum("ij,jkl->ikl", weights, values[[0, 2, 4]]) for values in wind]
    else:
        wind = [values[indices] for values in wind]
    if not all(np.isfinite(values).all() for values in wind):
        raise ValueError("velocity input contains nonfinite values")
    scale = args.support_km * 1000 / (4 * radii[2])
    result = calculate_budget(latitude, longitude, radii[indices], pressure[indices], density[indices],
                              args.gravity, *wind, scale, lmax=args.lmax)
    if not all(np.isfinite(value).all() for value in result.values()):
        raise ArithmeticError("budget output contains nonfinite values")
    np.testing.assert_allclose(result["weighted_spectral_work"], result["direct_filtered_nonlinear_work"],
                               rtol=2e-9, atol=1e-12)
    stats = {name: {"rms": float(np.sqrt(_mean(result[name]**2))),
                    "mean": float(_mean(result[name])),
                    "max_abs": float(np.max(np.abs(result[name])))}
             for name in MAPS}
    revision = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True)
    paths = (Path(__file__), ROOT / "experiments/group_filter/harmonic_transfer_budget.py",
             ROOT / "experiments/group_filter/harmonic_increment_filter.py",
             ROOT / "experiments/group_filter/harmonic_les_filter.py",
             ROOT / "experiments/group_filter/harmonic_vector_filter.py",
             ROOT / "experiments/group_filter/harmonic_derivatives.py",
             ROOT / "src/lossett/calc/group_increments.py")
    metadata = {
        "input": str(args.input.resolve()), "input_sha256": file_hash(args.input), "case": args.case,
        "time": str(field.time.values), "support_km": args.support_km, "lmax": args.lmax,
        "gravity_m_s-2": args.gravity, "pressure_hpa": PRESSURES[indices].tolist(),
        "reference_density_scale": args.reference_density_scale,
        "reference_density": density[indices].tolist(), "reference_radii_m": radii[indices].tolist(),
        "git_revision": revision, "git_status": status,
        "source_sha256": {str(path.relative_to(ROOT)): file_hash(path) for path in paths},
        "weighted_spectral_work": float(result["weighted_spectral_work"]),
        "direct_filtered_nonlinear_work": float(result["direct_filtered_nonlinear_work"]),
        "statistics": stats,
    }
    data_vars = {name: (("latitude", "longitude"), result[name]) for name in MAPS}
    saved = xr.Dataset(data_vars, coords={"latitude": field.latitude, "longitude": field.longitude},
                       attrs={"case": args.case, "support_km": args.support_km, "lmax": args.lmax,
                              "reference_density_scale": args.reference_density_scale})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    saved.to_netcdf(args.output, mode="x")
    with summary_path.open("x") as stream:
        json.dump(metadata, stream, indent=2)
        stream.write("\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()

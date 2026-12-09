"""Vary input bandwidth on one ERA5 field with fixed unified-CLI settings."""

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import xarray as xr

from benchmarks.harmonic_scaling import file_hash
from experiments.group_filter.harmonic_fixed_field_convergence import (
    difference_metrics, project_field, synthesize_field,
)


ROOT = Path(__file__).resolve().parents[1]


def truncate_coefficients(coefficients, source_lmax, target_lmax):
    """Keep the triangular harmonic coefficients through target_lmax."""
    result = np.empty((*coefficients.shape[:-1], (target_lmax + 1) * (target_lmax + 2) // 2),
                      dtype=coefficients.dtype)
    for order in range(target_lmax + 1):
        degree = np.arange(order, target_lmax + 1)
        source = order * (2 * source_lmax + 1 - order) // 2 + degree
        target = order * (2 * target_lmax + 1 - order) // 2 + degree
        result[..., target] = coefficients[..., source]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="prepared, pole-regularized ERA5 snapshot")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--input-lmax", type=int, nargs="+", required=True,
                        help="increasing input cutoffs; the largest is the comparison reference")
    parser.add_argument("--lmax", type=int, required=True, help="fixed calculation and output degree")
    parser.add_argument("--nlat", type=int, required=True)
    parser.add_argument("--nlon", type=int, required=True)
    parser.add_argument("--support-km", type=float, nargs="+", default=[1000., 2000.])
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if (len(args.input_lmax) < 2 or args.input_lmax[0] < 2 or args.input_lmax[-1] > args.lmax
            or any(a >= b for a, b in zip(args.input_lmax, args.input_lmax[1:]))
            or args.nlat < args.lmax + 2 or args.nlon < 2 * args.lmax + 1
            or args.threads < 1 or any(not np.isfinite(x) or x <= 0 for x in args.support_km)
            or len(set(args.support_km)) != len(args.support_km)):
        parser.error("invalid increasing input degrees, calculation grid, support radii or threads")

    source = args.input.resolve(strict=True)
    source_hash = file_hash(source)
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    revision = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    status = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True)
    if revision.returncode or status.returncode:
        raise RuntimeError(f"cannot record Git provenance: {revision.stderr}{status.stderr}")
    with xr.open_dataset(source) as dataset:
        if dataset.sizes["time"] != 1 or dataset.pressure.attrs.get("units") != "hPa":
            raise ValueError("input requires one time and pressure coordinates in hPa")
        if float(dataset.attrs["reference_pressure_hpa"]) != 150:
            raise ValueError("input requires the 150 hPa radius anchor")
        field = dataset.sel(pressure=[150., 200., 250.]).load()
    high_lmax = args.input_lmax[-1]
    tangent, radial = project_field(field.isel(time=0), high_lmax, args.threads)
    lat = np.linspace(-np.pi / 2, np.pi / 2, args.nlat)
    lon = np.deg2rad(field.longitude.values[0]) + np.arange(args.nlon) * (2 * np.pi / args.nlon)
    with (directory / "coefficients.npz").open("xb") as stream:
        np.savez(stream, tangent=tangent, radial=radial, input_lmax=high_lmax)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT / "src"), str(ROOT), env.get("PYTHONPATH", "")))
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = str(args.threads)
    records = []
    for degree in args.input_lmax:
        fields = synthesize_field(truncate_coefficients(tangent, high_lmax, degree),
                                  truncate_coefficients(radial, high_lmax, degree),
                                  lat, lon, degree, args.threads)
        coords = {"time": field.time, "pressure": field.pressure,
                  "latitude": ("latitude", np.rad2deg(lat), {"units": "degrees_north"}),
                  "longitude": ("longitude", np.rad2deg(lon), {"units": "degrees_east"})}
        data = {name: (("time", "pressure", "latitude", "longitude"), values[None],
                       dict(field[name].attrs)) for name, values in zip(("u", "v", "w"), fields)}
        data["reference_density"] = field.reference_density
        attrs = dict(field.attrs)
        attrs["input_projection_lmax"] = degree
        prepared = xr.Dataset(data, coords=coords, attrs=attrs)
        input_path = directory / f"input_{degree}.nc"
        prepared.to_netcdf(input_path, mode="x")
        output = directory / f"output_{degree}"
        output.mkdir()
        command = [
            sys.executable, "-m", "lossett.cli", "--input", str(input_path), "--output-dir", str(output),
            "--geometry", "spherical", "--fluid", "anelastic", "--atmosphere", "shallow",
            "--vertical-coordinate-type", "p", "--vertical-coordinate", "pressure",
            "--levels", "200", "--vertical-velocity-type", "w", "--times", "0",
            "--density-variable", "reference_density", "--reference-pressure", "150",
            "--reference-radius", str(field.attrs["reference_radius_m"]), "--gravity", "9.80665",
            "--transfer-type", "both", "--kernel", "mollifier",
            "--support-radii", *(str(x * 1000) for x in args.support_km),
            "--lmax", str(args.lmax), "--threads", str(args.threads),
            "--compute-decomposition", "--output-dtype", "float64",
        ]
        log_path = directory / f"output_{degree}.log"
        print(f"input degree={degree}", flush=True)
        with log_path.open("x") as log:
            process = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        if process.returncode:
            raise RuntimeError(f"CLI failed with exit code {process.returncode}; see {log_path}")
        records.append({"input_lmax": degree, "input": str(input_path),
                        "transfer": str(output / "transfer.nc"), "log": str(log_path), "command": command})
    if file_hash(source) != source_hash:
        raise RuntimeError("input file changed during the sweep")

    with xr.open_dataset(records[-1]["transfer"]) as dataset:
        reference = dataset.transfer.isel(time=0, level=0).load()
    signal = {}
    for support in args.support_km:
        values = reference.sel(scale=support * 1000).transpose(
            "formulation", "latitude", "longitude", "component").values
        signal[f"{support:g}"] = difference_metrics(values, np.zeros_like(values), lat, lon)
    for record in records:
        with xr.open_dataset(record["transfer"]) as dataset:
            current, expected = xr.align(dataset.transfer.isel(time=0, level=0), reference, join="exact")
            record["difference_from_highest"] = {}
            for support in args.support_km:
                actual = current.sel(scale=support * 1000).transpose(
                    "formulation", "latitude", "longitude", "component").values
                baseline = expected.sel(scale=support * 1000).transpose(
                    "formulation", "latitude", "longitude", "component").values
                record["difference_from_highest"][f"{support:g}"] = difference_metrics(actual, baseline, lat, lon)
    summary = {
        "input": str(source), "input_sha256": source_hash, "input_lmax": args.input_lmax,
        "calculation_lmax": args.lmax, "grid_shape": [args.nlat, args.nlon],
        "support_km": args.support_km, "threads": args.threads,
        "formulations": reference.formulation.values.tolist(), "components": reference.component.values.tolist(),
        "highest_bandwidth_signal": signal, "runs": records, "git_revision": revision.stdout.strip(),
        "git_status": status.stdout, "host": platform.node(), "python": sys.version,
        "source_sha256": {path: file_hash(ROOT / path) for path in (
            "benchmarks/harmonic_input_bandwidth.py",
            "experiments/group_filter/harmonic_fixed_field_convergence.py",
            "src/lossett/cli.py",
            "src/lossett/calc/harmonic_increment_filter.py",
            "src/lossett/calc/harmonic_les_filter.py",
        )},
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "note": "The input field changes with cutoff while grid, calculation degree and physics remain fixed. "
                "The highest cutoff is a comparison reference, not exact truth or grid convergence.",
    }
    with (directory / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    print(f"Wrote {directory / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()

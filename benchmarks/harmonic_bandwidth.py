"""Sweep calculation bandwidth while holding a projected three-level field fixed."""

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
from experiments.group_filter.harmonic_fixed_field_convergence import difference_metrics


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--input-lmax", type=int, required=True)
    parser.add_argument("--lmax", type=int, nargs="+", required=True,
                        help="increasing calculation/output degrees; the largest is the comparison reference")
    parser.add_argument("--base-nlat", type=int, required=True)
    parser.add_argument("--base-nlon", type=int, required=True)
    parser.add_argument("--factors", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--support-km", type=float, default=2000.)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if (args.input_lmax < 2 or len(args.lmax) < 2 or args.lmax[0] < args.input_lmax
            or any(a >= b for a, b in zip(args.lmax, args.lmax[1:]))):
        parser.error("provide at least two increasing calculation degrees, all at least input-lmax >= 2")
    if (args.base_nlat < args.lmax[-1] + 2 or args.base_nlon < 2 * args.lmax[-1] + 1
            or len(args.factors) < 2 or args.factors[0] != 1
            or any(a >= b or b % a for a, b in zip(args.factors, args.factors[1:]))
            or args.threads < 1 or not np.isfinite(args.support_km) or args.support_km <= 0):
        parser.error("invalid base grid, nested factors, threads, or support")

    source = args.input.resolve(strict=True)
    source_hash = file_hash(source)
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    revision = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    status = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True)
    if revision.returncode or status.returncode:
        raise RuntimeError(f"cannot record Git provenance: {revision.stderr}{status.stderr}")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT / "src"), str(ROOT), env.get("PYTHONPATH", "")))
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = str(args.threads)

    records, saved_coefficients = [], None
    for degree in args.lmax:
        output = directory / f"lmax_{degree}"
        log_path = directory / f"lmax_{degree}.log"
        command = [sys.executable, "-m", "experiments.group_filter.harmonic_fixed_field_convergence",
                   "--input", str(source), "--output-dir", str(output), "--input-lmax", str(args.input_lmax),
                   "--lmax", str(degree), "--base-nlat", str(args.base_nlat), "--base-nlon", str(args.base_nlon),
                   "--factors", *map(str, args.factors), "--support-km", str(args.support_km),
                   "--threads", str(args.threads)]
        print(f"calculation degree={degree}", flush=True)
        with log_path.open("x") as log:
            process = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        if process.returncode:
            raise RuntimeError(f"bandwidth run failed with exit code {process.returncode}; see {log_path}")
        with np.load(output / "coefficients.npz") as coefficients:
            current = {key: coefficients[key] for key in
                       ("tangent", "radial", "pressure", "density", "radii", "gravity", "longitude_origin",
                        "input_lmax", "scale")}
        if saved_coefficients is None:
            saved_coefficients = current
        else:
            for key, value in current.items():
                np.testing.assert_array_equal(value, saved_coefficients[key],
                                              err_msg=f"fixed input differs at degree {degree}: {key}")
        with (output / "summary.json").open() as stream:
            report = json.load(stream)
        records.append({"lmax": degree, "summary": str(output / "summary.json"), "log": str(log_path),
                        "grids": report["grids"]})

    if file_hash(source) != source_hash:
        raise RuntimeError("input file changed during the bandwidth sweep")
    reference = records[-1]
    for factor_index, factor in enumerate(args.factors):
        reference_grid = reference["grids"][factor_index]
        reference_path = reference_grid["transfer"]
        with xr.open_dataset(reference_path) as dataset:
            if dataset.transfer.dims != ("formulation", "latitude", "longitude", "component"):
                raise ValueError(f"unexpected transfer dimensions in {reference_path}")
            reference_values = dataset.transfer.values
            coordinates = {name: dataset[name].values for name in
                           ("formulation", "latitude", "longitude", "component")}
        for record in records:
            grid = record["grids"][factor_index]
            if grid["factor"] != factor:
                raise ValueError(f"unexpected grid factor in {record['summary']}")
            with xr.open_dataset(grid["field"]) as field, xr.open_dataset(reference_grid["field"]) as expected:
                xr.testing.assert_equal(field, expected)
            with xr.open_dataset(grid["transfer"]) as dataset:
                if dataset.transfer.dims != ("formulation", "latitude", "longitude", "component"):
                    raise ValueError(f"unexpected transfer dimensions in {grid['transfer']}")
                for name, expected in coordinates.items():
                    np.testing.assert_array_equal(dataset[name].values, expected)
                values = dataset.transfer.values
            grid["difference_from_highest_bandwidth"] = difference_metrics(
                values, reference_values, np.deg2rad(coordinates["latitude"]),
                np.deg2rad(coordinates["longitude"]),
            )
    source_files = (
        "benchmarks/harmonic_bandwidth.py",
        "experiments/group_filter/harmonic_fixed_field_convergence.py",
        "experiments/group_filter/harmonic_increment_filter.py",
        "experiments/group_filter/harmonic_les_filter.py",
        "experiments/group_filter/harmonic_vector_filter.py",
        "experiments/group_filter/harmonic_derivatives.py",
    )
    summary = {
        "input": str(source), "input_sha256": source_hash, "input_lmax": args.input_lmax,
        "calculation_lmax": args.lmax, "reference_lmax": args.lmax[-1],
        "base_grid_shape": [args.base_nlat, args.base_nlon], "factors": args.factors,
        "support_km": args.support_km, "threads": args.threads, "runs": records,
        "git_revision": revision.stdout.strip(), "git_status": status.stdout,
        "source_sha256": {path: file_hash(ROOT / path) for path in source_files},
        "host": platform.node(), "platform": platform.platform(), "python": sys.version,
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "note": "The input coefficients, synthesized fields and geometry are held fixed; the calculation and output bandwidth "
                "and product-analysis bandwidth vary together. The highest degree is a comparison reference, "
                "not an exact solution or a test of input-information or vertical convergence.",
    }
    with (directory / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

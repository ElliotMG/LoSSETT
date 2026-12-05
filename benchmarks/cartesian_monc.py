"""Reproducible MONC Cartesian benchmark and vertical-stencil sensitivity."""

import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np

from benchmarks.cartesian_common import COMPONENTS, ROOT, provenance, verify_sources
from benchmarks.harmonic_scaling import file_hash
from experiments.cartesian.monc_three_budget_partition import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--velocity-file", required=True, type=Path)
    parser.add_argument("--reference-file", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--time", type=float, default=21600.)
    parser.add_argument("--height", type=float, default=980.)
    parser.add_argument("--support-radius", type=float, default=800.)
    parser.add_argument("--horizontal-size", type=int)
    parser.add_argument("--widths", type=int, nargs="+", default=[3, 5, 7])
    parser.add_argument("--worker-width", type=int, choices=(3, 5, 7), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (not args.widths or len(set(args.widths)) != len(args.widths)
            or any(width not in (3, 5, 7) for width in args.widths)
            or not np.isfinite(args.time) or not np.isfinite(args.height)
            or not np.isfinite(args.support_radius) or args.support_radius <= 0
            or (args.horizontal_size is not None and args.horizontal_size < 3)):
        parser.error("widths must be unique values from 3, 5, 7; coordinates and support must be finite")
    if args.worker_width is not None:
        start, cpu = time.perf_counter(), time.process_time()
        summary, fields = run(args.velocity_file, args.reference_file, args.time, args.height,
                              args.support_radius, args.horizontal_size, args.worker_width,
                              four_part=True, orientation=True)
        calculation = time.perf_counter() - start
        start = time.perf_counter()
        with args.output_dir.open("xb") as stream:
            np.savez_compressed(stream, **fields)
        with np.load(args.output_dir, allow_pickle=False) as saved:
            for name, value in fields.items():
                np.testing.assert_array_equal(saved[name], value)
        summary.update({"calculation_with_preparation_seconds": calculation,
                        "output_write_and_verify_seconds": time.perf_counter() - start,
                        "process_cpu_seconds": time.process_time() - cpu,
                        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
        with args.output_dir.with_suffix(".json").open("x") as stream:
            json.dump(summary, stream, indent=2, allow_nan=False)
            stream.write("\n")
        return
    velocity = args.velocity_file.resolve(strict=True)
    reference = args.reference_file.resolve(strict=True)
    hashes = {"velocity": file_hash(velocity), "reference": file_hash(reference)}
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), ROOT / "benchmarks/cartesian_common.py",
               ROOT / "src/lossett/calc/cartesian_filter.py", ROOT / "src/lossett/calc/transfer_orientation.py",
               *(ROOT / "experiments/cartesian" / name for name in (
                   "monc_three_budget_partition.py", "monc_compatible_identity.py",
                   "monc_compatible_reconstruction.py", "monc_discretization_checks.py",
                   "monc_identity_pilot.py"))]
    environment = provenance(sources)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT / "src"), str(ROOT), env.get("PYTHONPATH", "")))
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    records, transfers = [], []
    for width in args.widths:
        output = directory / f"width_{width}.npz"
        log_path = output.with_suffix(".log")
        command = [sys.executable, "-m", "benchmarks.cartesian_monc",
                   "--velocity-file", str(velocity), "--reference-file", str(reference),
                   "--output-dir", str(output), "--time", str(args.time), "--height", str(args.height),
                   "--support-radius", str(args.support_radius), "--worker-width", str(width)]
        if args.horizontal_size is not None:
            command.extend(("--horizontal-size", str(args.horizontal_size)))
        start = time.perf_counter()
        with log_path.open("x") as log:
            process = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        elapsed = time.perf_counter() - start
        if process.returncode:
            raise RuntimeError(f"MONC width {width} failed with exit code {process.returncode}; see {log_path}")
        with output.with_suffix(".json").open() as stream:
            metrics = json.load(stream)
        with np.load(output, allow_pickle=False) as saved:
            components = []
            for formulation in ("increment", "les"):
                parts = [saved[f"{formulation}_{name}"] for name in COMPONENTS[1:]]
                components.append(np.stack((sum(parts), *parts), axis=-1))
            transfers.append(np.stack(components))
        records.append({"width": width, "process_seconds": elapsed, "output": str(output),
                        "log": str(log_path), "metrics": metrics})
    for path, digest in ((velocity, hashes["velocity"]), (reference, hashes["reference"])):
        if file_hash(path) != digest:
            raise RuntimeError(f"input changed during MONC benchmark: {path}")
    base = transfers[-1]
    for record, values in zip(records, transfers):
        difference = values - base
        record["max_abs_difference_from_last_width"] = np.max(np.abs(difference), axis=(1, 2)).tolist()
        record["rms_difference_from_last_width"] = np.sqrt(np.mean(difference**2, axis=(1, 2))).tolist()
    verify_sources(environment["source_sha256"])
    summary = {
        **environment,
        "velocity_file": str(velocity), "reference_file": str(reference), "input_sha256": hashes,
        "widths": args.widths, "reference_width": args.widths[-1], "records": records,
        "components": list(COMPONENTS), "formulations": ["increment", "les"],
        "note": "Each fresh process runs the existing MONC compatible reconstruction, independent "
                "partition checks, matched increment and LES components and orientation factors. "
                "Calculation time includes input preparation and the additional identity checks; "
                "it is not equivalent to the isolated Cartesian performance stages. The last width is "
                "a comparison reference, not an exact solution or vertical grid convergence. "
                "Orientation factors are on the padded grid before nonlinear product projection. "
                "Peak RSS is for each complete Python process; node sharing and cache state are uncontrolled.",
    }
    with (directory / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Verified and wrote {directory}", flush=True)


if __name__ == "__main__":
    main()

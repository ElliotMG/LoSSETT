"""Fresh-process Cartesian increment, LES and orientation performance."""

import argparse
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time

import numpy as np

from benchmarks.cartesian_common import (
    COMPONENTS, ROOT, calculate, manufactured_field, provenance, validate_samples, verify_sources,
)
from lossett.calc.cartesian_filter import mollifier_kernel


def worker(n, support, output):
    wall, cpu = time.perf_counter(), time.process_time()
    velocity, gradient = manufactured_field(n)
    kernel = mollifier_kernel((n, n), (2 * np.pi / n,) * 2, support)
    setup = time.perf_counter() - wall
    result, factors, stages = calculate(velocity, gradient, -0.2, kernel)
    sample_difference = validate_samples(velocity, gradient, -0.2, kernel, result)
    start = time.perf_counter()
    with output.open("xb") as stream:
        np.savez_compressed(stream, transfer=result, **factors)
    with np.load(output, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["transfer"], result)
        for name, value in factors.items():
            np.testing.assert_array_equal(saved[name], value)
    return {"setup_seconds": setup, "stages": stages,
            "output_write_and_verify_seconds": time.perf_counter() - start,
            "elapsed_after_imports_seconds": time.perf_counter() - wall,
            "cpu_seconds": time.process_time() - cpu,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "sampled_direct_max_abs_difference": sample_difference.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--grids", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--support", type=float, default=1.2)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--worker-grid", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (args.repetitions < 1 or any(n < 8 for n in args.grids) or len(set(args.grids)) != len(args.grids)
            or not np.isfinite(args.support) or not 0 < args.support < np.pi
            or (args.worker_grid is not None and args.worker_grid < 8)):
        parser.error("positive repetitions, unique grids >= 8 and support in (0, pi) are required")
    if args.worker_grid is not None:
        output = args.output_dir
        metrics = worker(args.worker_grid, args.support, output)
        with output.with_suffix(".json").open("x") as stream:
            json.dump(metrics, stream, indent=2, allow_nan=False)
            stream.write("\n")
        return
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), ROOT / "benchmarks/cartesian_common.py",
               ROOT / "src/lossett/calc/cartesian_filter.py", ROOT / "src/lossett/calc/transfer_orientation.py",
               ROOT / "experiments/cartesian/monc_discretization_checks.py"]
    environment = provenance(sources)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT / "src"), str(ROOT), env.get("PYTHONPATH", "")))
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    records = []
    for n in args.grids:
        first = None
        for repetition in range(1, args.repetitions + 1):
            output = directory / f"n{n}_rep{repetition}.npz"
            log_path = output.with_suffix(".log")
            command = [sys.executable, "-m", "benchmarks.cartesian_performance", "--worker-grid", str(n),
                       "--support", str(args.support), "--output-dir", str(output)]
            start = time.perf_counter()
            with log_path.open("x") as log:
                process = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            elapsed = time.perf_counter() - start
            if process.returncode:
                raise RuntimeError(f"Cartesian benchmark failed with exit code {process.returncode}; see {log_path}")
            with np.load(output, allow_pickle=False) as saved:
                values = {name: saved[name] for name in saved.files}
            if first is None:
                first = values
            for name in first:
                np.testing.assert_array_equal(values[name], first[name])
            with output.with_suffix(".json").open() as stream:
                metrics = json.load(stream)
            records.append({"grid": n, "repetition": repetition, "process_seconds": elapsed,
                            "output": str(output), "log": str(log_path), **metrics})
    median_keys = ("matched_kernel_seconds", "increment_seconds", "les_seconds", "orientation_seconds")
    medians = {str(n): {
        **{key: statistics.median(row["stages"][key] for row in records if row["grid"] == n)
           for key in median_keys},
        "process_seconds": statistics.median(row["process_seconds"] for row in records if row["grid"] == n),
        "peak_rss_kib": statistics.median(row["peak_rss_kib"] for row in records if row["grid"] == n),
    } for n in args.grids}
    verify_sources(environment["source_sha256"])
    summary = {**environment, "records": records, "medians": medians, "components": list(COMPONENTS),
               "support": args.support,
               "note": "The staged workload uses one nondimensional manufactured field. LES timing includes "
                       "filtering the velocity, product and gradient; orientation timing reuses that stress and "
                       "gradient. Process time includes startup, validation and output; stage times exclude "
                       "validation. RSS is whole-process peak. OMP and OpenBLAS are set to one; FFT thread "
                       "behavior, filesystem cache and node sharing are uncontrolled."}
    with (directory / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Verified and wrote {directory}", flush=True)


if __name__ == "__main__":
    main()

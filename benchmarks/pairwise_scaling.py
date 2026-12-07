"""Repeat the complete combined pairwise map in fresh processes."""

import argparse
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

import numpy as np
import xarray as xr

from benchmarks.harmonic_scaling import file_hash


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--support-km", type=float, default=1000.)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    if args.repetitions < 1 or not np.isfinite(args.support_km) or args.support_km <= 0:
        parser.error("repetitions and support must be positive and finite")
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
    env["OMP_NUM_THREADS"] = "1"
    records, first_result = [], None
    for repetition in range(1, args.repetitions + 1):
        output = directory / f"rep_{repetition}.nc"
        log_path = output.with_suffix(".log")
        command = [sys.executable, "-m", "experiments.group_filter.benchmark_pairwise_map",
                   "--input", str(source), "--output", str(output), "--support-km", str(args.support_km)]
        print(f"pairwise repetition={repetition}", flush=True)
        start = time.perf_counter()
        with log_path.open("x") as log:
            process = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        process_seconds = time.perf_counter() - start
        if process.returncode:
            raise RuntimeError(f"pairwise benchmark failed with exit code {process.returncode}; see {log_path}")
        with xr.open_dataset(output) as dataset:
            result = {name: dataset[name].values for name in
                      ("transfer", "kernel_mass", "formulation", "component", "latitude", "longitude")}
        if first_result is None:
            first_result = result
        for name, value in result.items():
            np.testing.assert_array_equal(value, first_result[name])
        with output.with_suffix(".json").open() as stream:
            metrics = json.load(stream)
        records.append({"repetition": repetition, "process_seconds": process_seconds,
                        **metrics, "output": str(output), "log": str(log_path)})
    if file_hash(source) != source_hash:
        raise RuntimeError("input changed during the pairwise benchmark")
    files = [ROOT / "experiments/group_filter/benchmark_pairwise_map.py", Path(__file__),
             ROOT / "src/lossett/calc/_group_numba.py"]
    files.extend(sorted((ROOT / "experiments/group_filter/pairwise_pilot").glob("*.py")))
    summary = {
        "input": str(source), "input_sha256": source_hash, "support_km": args.support_km,
        "repetitions": args.repetitions, "records": records,
        "median_process_seconds": statistics.median(row["process_seconds"] for row in records),
        "median_compute_seconds": statistics.median(row["compute"]["wall_seconds"] for row in records),
        "median_peak_rss_kib": statistics.median(row["peak_rss_kib"] for row in records),
        "git_revision": revision.stdout.strip(), "git_status": status.stdout,
        "source_sha256": {str(path.relative_to(ROOT)): file_hash(path) for path in files},
        "host": platform.node(), "platform": platform.platform(), "python": sys.version,
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "note": "The original combined pairwise implementation, not the older single-shell accumulator. "
                "Serial origins; OpenBLAS and OMP are set to one thread. Process time includes startup and I/O; "
                "compute includes compilation/cache loading and ring construction. Cache and node sharing are uncontrolled.",
    }
    with (directory / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

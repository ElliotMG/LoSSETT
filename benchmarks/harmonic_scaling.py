"""Repeat the existing paired harmonic benchmark at specified thread counts."""

import argparse
import hashlib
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


ROOT = Path(__file__).resolve().parents[1]


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="decomposed pairwise reference on the same input grid")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lmax", type=int, required=True)
    parser.add_argument("--support-km", type=float, default=1000.)
    parser.add_argument("--threads", type=int, nargs="+", required=True)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    if args.repetitions < 1 or any(n < 1 for n in args.threads) or len(set(args.threads)) != len(args.threads):
        parser.error("repetitions and thread counts must be positive, with no duplicate thread counts")
    if args.lmax < 2 or not np.isfinite(args.support_km) or args.support_km <= 0:
        parser.error("degree must be at least two and support must be positive and finite")
    source = args.input.resolve(strict=True)
    reference_path = None if args.reference is None else args.reference.resolve(strict=True)
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    revision = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    status = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True)
    if revision.returncode or status.returncode:
        raise RuntimeError(f"cannot record Git provenance: {revision.stderr}{status.stderr}")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT / "src"), str(ROOT), env.get("PYTHONPATH", "")))
    env["OPENBLAS_NUM_THREADS"] = "1"
    records, reference = [], None
    for threads in args.threads:
        env["OMP_NUM_THREADS"] = str(threads)
        for repetition in range(1, args.repetitions + 1):
            output = directory / f"threads_{threads}_rep_{repetition}.nc"
            command = [sys.executable, "-m", "experiments.group_filter.benchmark_harmonic_paired",
                       "--input", str(source), "--output", str(output), "--lmax", str(args.lmax),
                       "--support-km", str(args.support_km), "--threads", str(threads), "--output-dtype", "float64"]
            if reference_path is not None:
                command.extend(("--reference", str(reference_path)))
            log_path = output.with_suffix(".log")
            print(f"threads={threads} repetition={repetition}", flush=True)
            start = time.perf_counter()
            with log_path.open("x") as log:
                process = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            elapsed = time.perf_counter() - start
            if process.returncode:
                raise RuntimeError(f"benchmark failed with exit code {process.returncode}; see {log_path}")
            with output.with_suffix(".json").open() as stream:
                metrics = json.load(stream)
            with xr.open_dataset(output) as data:
                values = data.transfer.values
                if not np.isfinite(values).all():
                    raise ArithmeticError(f"nonfinite output: {output}")
                if reference is None:
                    reference = values
                else:
                    np.testing.assert_allclose(values, reference, rtol=2e-8, atol=1e-12,
                                               err_msg=f"transfer differs from first run: {output}")
            records.append({"threads": threads, "repetition": repetition, "process_wall_seconds": elapsed,
                            "compute_wall_seconds": metrics["compute_wall_seconds"],
                            "increment_wall_seconds": metrics["increment_wall_seconds"],
                            "les_wall_seconds": metrics["les_wall_seconds"],
                            "reference_comparison": ({key: metrics[key] for key in
                                                      ("max_absolute_difference", "rms_difference",
                                                       "reference_absolute_peak", "max_difference_over_reference_peak")}
                                                     if reference_path is not None else None),
                            "peak_rss_kib": metrics["peak_rss_kib"], "output": str(output),
                            "log": str(log_path)})
    keys = ("process_wall_seconds", "compute_wall_seconds", "increment_wall_seconds",
            "les_wall_seconds", "peak_rss_kib")
    medians = {str(n): {key: statistics.median(row[key] for row in records if row["threads"] == n)
                        for key in keys} for n in args.threads}
    summary = {"input": str(source), "input_sha256": file_hash(source), "lmax": args.lmax,
               "reference": None if reference_path is None else str(reference_path),
               "reference_sha256": None if reference_path is None else file_hash(reference_path),
               "support_km": args.support_km, "repetitions": args.repetitions, "records": records,
               "medians": medians, "git_revision": revision.stdout.strip(), "git_status": status.stdout,
               "python": sys.version, "platform": platform.platform(), "host": platform.node(),
               "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
               "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
               "note": "Sequential fresh processes; process time includes startup and I/O. "
                       "Compute time excludes setup and output; cache and node sharing are uncontrolled."}
    with (directory / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

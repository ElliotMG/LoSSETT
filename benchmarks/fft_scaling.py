"""Repeat the existing three-level FFT map in fresh processes."""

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
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--support-km", type=float, default=1000.)
    parser.add_argument("--threads", type=int, nargs="+", required=True)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--kernel-cache", type=Path)
    args = parser.parse_args()
    if (args.repetitions < 1 or any(n < 1 for n in args.threads) or len(set(args.threads)) != len(args.threads)
            or not np.isfinite(args.support_km) or args.support_km <= 0):
        parser.error("invalid repetitions, thread counts or support")
    source = args.input.resolve(strict=True)
    external_reference = args.reference.resolve(strict=True)
    cache = None if args.kernel_cache is None else args.kernel_cache.resolve(strict=True)
    source_hash, reference_hash = file_hash(source), file_hash(external_reference)
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    revision = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    status = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True)
    if revision.returncode or status.returncode:
        raise RuntimeError(f"cannot record Git provenance: {revision.stderr}{status.stderr}")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT / "src"), str(ROOT), env.get("PYTHONPATH", "")))
    env["OPENBLAS_NUM_THREADS"] = "1"
    records, first_result = [], None
    for repetition in range(1, args.repetitions + 1):
        counts = args.threads if repetition % 2 else args.threads[::-1]
        for threads in counts:
            output = directory / f"threads_{threads}_rep_{repetition}.nc"
            log_path = output.with_suffix(".log")
            command = [sys.executable, "-m", "experiments.group_filter.benchmark_fft_map",
                       "--input", str(source), "--reference", str(external_reference), "--output", str(output),
                       "--support-km", str(args.support_km)]
            if cache is not None:
                command.extend(("--kernel-cache", str(cache)))
            env["OMP_NUM_THREADS"] = str(threads)
            print(f"threads={threads} repetition={repetition}", flush=True)
            started = time.perf_counter()
            with log_path.open("x") as log:
                process = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            process_seconds = time.perf_counter() - started
            if process.returncode:
                raise RuntimeError(f"FFT benchmark failed with exit code {process.returncode}; see {log_path}")
            with xr.open_dataset(output) as dataset:
                values = {name: dataset[name].values for name in
                          ("transfer", "kernel_mass", "formulation", "component", "latitude", "longitude")}
            if first_result is None:
                first_result = values
            for name, value in values.items():
                if name in ("formulation", "component", "latitude", "longitude"):
                    np.testing.assert_array_equal(value, first_result[name])
                else:
                    np.testing.assert_allclose(value, first_result[name], rtol=2e-8, atol=1e-14)
            with output.with_suffix(".json").open() as stream:
                metrics = json.load(stream)
            records.append({"threads": threads, "repetition": repetition, "process_seconds": process_seconds,
                            "compute_seconds": metrics["compute"]["wall_seconds"],
                            "compute_cpu_seconds": metrics["compute"]["cpu_seconds"],
                            "peak_rss_kib": metrics["peak_rss_kib"],
                            "field_spectra_wall_seconds": metrics["field_spectra_wall_seconds"],
                            "rows_and_reconstruction_wall_seconds": metrics["rows_and_reconstruction_wall_seconds"],
                            "kernel_build_wall_seconds": metrics["kernel_build_wall_seconds"],
                            "kernel_read_and_validate_wall_seconds": metrics["kernel_read_and_validate_wall_seconds"],
                            "max_transfer_difference_by_formulation_component":
                                metrics["max_transfer_difference_by_formulation_component"],
                            "max_kernel_mass_difference": metrics["max_kernel_mass_difference"],
                            "output": str(output), "log": str(log_path)})
    if file_hash(source) != source_hash or file_hash(external_reference) != reference_hash:
        raise RuntimeError("input or reference changed during the FFT benchmark")
    medians = {
        str(threads): {key: statistics.median(row[key] for row in records if row["threads"] == threads)
                       for key in ("process_seconds", "compute_seconds", "compute_cpu_seconds", "peak_rss_kib")}
        for threads in args.threads
    }
    files = ("benchmarks/fft_scaling.py", "experiments/group_filter/benchmark_fft_map.py",
             "experiments/group_filter/disk_group_fft.py", "experiments/group_filter/fft_increment_split.py",
             "experiments/group_filter/fft_les_filter.py", "experiments/group_filter/fft_kernel_cache.py",
             "src/lossett/calc/spherical_fft_kernels.py", "src/lossett/calc/spherical_fft_les_filter.py",
             "src/lossett/calc/spherical_fft_increment_filter.py")
    summary = {
        "input": str(source), "input_sha256": source_hash, "reference": str(external_reference),
        "reference_sha256": reference_hash, "kernel_cache": None if cache is None else str(cache),
        "support_km": args.support_km, "repetitions": args.repetitions, "records": records, "medians": medians,
        "git_revision": revision.stdout.strip(), "git_status": status.stdout,
        "source_sha256": {path: file_hash(ROOT / path) for path in files},
        "host": platform.node(), "platform": platform.platform(), "python": sys.version,
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "note": "The requested thread counts set OMP_NUM_THREADS; the current FFT workflow does not "
                "guarantee that its kernels use those threads. OpenBLAS is restricted to one thread. "
                "The calculation uses finite-difference derivatives and validates against the supplied "
                "reference. Fresh processes include startup and I/O; cache state and node sharing are uncontrolled.",
    }
    with (directory / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

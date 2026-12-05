"""Benchmark decomposed harmonic LES and increment transfers on a real field."""

import argparse
import json
import os
from pathlib import Path
import resource
import socket
import time

import numpy as np
import xarray as xr

from experiments.group_filter.benchmark_fft_map import COMPONENTS
from experiments.group_filter.harmonic_increment_filter import calculate_increment
from experiments.group_filter.harmonic_les_filter import calculate_les
from lossett.calc.group_increments import hydrostatic_radius
from tools.benchmark_real_fields import standard_atmosphere


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lmax", type=int, required=True)
    parser.add_argument("--increment-output-lmax", type=int)
    parser.add_argument("--support-km", type=float, default=1000.)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output-dtype", choices=("float32", "float64"), default="float32",
                        help="precision of stored transfer fields (default: float32; calculations stay float64)")
    args = parser.parse_args()
    metrics_path = args.output.with_suffix(".json")
    if args.output.exists() or metrics_path.exists():
        raise FileExistsError(f"output exists: {args.output} or {metrics_path}")
    if not np.isfinite(args.support_km) or args.support_km <= 0:
        raise ValueError("support must be positive and finite")
    wall, cpu = time.perf_counter(), time.process_time()
    with xr.open_dataset(args.input, decode_timedelta=False) as dataset:
        field = dataset.sel(pressure=[150., 200., 250.]).isel(time=0).load()
    pressure = np.asarray(field.pressure.values, dtype=float) * 100
    density, height, gravity = standard_atmosphere(pressure)
    radii = hydrostatic_radius(pressure, density, gravity, 6371000. + height[0])
    latitude, longitude = np.deg2rad(field.latitude.values), np.deg2rad(field.longitude.values)
    fields = [np.asarray(field[name].transpose("pressure", "latitude", "longitude"), dtype=float)
              for name in ("u", "v", "w")]
    scale = args.support_km * 1000 / (4 * radii[1])
    setup_wall = time.perf_counter() - wall
    methods = {}
    start = time.perf_counter()
    increment = calculate_increment(latitude, longitude, radii, pressure, density, gravity, *fields,
                                    scale, lmax=args.lmax, threads=args.threads,
                                    output_lmax=args.increment_output_lmax)
    methods["increment_wall_seconds"] = time.perf_counter() - start
    print(f"increment calculated in {methods['increment_wall_seconds']:.2f} s", flush=True)
    start = time.perf_counter()
    les = calculate_les(latitude, longitude, radii, pressure, density, gravity, *fields,
                        scale, lmax=args.lmax, threads=args.threads)[0]
    methods["les_wall_seconds"] = time.perf_counter() - start
    values = np.stack((increment, les))
    if not np.isfinite(values).all():
        raise ArithmeticError("transfer contains nonfinite values")
    if args.output_dtype == "float32":
        limit = np.finfo(np.float32).max
        if np.min(values) < -limit or np.max(values) > limit:
            raise OverflowError("transfer values exceed the float32 range")
        output_values = values.astype(np.float32)
    else:
        output_values = values
    output = xr.Dataset(
        {"transfer": (("formulation", "latitude", "longitude", "component"), output_values, {"units": "m2 s-3"})},
        coords={"formulation": ["increment", "les"], "latitude": field.latitude.values,
                "longitude": field.longitude.values, "component": list(COMPONENTS)},
        attrs={"source": str(args.input), "time_utc": str(field.time.values),
               "pressure_pa": float(pressure[1]), "g_support_radius_m": args.support_km * 1000,
               "input_projection_lmax": args.lmax, "increment_product_analysis_lmax": 3 * args.lmax,
               "les_product_analysis_lmax": 2 * args.lmax, "les_output_projection_lmax": args.lmax,
               "increment_output_projection_lmax": (
                   args.lmax if args.increment_output_lmax is None else args.increment_output_lmax),
               "normalization": "continuous", "sign_convention": "positive is downscale",
               "transfer_output_dtype": args.output_dtype,
               "horizontal_derivatives": "spectral", "radial_derivative": "pressure-level finite difference"},
    )
    comparison = {}
    if args.reference is not None:
        with xr.open_dataset(args.reference) as reference:
            for key in ("latitude", "longitude"):
                np.testing.assert_allclose(output[key].values, reference[key].values, rtol=0, atol=1e-10)
            for key in ("component", "formulation"):
                np.testing.assert_array_equal(output[key].values, reference[key].values)
            if (np.datetime64(output.attrs["time_utc"], "ns") != np.datetime64(reference.attrs["time_utc"], "ns")
                    or output.attrs["pressure_pa"] != reference.attrs["pressure_pa"]
                    or output.attrs["g_support_radius_m"] != reference.attrs["g_support_radius_m"]
                    or reference.attrs["normalization"] != "none"
                    or args.input.resolve() != Path(reference.attrs["source"]).resolve()):
                raise ValueError("reference metadata does not match the harmonic workload")
            reference_values = reference.transfer.transpose("formulation", "latitude", "longitude", "component").values
            if not np.isfinite(reference_values).all():
                raise ValueError("reference transfer is nonfinite")
            difference = values - reference_values
            peak = np.max(np.abs(reference_values), axis=(1, 2))
            max_abs = np.max(np.abs(difference), axis=(1, 2))
            rms = np.sqrt(np.mean(difference**2, axis=(1, 2)))
            relative = [[float(error / amplitude) if amplitude > 0 else None
                         for error, amplitude in zip(row, peaks)] for row, peaks in zip(max_abs, peak)]
        comparison = {"max_absolute_difference": max_abs.tolist(), "rms_difference": rms.tolist(),
                      "reference_absolute_peak": peak.tolist(), "max_difference_over_reference_peak": relative,
                      "reference": str(args.reference),
                      "note": "The finite-difference pairwise reference uses a distinct quadrature and horizontal "
                              "derivative; discrepancies do not isolate filtering or imply equivalence."}
    start = time.perf_counter()
    output.to_netcdf(args.output, mode="x")
    with xr.open_dataset(args.output) as saved:
        if saved.transfer.dtype != output_values.dtype:
            raise TypeError(f"saved transfer dtype {saved.transfer.dtype} differs from {output_values.dtype}")
        np.testing.assert_array_equal(saved.transfer.values, output_values)
    metrics = {"setup_wall_seconds": setup_wall, **methods,
               "compute_wall_seconds": sum(methods.values()), "output_wall_seconds": time.perf_counter() - start,
               "elapsed_after_imports_seconds": time.perf_counter() - wall,
               "process_cpu_seconds": time.process_time() - cpu,
               "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               "formulation_order": ["increment", "les"], "component_order": list(COMPONENTS),
               "transfer_output_dtype": args.output_dtype,
               "lmax": args.lmax, "increment_output_lmax": (
                   args.lmax if args.increment_output_lmax is None else args.increment_output_lmax),
               "input": str(args.input), **comparison,
               "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
               }
    with metrics_path.open("x") as stream:
        json.dump(metrics, stream, indent=2)
        stream.write("\n")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Compare paired harmonic and FFT transfers with spectral derivatives on one node."""

import argparse
from functools import partial
import json
import os
from pathlib import Path
import resource
import socket
import time

import numpy as np
import xarray as xr

from experiments.group_filter.benchmark_fft_map import COMPONENTS, calculate_map
from experiments.group_filter.fft_kernel_cache import KernelCache
from experiments.group_filter.harmonic_derivatives import spectral_shell_fields
from experiments.group_filter.harmonic_increment_filter import calculate_increment
from experiments.group_filter.harmonic_les_filter import calculate_les
from lossett.calc.group_increments import hydrostatic_radius
from tools.benchmark_real_fields import standard_atmosphere


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lmax", type=int, required=True)
    parser.add_argument("--support-km", type=float, default=1000.)
    parser.add_argument("--kernel-cache", type=Path)
    args = parser.parse_args()
    metrics_path = args.output.with_suffix(".json")
    if args.output.exists() or metrics_path.exists():
        raise FileExistsError(f"output exists: {args.output} or {metrics_path}")
    if not np.isfinite(args.support_km) or args.support_km <= 0:
        raise ValueError("support must be positive and finite")
    wall = time.perf_counter()
    with xr.open_dataset(args.input, decode_timedelta=False) as dataset:
        field = dataset.sel(pressure=[150., 200., 250.]).isel(time=0).load()
    pressure = np.asarray(field.pressure.values, dtype=float) * 100
    density, height, gravity = standard_atmosphere(pressure)
    radii = hydrostatic_radius(pressure, density, gravity, 6371000. + height[0])
    latitude, longitude = np.deg2rad(field.latitude.values), np.deg2rad(field.longitude.values)
    fields = [np.asarray(field[name].transpose("pressure", "latitude", "longitude"), dtype=float)
              for name in ("u", "v", "w")]
    scale = args.support_km * 1000 / (4 * radii[1])
    setup = time.perf_counter() - wall
    start = time.perf_counter()
    increment = calculate_increment(latitude, longitude, radii, pressure, density, gravity, *fields,
                                    scale, lmax=args.lmax)
    les = calculate_les(latitude, longitude, radii, pressure, density, gravity, *fields,
                        scale, lmax=args.lmax)[0]
    harmonic = np.stack((increment, les))
    harmonic_seconds = time.perf_counter() - start
    print(f"harmonic compute: {harmonic_seconds:.2f} s", flush=True)
    start = time.perf_counter()
    derivative = partial(spectral_shell_fields, lmax=args.lmax)
    shells = [derivative(latitude, longitude, *(value[level] for value in fields), radius=radii[level])
              for level in range(3)]
    cache = None if args.kernel_cache is None else KernelCache(args.kernel_cache, latitude, len(longitude), scale)
    fft, masses, stages = calculate_map(latitude, longitude, radii, pressure, density, gravity, shells, scale,
                                       progress=True, kernel_cache=cache, shell_fields=derivative)
    fft_seconds = time.perf_counter() - start
    peak = np.max(np.abs(fft), axis=(1, 2))
    difference = harmonic - fft
    max_abs = np.max(np.abs(difference), axis=(1, 2))
    rms = np.sqrt(np.mean(difference**2, axis=(1, 2)))
    output = xr.Dataset(
        {"harmonic_transfer": (("formulation", "latitude", "longitude", "component"), harmonic),
         "fft_transfer": (("formulation", "latitude", "longitude", "component"), fft),
         "fft_kernel_mass": (("formulation", "latitude", "longitude"), masses)},
        coords={"formulation": ["increment", "les"], "latitude": field.latitude.values,
                "longitude": field.longitude.values, "component": list(COMPONENTS)},
        attrs={"source": str(args.input), "time_utc": str(field.time.values),
               "pressure_pa": float(pressure[1]), "g_support_radius_m": args.support_km * 1000,
               "input_projection_lmax": args.lmax, "horizontal_derivatives": "spectral",
               "increment_product_analysis_lmax": 3 * args.lmax,
               "les_product_analysis_lmax": 2 * args.lmax,
               "sign_convention": "positive is downscale"},
    )
    start = time.perf_counter()
    output.to_netcdf(args.output, mode="x")
    with xr.open_dataset(args.output) as saved:
        np.testing.assert_array_equal(saved.harmonic_transfer.values, harmonic)
        np.testing.assert_array_equal(saved.fft_transfer.values, fft)
        np.testing.assert_array_equal(saved.fft_kernel_mass.values, masses)
    result = {"setup_wall_seconds": setup, "harmonic_wall_seconds": harmonic_seconds,
              "fft_wall_seconds": fft_seconds, "fft_stages": stages,
              "output_write_and_verify_wall_seconds": time.perf_counter() - start,
              "elapsed_after_imports_seconds": time.perf_counter() - wall,
              "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "formulation_order": ["increment", "les"], "component_order": list(COMPONENTS),
              "max_absolute_difference": max_abs.tolist(), "rms_difference": rms.tolist(),
              "fft_absolute_peak": peak.tolist(),
              "max_difference_over_fft_peak": [
                  [float(error / amplitude) if amplitude > 0 else None for error, amplitude in zip(row, peaks)]
                  for row, peaks in zip(max_abs, peak)],
              "max_fft_mass_deviation": np.max(np.abs(masses - 1), axis=(1, 2)).tolist(),
              "kernel_cache": None if args.kernel_cache is None else str(args.kernel_cache),
              "lmax": args.lmax, "input": str(args.input), "host": socket.gethostname(),
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "note": "The same projected input and derivative type are used, but the FFT applies "
                      "native-grid quadrature and the harmonic method truncates dealiased products. "
                      "Runs are sequential; filesystem-cache state is uncontrolled."}
    with metrics_path.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()

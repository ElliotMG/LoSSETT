"""Benchmark a full, decomposed three-pressure-level longitude-FFT map."""

import argparse
import json
import os
from pathlib import Path
import resource
import socket
import time

import numpy as np
import xarray as xr

from experiments.group_filter.disk_group_fft import build_kernels
from experiments.group_filter.fft_increment_split import (
    evaluate_row, prepare_split_fields, reconstruct_increment,
)
from experiments.group_filter.fft_kernel_cache import KernelCache
from experiments.group_filter.fft_les_filter import (
    evaluate_les_row, prepare_les_fields, reconstruct_les,
)
from lossett.calc.compute_group_increments import _solid_angles
from lossett.calc.group_increments import hydrostatic_radius, latlon_shell_fields
from tools.benchmark_real_fields import standard_atmosphere


COMPONENTS = ("total", "horizontal_isotropic", "horizontal_deviatoric", "vertical_normal", "mixed")


def calculate_map(latitude, longitude, radii, pressure, density, gravity, shells, scale, *,
                  progress=False, kernel_cache=None, shell_fields=latlon_shell_fields):
    """Calculate both formulations using freshly built or validated cached kernels."""
    nlat, nlon = len(latitude), len(longitude)
    weights = _solid_angles(latitude, longitude)
    directions = shells[0][0]
    velocities = np.stack([shell[1] for shell in shells])
    start = time.perf_counter()
    increment_fields = [
        prepare_split_fields(latitude, longitude, shell[1], shell[2], shell[3], weights, radius)
        for shell, radius in zip(shells, radii)
    ]
    les_fields = [prepare_les_fields(latitude, longitude, shell[1], weights) for shell in shells]
    preparation = time.perf_counter() - start
    result = np.empty((2, nlat, nlon, 5))
    masses = np.empty((2, nlat, nlon))
    filtered = np.empty_like(velocities)
    tensors = np.empty((nlat, nlon, 3, 3))
    kernel_seconds = 0.
    peak_kernel_bytes = 0
    coordinate_options = dict(coordinate_type="pressure", fluid="anelastic",
                              reference_density=density, gravity=gravity)
    start = time.perf_counter()
    for row in range(nlat):
        begin = time.perf_counter()
        if kernel_cache is None:
            targets, kernels = build_kernels(latitude, nlon, row, scale)
        else:
            targets, kernels = kernel_cache.load(row, "increment")
        kernel_seconds += time.perf_counter() - begin
        peak_kernel_bytes = max(peak_kernel_bytes, kernels.nbytes)
        increments = [evaluate_row(field, row, targets, kernels) for field in increment_fields]
        for col in range(nlon):
            raw = np.stack([item[0][col] for item in increments])
            split = np.stack([item[1][col] for item in increments])
            result[0, row, col] = reconstruct_increment(
                directions[row, col], velocities[:, row, col], pressure, radii,
                raw, split, **coordinate_options)
        masses[0, row] = increments[1][0][:, 6]
        del kernels
        begin = time.perf_counter()
        if kernel_cache is None:
            targets, kernels = build_kernels(latitude, nlon, row, scale, filter_kind="les")
        else:
            targets, kernels = kernel_cache.load(row, "les")
        kernel_seconds += time.perf_counter() - begin
        peak_kernel_bytes = max(peak_kernel_bytes, kernels.nbytes)
        for level, field in enumerate(les_fields):
            vector, tensor, mass = evaluate_les_row(field, row, targets, kernels)
            filtered[level, row] = vector
            if level == 1:
                tensors[row] = tensor
                masses[1, row] = mass
        if progress and (row % 20 == 0 or row == nlat - 1):
            print(f"row {row}/{nlat - 1}, {time.perf_counter() - start:.1f}s", flush=True)
    result[1] = reconstruct_les(latitude, longitude, radii, pressure, density, gravity, filtered, tensors,
                                shell_fields=shell_fields)
    for row in (0, nlat - 1):
        if np.isclose(abs(latitude[row]), np.pi / 2, rtol=0, atol=1e-14):
            result[:, row, 1:] = result[:, row, :1]
            masses[:, row, 1:] = masses[:, row, :1]
    if not np.isfinite(result).all() or not np.isfinite(masses).all():
        raise ArithmeticError("nonfinite transfer or kernel mass")
    np.testing.assert_allclose(result[..., 0], result[..., 1:].sum(axis=-1), rtol=2e-8, atol=1e-14)
    return result, masses, {"field_spectra_wall_seconds": preparation,
                            "rows_and_reconstruction_wall_seconds": time.perf_counter() - start,
                            "kernel_build_wall_seconds": kernel_seconds if kernel_cache is None else 0.,
                            "kernel_read_and_validate_wall_seconds": kernel_seconds if kernel_cache is not None else 0.,
                            "peak_single_kernel_spectrum_bytes": peak_kernel_bytes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new NetCDF output path")
    parser.add_argument("--support-km", type=float, default=1000.)
    parser.add_argument("--kernel-cache", type=Path, help="validated precomputed G/H kernel archive")
    args = parser.parse_args()
    metrics_path = args.output.with_suffix(".json")
    if args.output.exists() or metrics_path.exists():
        raise FileExistsError(f"output exists: {args.output} or {metrics_path}")
    if not np.isfinite(args.support_km) or args.support_km <= 0:
        raise ValueError("support must be positive and finite")
    process_wall, process_cpu = time.perf_counter(), time.process_time()
    with xr.open_dataset(args.input, decode_timedelta=False) as dataset:
        field = dataset.sel(pressure=[150., 200., 250.]).isel(time=0).load()
    pressure = np.asarray(field.pressure.values, dtype=float) * 100
    density, height, gravity = standard_atmosphere(pressure)
    radii = hydrostatic_radius(pressure, density, gravity, 6371000. + height[0])
    latitude = np.deg2rad(field.latitude.values)
    longitude = np.deg2rad(field.longitude.values)
    arrays = [np.asarray(field[name].transpose("pressure", "latitude", "longitude"), dtype=float)
              for name in ("u", "v", "w")]
    shells = [latlon_shell_fields(latitude, longitude, *(array[level] for array in arrays),
                                  radius=radii[level]) for level in range(3)]
    setup_wall = time.perf_counter() - process_wall
    compute_wall, compute_cpu = time.perf_counter(), time.process_time()
    scale = args.support_km * 1000 / (4 * radii[1])
    cache = None if args.kernel_cache is None else KernelCache(args.kernel_cache, latitude, len(longitude), scale)
    values, masses, stages = calculate_map(
        latitude, longitude, radii, pressure, density, gravity, shells, scale, progress=True, kernel_cache=cache)
    compute = {"wall_seconds": time.perf_counter() - compute_wall,
               "cpu_seconds": time.process_time() - compute_cpu}
    if np.max(np.abs(masses - 1)) > 0.01:
        raise ArithmeticError("kernel mass differs from unity by more than 1%")
    output = xr.Dataset(
        {"transfer": (("formulation", "latitude", "longitude", "component"), values,
                      {"units": "m2 s-3", "sign_convention": "positive is downscale"}),
         "kernel_mass": (("formulation", "latitude", "longitude"), masses)},
        coords={"formulation": ["increment", "les"], "latitude": field.latitude.values,
                "longitude": field.longitude.values, "component": list(COMPONENTS)},
        attrs={"source": str(args.input), "time_utc": str(field.time.values),
               "pressure_pa": float(pressure[1]), "g_support_radius_m": args.support_km * 1000,
               "normalization": "none", "mode": "fft_cached" if cache is not None else "fft"},
    )
    with xr.open_dataset(args.reference) as reference:
        for key in ("latitude", "longitude"):
            np.testing.assert_allclose(output[key].values, reference[key].values, rtol=0, atol=1e-10)
        for key in ("formulation", "component"):
            np.testing.assert_array_equal(output[key].values, reference[key].values)
        if (np.datetime64(output.attrs["time_utc"], "ns") != np.datetime64(reference.attrs["time_utc"], "ns")
                or output.attrs["pressure_pa"] != reference.attrs["pressure_pa"]
                or output.attrs["g_support_radius_m"] != reference.attrs["g_support_radius_m"]
                or args.input.resolve() != Path(reference.attrs["source"]).resolve()
                or output.attrs["normalization"] != reference.attrs["normalization"]):
            raise ValueError("reference metadata does not match the FFT workload")
        np.testing.assert_allclose(values, reference.transfer.values, rtol=2e-8, atol=1e-14)
        np.testing.assert_allclose(masses, reference.kernel_mass.values, rtol=0, atol=1e-12)
        difference = np.max(np.abs(values - reference.transfer.values), axis=(1, 2))
        mass_difference = float(np.max(np.abs(masses - reference.kernel_mass.values)))
    output_start = time.perf_counter()
    output.to_netcdf(args.output, mode="x")
    with xr.open_dataset(args.output) as saved:
        np.testing.assert_array_equal(saved.transfer.values, values)
        np.testing.assert_array_equal(saved.kernel_mass.values, masses)
    metrics = {"setup_wall_seconds": setup_wall, "compute": compute, **stages,
               "output_write_and_verify_wall_seconds": time.perf_counter() - output_start,
               "elapsed_after_imports_seconds": time.perf_counter() - process_wall,
               "process_cpu_seconds": time.process_time() - process_cpu,
               "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               "max_transfer_difference_by_formulation_component": difference.tolist(),
               "max_kernel_mass_difference": mass_difference,
               "source": str(args.input), "reference": str(args.reference),
               "kernel_cache": None if args.kernel_cache is None else str(args.kernel_cache),
               "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
               "note": "Kernel acquisition time is included in row time; reference comparison is excluded from compute."}
    with metrics_path.open("x") as handle:
        json.dump(metrics, handle, indent=2)
        handle.write("\n")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()

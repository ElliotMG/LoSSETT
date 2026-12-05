"""Compare a full harmonic LES pilot with an existing pairwise LES map."""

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
from experiments.group_filter.harmonic_les_filter import calculate_les
from lossett.calc.group_increments import hydrostatic_radius
from tools.benchmark_real_fields import standard_atmosphere


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lmax", type=int, required=True)
    parser.add_argument("--support-km", type=float, default=1000.)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--derivatives", choices=("spectral", "finite_difference"), default="spectral")
    args = parser.parse_args()
    metrics_path = args.output.with_suffix(".json")
    if args.output.exists() or metrics_path.exists():
        raise FileExistsError(f"output exists: {args.output} or {metrics_path}")
    if not np.isfinite(args.support_km) or args.support_km <= 0:
        raise ValueError("support must be positive and finite")

    start_wall, start_cpu = time.perf_counter(), time.process_time()
    with xr.open_dataset(args.input, decode_timedelta=False) as dataset:
        field = dataset.sel(pressure=[150., 200., 250.]).isel(time=0).load()
    pressure = np.asarray(field.pressure.values, dtype=float) * 100
    density, height, gravity = standard_atmosphere(pressure)
    radii = hydrostatic_radius(pressure, density, gravity, 6371000. + height[0])
    latitude = np.deg2rad(field.latitude.values)
    longitude = np.deg2rad(field.longitude.values)
    fields = [np.asarray(field[name].transpose("pressure", "latitude", "longitude"), dtype=float)
              for name in ("u", "v", "w")]
    setup_wall = time.perf_counter() - start_wall
    compute_wall, compute_cpu = time.perf_counter(), time.process_time()
    transfer, vectors, tensor = calculate_les(
        latitude, longitude, radii, pressure, density, gravity, *fields,
        args.support_km * 1000 / (4 * radii[1]), lmax=args.lmax, threads=args.threads,
        derivatives=args.derivatives)
    compute = {"wall_seconds": time.perf_counter() - compute_wall,
               "cpu_seconds": time.process_time() - compute_cpu}
    output = xr.Dataset(
        {"transfer": (("latitude", "longitude", "component"), transfer, {"units": "m2 s-3"}),
         "filtered_velocity": (("pressure", "latitude", "longitude", "cartesian"), vectors,
                               {"units": "m s-1"}),
         "filtered_velocity_product": (("latitude", "longitude", "cartesian", "cartesian_column"), tensor,
                                       {"units": "m2 s-2"})},
        coords={"latitude": field.latitude.values, "longitude": field.longitude.values,
                "pressure": field.pressure.values, "component": list(COMPONENTS),
                "cartesian": ["x", "y", "z"], "cartesian_column": ["x", "y", "z"]},
        attrs={"source": str(args.input), "time_utc": str(field.time.values),
               "pressure_pa": float(pressure[1]), "g_support_radius_m": args.support_km * 1000,
               "h_support_radius_m": args.support_km * 500, "input_projection_lmax": args.lmax,
               "product_analysis_lmax": 2 * args.lmax, "output_projection_lmax": args.lmax,
               "normalization": "continuous", "sign_convention": "positive is downscale",
               "method": "harmonic LES, dealiased velocity product",
               "horizontal_derivatives": args.derivatives, "radial_derivative": "pressure-level finite difference"},
    )
    with xr.open_dataset(args.reference) as reference:
        for key in ("latitude", "longitude"):
            np.testing.assert_allclose(output[key].values, reference[key].values, rtol=0, atol=1e-10)
        np.testing.assert_array_equal(output.component.values, reference.component.values)
        if (np.datetime64(output.attrs["time_utc"], "ns") != np.datetime64(reference.attrs["time_utc"], "ns")
                or output.attrs["pressure_pa"] != reference.attrs["pressure_pa"]
                or output.attrs["g_support_radius_m"] != reference.attrs["g_support_radius_m"]
                or reference.attrs["normalization"] != "none"
                or args.input.resolve() != Path(reference.attrs["source"]).resolve()):
            raise ValueError("reference metadata does not match the harmonic workload")
        reference_values = reference.transfer.sel(formulation="les").values
        if not np.isfinite(reference_values).all():
            raise ValueError("reference transfer is nonfinite")
        difference = transfer - reference_values
        peak = np.max(np.abs(reference_values), axis=(0, 1))
        max_abs = np.max(np.abs(difference), axis=(0, 1))
        rms = np.sqrt(np.mean(difference**2, axis=(0, 1)))
        relative = [float(error / amplitude) if amplitude > 0 else None for error, amplitude in zip(max_abs, peak)]
    output_start = time.perf_counter()
    output.to_netcdf(args.output, mode="x")
    with xr.open_dataset(args.output) as saved:
        np.testing.assert_array_equal(saved.transfer.values, transfer)
        np.testing.assert_array_equal(saved.filtered_velocity.values, vectors)
        np.testing.assert_array_equal(saved.filtered_velocity_product.values, tensor)
    metrics = {"setup_wall_seconds": setup_wall, "compute": compute,
               "output_write_and_verify_wall_seconds": time.perf_counter() - output_start,
               "elapsed_after_imports_seconds": time.perf_counter() - start_wall,
               "process_cpu_seconds": time.process_time() - start_cpu,
               "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               "component_order": list(COMPONENTS), "max_absolute_difference": max_abs.tolist(),
               "rms_difference": rms.tolist(), "reference_absolute_peak": peak.tolist(),
               "max_difference_over_reference_peak": relative,
               "lmax": args.lmax, "horizontal_derivatives": args.derivatives,
               "input": str(args.input), "reference": str(args.reference),
               "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
               "note": "Differences compare distinct spectral and discrete-quadrature operators; "
                       "no error threshold or equivalence claim is implied."}
    with metrics_path.open("x") as stream:
        json.dump(metrics, stream, indent=2)
        stream.write("\n")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()

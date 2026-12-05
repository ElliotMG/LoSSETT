"""Benchmark the original combined three-level decomposed pairwise map."""

import argparse
import json
import os
from pathlib import Path
import resource
import socket
import time

import numpy as np
import xarray as xr

from experiments.group_filter.pairwise_pilot.combined_map_pilot import CombinedMapCalculator
from experiments.group_filter.regional_pairwise_map import COMPONENTS, FORMULATIONS


def calculate_map(calc):
    nlat, nlon = len(calc.latitude), calc.nlon
    values = np.empty((2, nlat, nlon, len(COMPONENTS)))
    masses = np.empty((2, nlat, nlon))
    for row in range(nlat):
        pole = calc._origin_is_pole(row, 0)
        for col in range(1 if pole else nlon):
            for method_index, method in enumerate((calc.increment_at, calc.les_at)):
                value, mass = method(row, col, decomposition=True)
                if (value.shape != (5,) or not np.isfinite(value).all() or not np.isfinite(mass)
                        or abs(mass - 1) > calc.quadrature_tolerance
                        or not np.isclose(value[0], value[1:].sum(), rtol=1e-10, atol=1e-14)):
                    raise ArithmeticError(f"invalid result at row {row}, column {col}, method {method_index}")
                values[method_index, row, col] = value
                masses[method_index, row, col] = mass
        if pole:
            values[:, row, 1:] = values[:, row, :1]
            masses[:, row, 1:] = masses[:, row, :1]
        if row % 20 == 0 or row == nlat - 1:
            print(f"row {row}/{nlat - 1}", flush=True)
    return values, masses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--support-km", type=float, default=1000.)
    args = parser.parse_args()
    metrics_path = args.output.with_suffix(".json")
    if args.output.exists() or metrics_path.exists():
        raise FileExistsError(f"output exists: {args.output} or {metrics_path}")
    if not np.isfinite(args.support_km) or args.support_km <= 0:
        parser.error("support must be positive and finite")

    start, cpu = time.perf_counter(), time.process_time()
    calc = CombinedMapCalculator(args.input, args.support_km)
    setup = {"wall_seconds": time.perf_counter() - start, "cpu_seconds": time.process_time() - cpu}
    start, cpu = time.perf_counter(), time.process_time()
    values, masses = calculate_map(calc)
    compute = {"wall_seconds": time.perf_counter() - start, "cpu_seconds": time.process_time() - cpu}
    output = xr.Dataset(
        {"transfer": (("formulation", "latitude", "longitude", "component"), values,
                      {"units": "m2 s-3", "sign_convention": "positive is downscale"}),
         "kernel_mass": (("formulation", "latitude", "longitude"), masses)},
        coords={"formulation": list(FORMULATIONS), "latitude": np.rad2deg(calc.latitude),
                "longitude": np.rad2deg(calc.longitude), "component": list(COMPONENTS)},
        attrs={"source": str(args.input.resolve()), "time_utc": str(calc.field.time.values),
               "pressure_pa": float(calc.pressure[1]), "g_support_radius_m": args.support_km * 1000,
               "normalization": "none", "mode": "combined_pairwise",
               "horizontal_derivatives": "finite difference"},
    )
    start = time.perf_counter()
    output.to_netcdf(args.output, mode="x")
    with xr.open_dataset(args.output) as saved:
        np.testing.assert_array_equal(saved.transfer.values, values)
        np.testing.assert_array_equal(saved.kernel_mass.values, masses)
    metrics = {
        "setup": setup, "compute": compute, "output_write_and_verify_wall_seconds": time.perf_counter() - start,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "ring_builds": calc.ring_builds, "ring_evictions": calc.ring_evictions,
        "filter_evaluations": calc.filter_calls, "middle_filter_cache_hits": calc.cache_hits,
        "vector_only_filter_calls": calc.vector_only_calls,
        "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "note": "Compute includes ring construction and any Numba compilation or cache loading; "
                "RSS is peak for the entire process. Poles are evaluated once.",
    }
    with metrics_path.open("x") as stream:
        json.dump(metrics, stream, indent=2)
        stream.write("\n")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()

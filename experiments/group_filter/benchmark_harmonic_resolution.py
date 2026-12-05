"""Compare paired harmonic transfers with real-grid pairwise total and ring references."""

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
    parser.add_argument("--total-reference", type=Path, required=True)
    parser.add_argument("--ring-reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lmax", type=int, required=True)
    parser.add_argument("--support-km", type=float, default=1000.)
    args = parser.parse_args()
    metrics_path = args.output.with_suffix(".json")
    if args.output.exists() or metrics_path.exists():
        raise FileExistsError(f"output exists: {args.output} or {metrics_path}")
    if not np.isfinite(args.support_km) or args.support_km <= 0:
        raise ValueError("support must be positive and finite")
    start = time.perf_counter()
    with xr.open_dataset(args.input, decode_timedelta=False) as dataset:
        field = dataset.sel(pressure=[150., 200., 250.]).isel(time=0).load()
    pressure = np.asarray(field.pressure.values, dtype=float) * 100
    density, height, gravity = standard_atmosphere(pressure)
    radii = hydrostatic_radius(pressure, density, gravity, 6371000. + height[0])
    latitude, longitude = np.deg2rad(field.latitude.values), np.deg2rad(field.longitude.values)
    fields = [np.asarray(field[name].transpose("pressure", "latitude", "longitude"), dtype=float)
              for name in ("u", "v", "w")]
    scale = args.support_km * 1000 / (4 * radii[1])
    setup_seconds = time.perf_counter() - start
    start = time.perf_counter()
    increment = calculate_increment(latitude, longitude, radii, pressure, density, gravity, *fields,
                                    scale, lmax=args.lmax)
    increment_seconds = time.perf_counter() - start
    print(f"increment computed in {increment_seconds:.2f} s", flush=True)
    start = time.perf_counter()
    les = calculate_les(latitude, longitude, radii, pressure, density, gravity, *fields,
                        scale, lmax=args.lmax)[0]
    les_seconds = time.perf_counter() - start
    values = np.stack((increment, les))
    with xr.open_dataset(args.total_reference) as reference:
        for coordinate in ("latitude", "longitude"):
            np.testing.assert_allclose(field[coordinate].values, reference[coordinate].values, rtol=0, atol=1e-10)
        if (Path(reference.attrs["velocity_source"]).resolve() != args.input.resolve()
                or np.datetime64(reference.time.values[0], "ns") != np.datetime64(field.time.values, "ns")
                or reference.pressure.values[0] != 20000.
                or not np.isclose(reference.g_support_radius_m.values.item(), args.support_km * 1000, atol=1e-6)
                or reference.attrs["normalization"] != "none"):
            raise ValueError("total reference does not match the harmonic workload")
        expected = reference.transfer.isel(time=0, pressure=0, mollifier_scale=0).sel(
            formulation=["increment", "les"], component="total").transpose(
                "formulation", "latitude", "longitude").values
    if not np.isfinite(expected).all():
        raise ValueError("total reference is nonfinite")
    differences = values[..., 0] - expected
    max_abs = np.max(np.abs(differences), axis=(1, 2))
    rms = np.sqrt(np.mean(differences**2, axis=(1, 2)))
    peak = np.max(np.abs(expected), axis=(1, 2))
    with xr.open_dataset(args.ring_reference) as reference:
        if Path(reference.attrs["source"]).resolve() != args.input.resolve():
            raise ValueError("decomposed reference uses a different input")
        if "g_support_radius" in reference.dims:
            supports = np.asarray(reference.g_support_radius.values)
            matches = np.flatnonzero(np.isclose(supports, args.support_km * 1000, rtol=0, atol=1e-6))
            if len(matches) != 1 or np.datetime64(reference.time.values, "ns") != np.datetime64(field.time.values, "ns"):
                raise ValueError("regional reference uses a different support or time")
            reference = reference.isel(g_support_radius=int(matches[0]))
        elif reference.attrs["g_support_radius_km"] != args.support_km:
            raise ValueError("ring reference uses a different support")
        np.testing.assert_array_equal(reference.component.values, COMPONENTS)
        rows = np.array([int(np.argmin(np.abs(field.latitude.values - value)))
                         for value in reference.latitude.values])
        cols = np.array([int(np.argmin(np.abs(field.longitude.values - value)))
                         for value in reference.longitude.values])
        np.testing.assert_allclose(field.latitude.values[rows], reference.latitude.values, rtol=0, atol=1e-10)
        np.testing.assert_allclose(field.longitude.values[cols], reference.longitude.values, rtol=0, atol=1e-10)
        expected_rings = reference.transfer.sel(formulation=["increment", "les"]).transpose(
            "formulation", "latitude", "longitude", "component").values
    if not np.isfinite(expected_rings).all():
        raise ValueError("ring reference is nonfinite")
    ring_difference = values[:, rows][:, :, cols] - expected_rings
    output = xr.Dataset(
        {"transfer": (("formulation", "latitude", "longitude", "component"), values, {"units": "m2 s-3"})},
        coords={"formulation": ["increment", "les"], "latitude": field.latitude.values,
                "longitude": field.longitude.values, "component": list(COMPONENTS)},
        attrs={"source": str(args.input), "time_utc": str(field.time.values),
               "pressure_pa": float(pressure[1]), "g_support_radius_m": args.support_km * 1000,
               "input_projection_lmax": args.lmax, "increment_product_analysis_lmax": 3 * args.lmax,
               "les_product_analysis_lmax": 2 * args.lmax, "output_projection_lmax": args.lmax,
               "normalization": "continuous", "horizontal_derivatives": "spectral",
               "radial_derivative": "pressure-level finite difference", "sign_convention": "positive is downscale"},
    )
    start = time.perf_counter()
    output.to_netcdf(args.output, mode="x")
    with xr.open_dataset(args.output) as saved:
        np.testing.assert_array_equal(saved.transfer.values, values)
    report = {"input": str(args.input), "total_reference": str(args.total_reference),
              "ring_reference": str(args.ring_reference), "lmax": args.lmax, "g_support_km": args.support_km,
              "formulation_order": ["increment", "les"], "component_order": list(COMPONENTS),
              "full_total_max_abs_difference": max_abs.tolist(), "full_total_rms_difference": rms.tolist(),
              "full_total_reference_abs_peak": peak.tolist(),
              "ring_component_max_abs_difference": np.max(np.abs(ring_difference), axis=(1, 2)).tolist(),
              "ring_component_rms_difference": np.sqrt(np.mean(ring_difference**2, axis=(1, 2))).tolist(),
              "ring_latitudes_degrees": field.latitude.values[rows].tolist(),
              "ring_longitude_count": len(cols),
              "setup_wall_seconds": setup_seconds, "increment_wall_seconds": increment_seconds,
              "les_wall_seconds": les_seconds, "output_write_and_verify_wall_seconds": time.perf_counter() - start,
              "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "note": "The pairwise references use finite-difference derivatives and cell quadrature. "
                      "Input bandwidths differ between independently preprocessed resolutions."}
    with metrics_path.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

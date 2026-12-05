"""Compare fixed-field harmonic transfers on nested grids and with pairwise sums."""

import argparse
import json
import os
from pathlib import Path
import resource
import socket
import subprocess
import sys
import time

import ducc0
import numpy as np
import xarray as xr

from experiments.group_filter.benchmark_fft_map import COMPONENTS
from experiments.group_filter.harmonic_increment_filter import calculate_increment
from experiments.group_filter.harmonic_les_filter import calculate_les
from experiments.group_filter.harmonic_vector_filter import _validate_grid, _validate_velocity
from lossett.calc.compute_group_increments import _solid_angles
from lossett.calc.group_increments import hydrostatic_radius
from tools.benchmark_real_fields import standard_atmosphere


DEFAULT_ORIGINS = ((-34.5, -70.875), (0., 0.), (45., -45.),
                   (87., 0.), (-90., 0.), (90., 0.))


def nearest_origins(latitude, longitude, requested):
    """Resolve requested degrees to common nodes of the base grid."""
    origins = []
    for target_lat, target_lon in requested:
        if not np.isfinite(target_lat) or not np.isfinite(target_lon) or abs(target_lat) > 90:
            raise ValueError("sample origins must be finite and latitude within [-90, 90]")
        row = np.argmin(np.abs(latitude - np.deg2rad(target_lat)))
        col = np.argmin(np.abs(np.angle(np.exp(1j * (longitude - np.deg2rad(target_lon))))))
        origins.append((float(np.rad2deg(latitude[row])), float(np.rad2deg(longitude[col]))))
    return origins


def project_field(field, lmax, threads):
    """Project all levels once, preserving spin-1 and spin-0 coefficients."""
    lat, lon = _validate_grid(np.deg2rad(field.latitude.values), np.deg2rad(field.longitude.values),
                              lmax, threads, 2)
    options = dict(geometry="CC", lmax=lmax, nthreads=threads, phi0=float(lon[0]))
    tangent, radial = [], []
    for level in range(3):
        u, v, w = _validate_velocity(
            lat, lon, *(np.asarray(field[name].isel(pressure=level).transpose("latitude", "longitude"),
                                   dtype=float) for name in ("u", "v", "w")))
        tangent.append(ducc0.sht.analysis_2d(map=np.stack((-v, u))[:, ::-1], spin=1, **options))
        radial.append(ducc0.sht.analysis_2d(map=w[None, ::-1], spin=0, **options))
    return np.stack(tangent), np.stack(radial)


def synthesize_field(tangent, radial, lat, lon, lmax, threads):
    options = dict(geometry="CC", lmax=lmax, nthreads=threads, phi0=float(lon[0]),
                   ntheta=len(lat), nphi=len(lon))
    fields = [[], [], []]
    for vector_coefficients, scalar_coefficients in zip(tangent, radial):
        vector = ducc0.sht.synthesis_2d(alm=vector_coefficients, spin=1, **options)[:, ::-1]
        scalar = ducc0.sht.synthesis_2d(alm=scalar_coefficients, spin=0, **options)[0, ::-1]
        for collection, value in zip(fields, (vector[1], -vector[0], scalar)):
            collection.append(value)
    return [np.stack(value) for value in fields]


def difference_metrics(actual, reference, latitude, longitude):
    """Measure each component on a common grid, with cell-area weights."""
    difference = actual - reference
    if not np.isfinite(difference).all():
        raise ArithmeticError("nonfinite transfer difference")
    weights = _solid_angles(latitude, longitude)
    lat_degrees = np.rad2deg(latitude)
    bands = {"global": np.ones(len(latitude), dtype=bool),
             "tropics": np.abs(lat_degrees) <= 30,
             "midlatitudes": (np.abs(lat_degrees) > 30) & (np.abs(lat_degrees) <= 60),
             "high_latitudes": np.abs(lat_degrees) > 60}
    result = {}
    for name, selected in bands.items():
        band = difference[:, selected]
        area = weights[selected]
        rms = np.sqrt(np.sum(band**2 * area[None, ..., None], axis=(1, 2)) / area.sum())
        result[name] = {"area_weighted_rms": rms.tolist(),
                        "max_abs": np.max(np.abs(band), axis=(1, 2)).tolist()}
    result["poles_max_abs"] = np.max(np.abs(difference[:, [0, -1]]), axis=(1, 2)).tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lmax", type=int, required=True, help="harmonic calculation and output degree")
    parser.add_argument("--input-lmax", type=int, help="input projection degree (default: --lmax)")
    parser.add_argument("--base-nlat", type=int, required=True)
    parser.add_argument("--base-nlon", type=int, required=True)
    parser.add_argument("--factors", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--support-km", type=float, default=2000.)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--origin", type=float, nargs=2, action="append", metavar=("LAT", "LON"),
                        help="pairwise sample origin in degrees; may be supplied more than once")
    args = parser.parse_args()
    input_lmax = args.lmax if args.input_lmax is None else args.input_lmax
    if input_lmax < 2 or input_lmax > args.lmax:
        raise ValueError("input degree must be between 2 and the calculation degree")
    if (args.factors[0] != 1 or len(args.factors) < 2
            or any(a >= b or b % a for a, b in zip(args.factors, args.factors[1:]))):
        raise ValueError("factors must start at one and each must be a larger multiple of the previous")
    if not np.isfinite(args.support_km) or args.support_km <= 0:
        raise ValueError("support must be positive and finite")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    with xr.open_dataset(args.input, decode_timedelta=False) as source:
        field = source.sel(pressure=[150., 200., 250.]).isel(time=0).load()
    lon0 = float(np.deg2rad(field.longitude.values[0]))
    base_lat = np.linspace(-np.pi / 2, np.pi / 2, args.base_nlat)
    base_lon = lon0 + np.arange(args.base_nlon) * 2 * np.pi / args.base_nlon
    _validate_grid(base_lat, base_lon, args.lmax, args.threads, 2)
    common_origins = nearest_origins(base_lat, base_lon, args.origin or DEFAULT_ORIGINS)
    origin_arguments = [value for lat, lon in common_origins for value in ("--origin", str(lat), str(lon))]
    pressure = np.asarray(field.pressure.values, dtype=float) * 100
    density, height, gravity = standard_atmosphere(pressure)
    radii = hydrostatic_radius(pressure, density, gravity, 6371000. + height[0])
    scale = args.support_km * 1000 / (4 * radii[1])
    start = time.perf_counter()
    tangent, radial = project_field(field, input_lmax, args.threads)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / "coefficients.npz").open("xb") as stream:
        np.savez(stream, tangent=tangent, radial=radial, pressure=pressure, density=density,
                 radii=radii, gravity=gravity, longitude_origin=lon0, input_lmax=input_lmax,
                 calculation_lmax=args.lmax, scale=scale)
    grids = []
    for factor in args.factors:
        lat = np.linspace(-np.pi / 2, np.pi / 2, factor * (args.base_nlat - 1) + 1)
        lon = lon0 + np.arange(factor * args.base_nlon) * 2 * np.pi / (factor * args.base_nlon)
        fields = synthesize_field(tangent, radial, lat, lon, input_lmax, args.threads)
        source_path = (args.output_dir / f"field_{factor}.nc").resolve()
        result_path = (args.output_dir / f"transfer_{factor}.nc").resolve()
        coords = {"time": [field.time.values], "pressure": field.pressure.values,
                  "latitude": np.rad2deg(lat), "longitude": np.rad2deg(lon)}
        xr.Dataset({name: (("time", "pressure", "latitude", "longitude"), value[None])
                    for name, value in zip(("u", "v", "w"), fields)}, coords=coords).to_netcdf(source_path, mode="x")
        timings = {}
        started = time.perf_counter()
        increment = calculate_increment(lat, lon, radii, pressure, density, gravity, *fields, scale,
                                        lmax=args.lmax, threads=args.threads)
        timings["increment_seconds"] = time.perf_counter() - started
        started = time.perf_counter()
        les = calculate_les(lat, lon, radii, pressure, density, gravity, *fields, scale,
                            lmax=args.lmax, threads=args.threads)[0]
        timings["les_seconds"] = time.perf_counter() - started
        values = np.stack((increment, les))
        xr.Dataset(
            {"transfer": (("formulation", "latitude", "longitude", "component"), values)},
            coords={"formulation": ["increment", "les"], "latitude": coords["latitude"],
                    "longitude": coords["longitude"], "component": list(COMPONENTS)},
            attrs={"source": str(source_path), "time_utc": str(field.time.values), "pressure_pa": pressure[1],
                   "horizontal_derivatives": "spectral", "input_projection_lmax": args.lmax,
                   "fixed_field_input_lmax": input_lmax,
                   "increment_output_projection_lmax": args.lmax, "g_support_radius_m": args.support_km * 1000},
        ).to_netcdf(result_path, mode="x")
        closure = np.max(np.abs(values[..., 0] - values[..., 1:].sum(axis=-1)), axis=(1, 2))
        grids.append({"factor": factor, "shape": [len(lat), len(lon)], "field": str(source_path),
                      "transfer": str(result_path), "closure_max_abs": closure.tolist(), **timings})
        print(f"factor {factor}: transfers complete; checking sampled pairwise sums", flush=True)
        for formulation in ("increment", "les"):
            output = args.output_dir / f"pairwise_{formulation}_{factor}.json"
            subprocess.run([sys.executable, "-m", f"experiments.group_filter.validate_harmonic_{formulation}_real",
                            "--input", str(source_path), "--harmonic", str(result_path),
                            "--output", str(output), *origin_arguments], check=True)
    with xr.open_dataset(grids[-1]["transfer"]) as dataset:
        reference = dataset.transfer.values
    for record in grids:
        factor = record["factor"]
        step = args.factors[-1] // factor
        lat = np.linspace(-np.pi / 2, np.pi / 2, factor * (args.base_nlat - 1) + 1)
        lon = lon0 + np.arange(factor * args.base_nlon) * 2 * np.pi / (factor * args.base_nlon)
        with xr.open_dataset(record["transfer"]) as dataset:
            values = dataset.transfer.values
        record["difference_from_finest"] = difference_metrics(values, reference[:, ::step, ::step], lat, lon)
        record["sampled_pairwise"] = {}
        for formulation in ("increment", "les"):
            path = args.output_dir / f"pairwise_{formulation}_{factor}.json"
            with path.open() as stream:
                sampled = json.load(stream)["origins"]
            actual_origins = [(item["latitude_degrees"], item["longitude_degrees"]) for item in sampled]
            np.testing.assert_allclose(actual_origins, common_origins, rtol=0, atol=1e-10)
            record["sampled_pairwise"][formulation] = sampled
    summary = {"input": str(args.input.resolve()), "coefficients": str((args.output_dir / "coefficients.npz").resolve()),
               "input_lmax": input_lmax, "calculation_lmax": args.lmax,
               "product_analysis_lmax": {"increment": 3 * args.lmax, "les": 2 * args.lmax},
               "output_lmax": args.lmax, "support_km": args.support_km, "threads": args.threads,
               "formulations": ["increment", "les"], "components": list(COMPONENTS), "grids": grids,
               "elapsed_seconds": time.perf_counter() - start,
               "peak_rss_kib_main_process": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
               "note": "Nested-grid differences test fixed-bandwidth grid invariance, not input-resolution "
                       "convergence. Pairwise sums use the same projected field but do not truncate nonlinear "
                       "moments to the harmonic output degree, so remaining differences include truncation."}
    with (args.output_dir / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

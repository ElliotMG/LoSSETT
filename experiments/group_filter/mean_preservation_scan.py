"""Measure scalar G-filter global-mean drift for raw and row-normalized weights."""

import argparse
import json
import os
import socket
import sys

import numpy as np
import xarray as xr

from g_vector_tensor_support_scan import RADIUS, ROOT, moment_kernels
from h_twice_quadrature_study import clenshaw_curtis_weights
from lossett.calc.compute_group_increments import _solid_angles


def zonal_field_statistics(u, v, w):
    u, v, w = (np.asarray(value, dtype=np.float64) for value in (u, v, w))
    if u.ndim != 2 or v.shape != u.shape or w.shape != u.shape:
        raise ValueError("velocity components must have matching latitude-longitude shapes")
    if not all(np.isfinite(value).all() for value in (u, v, w)):
        raise ValueError("input velocity must be finite")
    fields = np.stack((np.ones_like(w), w, (u*u + v*v + w*w) / 2), axis=-1)
    return fields.mean(axis=1), (fields**2).mean(axis=1)


def ring_average_filter(latitude, nlon, row_weights, zonal_fields, support, kernel):
    """Return zonal means of raw filtered scalars and the raw mass on each ring."""
    latitude = np.asarray(latitude)
    row_weights = np.asarray(row_weights)
    zonal_fields = np.asarray(zonal_fields)
    if (latitude.ndim != 1 or row_weights.shape != latitude.shape or zonal_fields.ndim != 2
            or zonal_fields.shape[0] != latitude.size):
        raise ValueError("latitude, row weights and zonal field shapes do not match")
    if nlon < 4 or not 0 < support <= np.pi:
        raise ValueError("longitude count and support must be valid")
    cos_lon = np.cos(2 * np.pi * np.arange(nlon) / nlon)
    sin_lat, cos_lat = np.sin(latitude), np.cos(latitude)
    filtered = np.empty_like(zonal_fields, dtype=float)
    masses = np.empty(len(latitude))
    for i, origin in enumerate(latitude):
        rows = np.flatnonzero(np.abs(latitude - origin) <= support + 1e-12)
        cosine = sin_lat[i] * sin_lat[rows, None] + cos_lat[i] * cos_lat[rows, None] * cos_lon
        distance = np.arccos(np.clip(cosine, -1, 1))
        inside = distance < support
        values = np.zeros_like(distance)
        values[inside] = kernel(distance[inside])
        weighted_ring = row_weights[rows] * values.sum(axis=1)
        mass = weighted_ring.sum()
        if not np.isfinite(mass) or mass <= 0:
            raise ValueError(f"nonpositive or nonfinite kernel mass at latitude row {i}")
        filtered[i] = weighted_ring @ zonal_fields[rows]
        masses[i] = mass
    return filtered, masses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--velocity-file", required=True)
    parser.add_argument("--radii-km", nargs="+", type=float, default=(100., 200., 400., 1000.))
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    if any(not 0 < radius < np.pi * RADIUS / 1000 for radius in args.radii_km):
        parser.error("G radii must be positive and smaller than pi times the sphere radius")
    with xr.open_dataset(args.velocity_file, decode_timedelta=False) as source:
        field = source.isel(time=0).sel(pressure=200.).load()
    latitude = np.deg2rad(field.latitude.values)
    longitude = np.deg2rad(field.longitude.values)
    cell = _solid_angles(latitude, longitude)
    nlat, nlon = len(latitude), len(longitude)
    u, v, w = (field[name].transpose("latitude", "longitude").values for name in ("u", "v", "w"))
    zonal, zonal_squares = zonal_field_statistics(u, v, w)
    quadratures = {
        "cell": cell[:, 0],
        "clenshaw_curtis": clenshaw_curtis_weights(nlat - 1) * 2 * np.pi / nlon,
    }
    results = []
    for radius_km in args.radii_km:
        splines, support = moment_kernels(radius_km * 1000 / (4 * RADIUS))
        for name, row_weights in quadratures.items():
            raw, mass = ring_average_filter(latitude, nlon, row_weights, zonal, support, splines[0])
            row = raw / mass[:, None]
            weight = nlon * row_weights / (4 * np.pi)
            input_mean, raw_mean, row_mean = weight @ zonal, weight @ raw, weight @ row
            rms = np.sqrt(weight @ zonal_squares)
            for index, field_name in enumerate(("constant", "radial_velocity", "kinetic_energy")):
                if rms[index] <= 0:
                    raise ValueError(f"{field_name} has zero RMS")
                results.append({
                    "G_radius_km": radius_km, "quadrature": name, "field": field_name,
                    "input_mean": float(input_mean[index]), "field_rms": float(rms[index]),
                    "raw_mean": float(raw_mean[index]), "row_mean": float(row_mean[index]),
                    "raw_mean_drift_over_rms": float((raw_mean[index] - input_mean[index]) / rms[index]),
                    "row_mean_drift_over_rms": float((row_mean[index] - input_mean[index]) / rms[index]),
                    "max_kernel_mass_error": float(np.max(np.abs(mass - 1))),
                })
        print(f"Finished G radius {radius_km:g} km", flush=True)
    out = ROOT / f"mean_preservation_scan_{args.tag}"
    out.mkdir(exist_ok=False)
    with (out / "results.json").open("x") as stream:
        json.dump({
            "host": socket.gethostname(), "job_id": os.environ.get("SLURM_JOB_ID"),
            "python": sys.executable, "numpy_version": np.__version__, "velocity_file": args.velocity_file,
            "pressure_hPa": 200, "grid_shape": [nlat, nlon],
            "caveats": "scalar G filter only; global means use the same quadrature for input and output; "
                       "drift is normalized by the input field RMS, not the input mean",
            "results": results,
        }, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()

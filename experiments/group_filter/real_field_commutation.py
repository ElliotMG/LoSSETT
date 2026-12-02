"""Compare raw and row-normalized discrete commutators on a real shell."""

import argparse
import json
import os
import socket
import sys

import numpy as np
import xarray as xr

from cc_pipeline_commutation import direction, filter_at, local_derivatives
from g_vector_tensor_support_scan import RADIUS, ROOT, moment_kernels
from h_twice_quadrature_study import clenshaw_curtis_weights
from lossett.calc.compute_group_increments import _solid_angles
from lossett.calc.group_increments import latlon_shell_fields


def prepare_field(latitude, longitude, u, v, w):
    points, velocity, derivative, scalar_gradient = latlon_shell_fields(
        latitude, longitude, u, v, w, radius=1.,
    )
    radial = np.sum(velocity * points, axis=-1)
    horizontal = velocity - radial[..., None] * points
    curl_vector = np.stack((derivative[..., 2, 1] - derivative[..., 1, 2],
                            derivative[..., 0, 2] - derivative[..., 2, 0],
                            derivative[..., 1, 0] - derivative[..., 0, 1]), axis=-1)
    return {
        "latitude": latitude, "longitude": longitude, "points": points, "scalar": np.asarray(w),
        "gradient": horizontal, "rotation": horizontal, "discrete_gradient": scalar_gradient,
        "divergence": np.trace(derivative, axis1=-2, axis2=-1),
        "curl": np.sum(curl_vector * points, axis=-1),
    }


def compare_at(data, weights, splines, support, row, column):
    latitude, longitude = data["latitude"], data["longitude"]
    if not 0 < row < len(latitude) - 1:
        raise ValueError("the origin must be away from the pole and latitude endpoints")
    lat, lon = latitude[row], longitude[column]
    dlat, dlon = latitude[1] - latitude[0], longitude[1] - longitude[0]
    cache = {}

    def raw(origin):
        key = tuple(origin)
        if key not in cache:
            cache[key] = filter_at(origin, data, weights, splines, support, return_mass=True)
        return cache[key]

    center = raw(direction(lat, lon))
    if not np.isfinite(center[6]) or center[6] <= 0:
        raise ValueError("row normalization requires a positive finite kernel mass")

    result = {}
    for normalization in ("none", "row"):
        def evaluate(origin):
            values = raw(origin)
            if normalization == "none":
                return values[:6]
            mass = values[6]
            if not np.isfinite(mass) or mass <= 0:
                raise ValueError("row normalization requires a positive finite kernel mass")
            return tuple(value / mass for value in values[:6])

        filtered = evaluate(direction(lat, lon))
        grad, div, curl = local_derivatives(lat, lon, dlat, dlon, evaluate)
        result[normalization] = np.array([
            np.linalg.norm(filtered[3] - grad), abs(filtered[4] - div), abs(filtered[5] - curl),
        ])
    return result, center[6]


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
    latitude, longitude = np.deg2rad(field.latitude.values), np.deg2rad(field.longitude.values)
    weights = _solid_angles(latitude, longitude)
    u, v, w = (np.asarray(field[name].transpose("latitude", "longitude").values, dtype=np.float64)
               for name in ("u", "v", "w"))
    data = prepare_field(latitude, longitude, u, v, w)
    nlat, nlon = len(latitude), len(longitude)
    quadratures = {
        "cell": weights,
        "clenshaw_curtis": np.broadcast_to(
            clenshaw_curtis_weights(nlat - 1)[:, None] * 2 * np.pi / nlon, (nlat, nlon)),
    }
    results = []
    for radius_km in args.radii_km:
        splines, support = moment_kernels(radius_km * 1000 / (4 * RADIUS))
        for quadrature, area in quadratures.items():
            rms = np.array([
                np.sqrt(np.sum(area * np.sum(data["discrete_gradient"]**2, axis=-1)) / (4 * np.pi)),
                np.sqrt(np.sum(area * data["divergence"]**2) / (4 * np.pi)),
                np.sqrt(np.sum(area * data["curl"]**2) / (4 * np.pi)),
            ])
            if np.any(~np.isfinite(rms)) or np.any(rms <= 0):
                raise ValueError("input derivative RMS must be positive and finite")
            for requested_latitude in (0., 45., 80., 85.):
                row = int(np.argmin(np.abs(latitude - np.deg2rad(requested_latitude))))
                for column in (0, nlon // 4, nlon // 2, 3 * nlon // 4):
                    errors, mass = compare_at(data, area, splines, support, row, column)
                    results.append({
                        "G_radius_km": radius_km, "quadrature": quadrature,
                        "latitude_degrees": float(np.rad2deg(latitude[row])),
                        "longitude_degrees": float(np.rad2deg(longitude[column])),
                        "kernel_mass": float(mass),
                        "derivative_rms_per_m": (rms / RADIUS).tolist(),
                        "raw_commutators_per_m": (errors["none"] / RADIUS).tolist(),
                        "row_commutators_per_m": (errors["row"] / RADIUS).tolist(),
                        "raw_commutators_over_rms": (errors["none"] / rms).tolist(),
                        "row_commutators_over_rms": (errors["row"] / rms).tolist(),
                    })
        print(f"Finished G radius {radius_km:g} km", flush=True)
    out = ROOT / f"real_field_commutation_{args.tag}"
    out.mkdir(exist_ok=False)
    with (out / "results.json").open("x") as stream:
        json.dump({
            "host": socket.gethostname(), "job_id": os.environ.get("SLURM_JOB_ID"),
            "python": sys.executable, "numpy_version": np.__version__, "velocity_file": args.velocity_file,
            "pressure_hPa": 200, "grid_shape": [nlat, nlon],
            "channels": ["gradient of radial velocity", "divergence of horizontal velocity",
                         "curl of horizontal velocity"],
            "caveats": "discrete lat-lon derivatives; sampled non-polar origins; G moments from "
                       "quadrature and interpolation; commutators normalized by global RMS of "
                       "each unfiltered discrete derivative",
            "results": results,
        }, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()

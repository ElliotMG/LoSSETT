"""Measure discrete FFT filter commutators for a manufactured spherical field."""

import argparse
import json
import os
from pathlib import Path
import socket
import time

import ducc0
import numpy as np

from experiments.group_filter.disk_group_fft import build_kernels
from experiments.group_filter.fft_les_filter import evaluate_les_row, prepare_les_fields
from experiments.group_filter.harmonic_derivatives import spectral_scalar_gradient, spectral_shell_fields
from lossett.calc.compute_group_increments import _solid_angles
from lossett.calc.group_increments import latlon_shell_fields


def grid(nlat, nlon):
    latitude = np.linspace(-np.pi / 2, np.pi / 2, nlat)
    longitude = 0.37 + np.arange(nlon) * 2 * np.pi / nlon
    lat, lon = np.meshgrid(latitude, longitude, indexing="ij")
    normal = np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)
    east = np.stack((-np.sin(lon), np.cos(lon), np.zeros_like(lon)), axis=-1)
    north = np.stack((-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)), axis=-1)
    return latitude, longitude, normal, east, north


def components(vector, east, north):
    return np.sum(vector * east, axis=-1), np.sum(vector * north, axis=-1)


def div_curl(horizontal, normal):
    curl_vector = np.stack((horizontal[..., 2, 1] - horizontal[..., 1, 2],
                            horizontal[..., 0, 2] - horizontal[..., 2, 0],
                            horizontal[..., 1, 0] - horizontal[..., 0, 1]), axis=-1)
    return np.trace(horizontal, axis1=-2, axis2=-1), np.sum(normal * curl_vector, axis=-1)


def fft_commutator_errors(nlat, nlon, kind, quadrature="cell", *, scale=0.45):
    lat, lon, normal, east, north = grid(nlat, nlon)
    scalar = normal[..., 0] * normal[..., 2]
    gradient = np.stack((normal[..., 2], np.zeros_like(scalar), normal[..., 0]), axis=-1)
    gradient -= 2 * scalar[..., None] * normal
    rotation = np.cross(normal, gradient)
    if quadrature == "cell":
        weights = _solid_angles(lat, lon)
    elif quadrature == "clenshaw_curtis":
        weights = np.broadcast_to(ducc0.sht.get_gridweights("CC", nlat)[::-1, None] / nlon, (nlat, nlon))
    else:
        raise ValueError("unknown quadrature")
    zero = np.zeros_like(scalar)
    lmax = min(16, nlat - 2, (nlon - 1) // 2)
    inputs = [scalar[..., None] * normal, gradient, rotation]
    for derivative_kind in ("spectral", "finite_difference"):
        if derivative_kind == "spectral":
            scalar_gradient = spectral_scalar_gradient(lat, lon, scalar, lmax=lmax)
            derivative, options = spectral_shell_fields, {"lmax": lmax}
        else:
            scalar_gradient = latlon_shell_fields(lat, lon, zero, zero, scalar, radius=1.)[3]
            derivative, options = latlon_shell_fields, {}
        _, _, grad_derivative, _ = derivative(
            lat, lon, *components(gradient, east, north), zero, radius=1., **options)
        _, _, rot_derivative, _ = derivative(
            lat, lon, *components(rotation, east, north), zero, radius=1., **options)
        divergence, _ = div_curl(grad_derivative, normal)
        _, curl = div_curl(rot_derivative, normal)
        inputs.extend((scalar_gradient, divergence[..., None] * normal, curl[..., None] * normal))
    fields = [prepare_les_fields(lat, lon, vector, weights) for vector in inputs]
    filtered = np.empty((len(fields), nlat, nlon, 3))
    for row in range(nlat):
        target_rows, kernels = build_kernels(lat, nlon, row, scale, filter_kind=kind)
        for index, field in enumerate(fields):
            filtered[index, row] = evaluate_les_row(field, row, target_rows, kernels)[0]
    scalar_filtered = np.sum(filtered[0] * normal, axis=-1)
    errors = {}
    for index, derivative_kind in enumerate(("spectral", "finite_difference")):
        if derivative_kind == "spectral":
            scalar_gradient = spectral_scalar_gradient(lat, lon, scalar_filtered, lmax=lmax)
            derivative, options = spectral_shell_fields, {"lmax": lmax}
        else:
            scalar_gradient = latlon_shell_fields(lat, lon, zero, zero, scalar_filtered, radius=1.)[3]
            derivative, options = latlon_shell_fields, {}
        _, _, grad_derivative, _ = derivative(
            lat, lon, *components(filtered[1], east, north), zero, radius=1., **options)
        _, _, rot_derivative, _ = derivative(
            lat, lon, *components(filtered[2], east, north), zero, radius=1., **options)
        divergence, _ = div_curl(grad_derivative, normal)
        _, curl = div_curl(rot_derivative, normal)
        start = 3 + 3 * index
        filtered_gradient = filtered[start]
        filtered_divergence = np.sum(filtered[start + 1] * normal, axis=-1)
        filtered_curl = np.sum(filtered[start + 2] * normal, axis=-1)
        errors[derivative_kind] = np.array([
            np.max(np.linalg.norm(filtered_gradient - scalar_gradient, axis=-1)),
            np.max(np.abs(divergence - filtered_divergence)),
            np.max(np.abs(curl - filtered_curl)),
        ])
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--kind", choices=("les", "increment"), required=True)
    parser.add_argument("--g-support-km", type=float, default=1000.)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.n < 8 or args.n % 2:
        raise ValueError("n must be an even integer of at least 8")
    if not np.isfinite(args.g_support_km) or args.g_support_km <= 0:
        raise ValueError("G support must be positive and finite")
    if args.output.exists():
        raise FileExistsError(args.output)
    start = time.perf_counter()
    scale = args.g_support_km * 1000 / (4 * 6371000.)
    results = {}
    for quadrature in ("cell", "clenshaw_curtis"):
        result = fft_commutator_errors(3 * args.n // 2 + 1, 2 * args.n, args.kind, quadrature, scale=scale)
        results[quadrature] = {key: value.tolist() for key, value in result.items()}
    metrics = {"n": args.n, "kind": args.kind, "g_support_km": args.g_support_km,
               "grid_shape": [3 * args.n // 2 + 1, 2 * args.n], "spectral_lmax": 16,
               "error_order": ["gradient", "divergence", "curl"], "results": results,
               "description": "maximum absolute full-grid commutators for a degree-two field on a unit sphere; "
                              "spectral derivatives project filtered outputs to degree 16",
               "elapsed_seconds": time.perf_counter() - start, "host": socket.gethostname(),
               "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    with args.output.open("x") as stream:
        json.dump(metrics, stream, indent=2)
        stream.write("\n")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()

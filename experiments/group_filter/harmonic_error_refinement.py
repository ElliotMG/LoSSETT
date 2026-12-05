"""Isolate quadrature, derivative and truncation errors for smooth spherical fields."""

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
from experiments.group_filter.harmonic_derivatives import spectral_shell_fields
from experiments.group_filter.harmonic_vector_filter import _basis, filter_velocity, filter_velocity_product
from lossett.calc.compute_group_increments import _solid_angles
from lossett.calc.group_increments import full_velocity_gradient, latlon_shell_fields


def study(n, scale, kind):
    if isinstance(n, bool) or not isinstance(n, int) or n < 8 or n % 2:
        raise ValueError("n must be an even integer of at least 8")
    latitude = np.linspace(-np.pi / 2, np.pi / 2, 3 * n // 2 + 1)
    longitude = 0.37 + np.arange(2 * n) * np.pi / n
    theta, east, normal = _basis(latitude, longitude)
    north = -theta
    potential = normal[..., 0] * normal[..., 2]
    gradient = np.stack((normal[..., 2], np.zeros_like(potential), normal[..., 0]), axis=-1)
    gradient -= 2 * potential[..., None] * normal
    velocity = (np.array([0.3, -0.5, 0.4]) + np.cross(np.array([0.2, 0.1, -0.3]), normal)
                + (1.2 + 0.25 * potential)[..., None] * normal + 0.2 * gradient)
    u = np.sum(velocity * east, axis=-1)
    v = np.sum(velocity * north, axis=-1)
    w = np.sum(velocity * normal, axis=-1)
    lmax = 8
    filtered = filter_velocity(latitude, longitude, u, v, w, scale, lmax=lmax, kind=kind)
    reference_vector = (filtered[0][..., None] * east + filtered[1][..., None] * north
                        + filtered[2][..., None] * normal)
    reference_tensor = filter_velocity_product(latitude, longitude, u, v, w, scale, lmax=lmax, kind=kind)
    weights = {
        "cell": _solid_angles(latitude, longitude),
        "clenshaw_curtis": np.broadcast_to(
            ducc0.sht.get_gridweights("CC", len(latitude))[::-1, None] / len(longitude),
            (len(latitude), len(longitude))),
    }
    fields = {name: prepare_les_fields(latitude, longitude, velocity, weight)
              for name, weight in weights.items()}
    target_degrees = (-90., -87., -45., 0., 45., 87., 90.)
    rows = sorted({int(np.argmin(np.abs(latitude - np.deg2rad(value)))) for value in target_degrees})
    quadrature = {name: [] for name in weights}
    for row in rows:
        targets, kernels = build_kernels(latitude, len(longitude), row, scale, filter_kind=kind)
        for name, field in fields.items():
            vector, tensor, mass = evaluate_les_row(field, row, targets, kernels)
            quadrature[name].append({
                "latitude_degrees": float(np.rad2deg(latitude[row])),
                "vector_max_abs": float(np.max(np.abs(vector - reference_vector[row]))),
                "tensor_max_abs": float(np.max(np.abs(tensor - reference_tensor[row]))),
                "mass_max_abs_deviation": float(np.max(np.abs(mass - 1))),
            })
    n1, v1, h1, w1 = spectral_shell_fields(latitude, longitude, *filtered, radius=1., lmax=lmax)
    n2, v2, h2, w2 = latlon_shell_fields(latitude, longitude, *filtered, radius=1.)
    spectral_gradient = full_velocity_gradient(n1, v1, h1, w1, np.zeros_like(v1), 1.)
    finite_gradient = full_velocity_gradient(n2, v2, h2, w2, np.zeros_like(v2), 1.)
    gradient_difference = finite_gradient - spectral_gradient
    truncation = {}
    for degree in (2, 4):
        tensor = filter_velocity_product(latitude, longitude, u, v, w, scale, lmax=degree, kind=kind)
        truncation[str(degree)] = float(np.max(np.abs(tensor - reference_tensor)))
    return {
        "n": n, "grid_shape": [len(latitude), len(longitude)], "kind": kind, "angular_scale": scale,
        "target_latitudes": [float(np.rad2deg(latitude[row])) for row in rows],
        "quadrature_vs_harmonic": quadrature,
        "horizontal_gradient_fd_minus_spectral": {
            "sampled_rows_max_abs": float(np.max(np.abs(gradient_difference[rows]))),
            "global_max_abs": float(np.max(np.abs(gradient_difference))),
            "global_rms": float(np.sqrt(np.mean(gradient_difference**2))),
        },
        "tensor_max_abs_difference_vs_lmax_8": truncation,
        "description": "degree-at-most-two vector; degree-at-most-four velocity product; "
                       "unit sphere; sampled latitude rings and all their longitudes",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--kind", choices=("les", "increment"), required=True)
    parser.add_argument("--g-support-km", type=float, default=1000.)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not np.isfinite(args.g_support_km) or args.g_support_km <= 0:
        raise ValueError("G support must be positive and finite")
    start = time.perf_counter()
    result = study(args.n, args.g_support_km * 1000 / (4 * 6371000.), args.kind)
    result.update({"g_support_km": args.g_support_km, "elapsed_seconds": time.perf_counter() - start,
                   "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID")})
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()

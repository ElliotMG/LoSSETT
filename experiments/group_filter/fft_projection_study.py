"""Compare matched and unmatched spectral projections in FFT commutators."""

import argparse
import json
import os
from pathlib import Path
import socket
import time

import ducc0
import numpy as np

from experiments.group_filter.disk_group_fft import build_kernels
from experiments.group_filter.fft_commutator_refinement import components, div_curl, grid
from experiments.group_filter.fft_les_filter import evaluate_les_row, prepare_les_fields
from experiments.group_filter.harmonic_derivatives import spectral_scalar_gradient, spectral_shell_fields
from experiments.group_filter.harmonic_vector_filter import _filter_spin
from lossett.calc.compute_group_increments import _solid_angles


def study(n, kind, scale, degrees):
    lat, lon, normal, east, north = grid(3 * n // 2 + 1, 2 * n)
    if not degrees or min(degrees) < 2 or max(degrees) > min(len(lat) - 2, (len(lon) - 1) // 2):
        raise ValueError("degrees must be within the grid's safe bandlimit and at least two")
    scalar = normal[..., 0] * normal[..., 2]
    gradient = np.stack((normal[..., 2], np.zeros_like(scalar), normal[..., 0]), axis=-1)
    gradient -= 2 * scalar[..., None] * normal
    rotation = np.cross(normal, gradient)
    inputs = (scalar[..., None] * normal, gradient, rotation, -6 * scalar[..., None] * normal)
    weights = {"cell": _solid_angles(lat, lon),
               "clenshaw_curtis": np.broadcast_to(
                   ducc0.sht.get_gridweights("CC", len(lat))[::-1, None] / len(lon), scalar.shape)}
    fields = {name: [prepare_les_fields(lat, lon, value, weight) for value in inputs]
              for name, weight in weights.items()}
    filtered = {name: np.empty((len(inputs), *scalar.shape, 3)) for name in weights}
    for row in range(len(lat)):
        targets, kernels = build_kernels(lat, len(lon), row, scale, filter_kind=kind)
        for name in weights:
            for index, field in enumerate(fields[name]):
                filtered[name][index, row] = evaluate_les_row(field, row, targets, kernels)[0]
    zero = np.zeros_like(scalar)
    results = {}
    for name, values in filtered.items():
        filtered_scalar = np.sum(values[0] * normal, axis=-1)
        filtered_derivative = np.sum(values[3] * normal, axis=-1)
        results[name] = {}
        for degree in degrees:
            unity = np.ones(degree + 1)

            def project_scalar(value):
                return _filter_spin(value[None], 0, unity, lat, lon, degree, 1)[0]

            def project_tangent(value):
                u, v = components(value, east, north)
                projected = _filter_spin(np.stack((-v, u)), 1, unity, lat, lon, degree, 1)
                return projected[1][..., None] * east - projected[0][..., None] * north

            gradient_after = spectral_scalar_gradient(lat, lon, filtered_scalar, lmax=degree)
            grad_field = values[1]
            grad_derivative = spectral_shell_fields(
                lat, lon, *components(grad_field, east, north), zero, radius=1., lmax=degree)[2]
            rot_derivative = spectral_shell_fields(
                lat, lon, *components(values[2], east, north), zero, radius=1., lmax=degree)[2]
            divergence, _ = div_curl(grad_derivative, normal)
            _, curl = div_curl(rot_derivative, normal)
            matched_scalar = project_scalar(filtered_derivative)
            matched_gradient = project_tangent(values[1])
            unmatched = [np.max(np.linalg.norm(values[1] - gradient_after, axis=-1)),
                         np.max(np.abs(divergence - filtered_derivative)),
                         np.max(np.abs(curl - filtered_derivative))]
            matched_fields = (np.linalg.norm(matched_gradient - gradient_after, axis=-1),
                              np.abs(divergence - matched_scalar), np.abs(curl - matched_scalar))
            matched = [np.max(value) for value in matched_fields]
            worst_rows = [np.unravel_index(np.argmax(value), value.shape)[0] for value in matched_fields]
            results[name][str(degree)] = {
                "unmatched_max_abs": [float(x) for x in unmatched],
                "matched_max_abs": [float(x) for x in matched],
                "matched_worst_latitude_degrees": [float(np.rad2deg(lat[row])) for row in worst_rows],
                "matched_max_abs_within_85_degrees": [
                    float(np.max(value[np.abs(lat) <= np.deg2rad(85)])) for value in matched_fields],
                "filtered_derivative_projection_max_abs": float(np.max(np.abs(filtered_derivative - matched_scalar))),
                "filtered_gradient_projection_max_abs": float(
                    np.max(np.linalg.norm(values[1] - matched_gradient, axis=-1))),
            }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--kind", choices=("les", "increment"), required=True)
    parser.add_argument("--g-support-km", type=float, default=1000.)
    parser.add_argument("--degrees", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.n < 8 or args.n % 2 or not np.isfinite(args.g_support_km) or args.g_support_km <= 0:
        raise ValueError("expected an even n of at least eight and positive finite support")
    if args.output.exists():
        raise FileExistsError(args.output)
    start = time.perf_counter()
    results = study(args.n, args.kind, args.g_support_km * 1000 / (4 * 6371000.), args.degrees)
    output = {"n": args.n, "kind": args.kind, "g_support_km": args.g_support_km,
              "degrees": args.degrees, "error_order": ["gradient", "divergence", "curl"],
              "results": results, "elapsed_seconds": time.perf_counter() - start,
              "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "note": "absolute unit-sphere maxima on a degree-two field; matched projections "
                      "are applied on both sides, unmatched only before differentiation"}
    with args.output.open("x") as stream:
        json.dump(output, stream, indent=2)
        stream.write("\n")
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()

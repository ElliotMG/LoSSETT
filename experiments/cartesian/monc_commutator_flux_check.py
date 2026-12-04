"""Sample the explicit matched-filter commutator flux and its divergence."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter

from experiments.cartesian.monc_compatible_reconstruction import reconstruct_center
from experiments.cartesian.monc_discretization_checks import (
    collocate, load_monc_staggered, remove_nyquist, resize_horizontal,
)
from lossett.calc.cartesian_filter import filter_horizontal, matched_kernel, mollifier_kernel


def commutator_flux_divergence(velocity, nonlinear, H, spacing, origin, *,
                               quadrature_order, interpolation_factor, step):
    r"""Differentiate an explicit matched commutator flux at one origin.

    The flux is ``(C_H[u, H*n] - C_H[H*u, n])/2``, where

    \[
    C_j^H[a,b]=\sum_r H(r)r_j\int_0^1 a(x-sr)\cdot b(x+(1-s)r)\,ds.
    \]

    Displaced fields use periodic cubic splines of Fourier-upsampled data;
    Gauss quadrature and a centered horizontal difference are independent
    approximations whose convergence must be checked.
    """
    velocity = np.asarray(velocity, dtype=float)
    nonlinear = np.asarray(nonlinear, dtype=float)
    H = np.asarray(H, dtype=float)
    spacing = np.asarray(spacing, dtype=float)
    origin = np.asarray(origin, dtype=float)
    if (velocity.ndim != 3 or velocity.shape[-1] != 3 or nonlinear.shape != velocity.shape
            or H.shape != velocity.shape[:2] or not np.all(np.isfinite(velocity))
            or not np.all(np.isfinite(nonlinear)) or not np.all(np.isfinite(H))):
        raise ValueError("finite velocity, nonlinear field and matching kernel are required")
    if (spacing.shape != (2,) or np.any(spacing <= 0) or not np.all(np.isfinite(spacing))
            or origin.shape != (2,) or not np.all(np.isfinite(origin))
            or not np.isfinite(step) or step <= 0):
        raise ValueError("finite origin, positive spacings and positive step are required")
    if (not isinstance(quadrature_order, int) or quadrature_order < 1
            or not isinstance(interpolation_factor, int) or interpolation_factor < 1):
        raise ValueError("quadrature order and interpolation factor must be positive integers")
    reflected = np.roll(np.flip(H, axis=(0, 1)), (1, 1), axis=(0, 1))
    if not np.allclose(H, reflected, rtol=0, atol=1e-12):
        raise ValueError("the matched commutator requires an even kernel")
    U, N = filter_horizontal(velocity, H), filter_horizontal(nonlinear, H)
    up_shape = tuple(n * interpolation_factor for n in H.shape)
    coeffs = []
    for field in (velocity, N, U, nonlinear):
        upsampled = resize_horizontal(field, up_shape)
        coeffs.append([
            spline_filter(upsampled[..., i], order=3, mode="grid-wrap") for i in range(3)
        ])
    dx = np.fft.fftfreq(H.shape[0]) * H.shape[0]
    dy = np.fft.fftfreq(H.shape[1]) * H.shape[1]
    rx, ry = np.meshgrid(dx, dy, indexing="ij")
    nonzero = H != 0
    rx, ry, weights = rx[nonzero], ry[nonzero], H[nonzero]
    nodes, gauss_weights = np.polynomial.legendre.leggauss(quadrature_order)
    nodes = (nodes + 1) / 2
    gauss_weights = gauss_weights / 2

    def sample(field, x, y):
        coords = np.array((x * interpolation_factor, y * interpolation_factor))
        return np.stack([
            map_coordinates(component, coords, order=3, mode="grid-wrap", prefilter=False)
            for component in coeffs[field]
        ], axis=-1)

    def flux_component(axis, direction):
        x = origin[0] + (direction * step / spacing[0] if axis == 0 else 0)
        y = origin[1] + (direction * step / spacing[1] if axis == 1 else 0)
        total = 0.
        displacement = (rx * spacing[0], ry * spacing[1])[axis]
        for s, weight in zip(nodes, gauss_weights):
            ax, ay = x - s * rx, y - s * ry
            bx, by = x + (1 - s) * rx, y + (1 - s) * ry
            first = np.einsum("...i,...i->...", sample(0, ax, ay), sample(1, bx, by))
            second = np.einsum("...i,...i->...", sample(2, ax, ay), sample(3, bx, by))
            total += weight * np.sum(weights * displacement * (first - second)) / 2
        return total

    return sum((flux_component(axis, 1) - flux_component(axis, -1)) / (2 * step)
               for axis in (0, 1))


def run(velocity_file, reference_file, time, height, support_radius):
    u, v, w_faces, rho, rho_faces, heights, spacing, native = load_monc_staggered(
        velocity_file, reference_file, time, height
    )
    shape = u.shape[1:]
    dz = float(heights[1] - heights[0])
    H = remove_nyquist(mollifier_kernel(shape, spacing, support_radius))
    pad_shape = tuple(3 * n for n in shape)
    H = resize_horizontal(H, pad_shape) / 9
    pad_spacing = tuple(d / 3 for d in spacing)
    baseline = collocate(u[3], v[3], (w_faces[3] + w_faces[4]) / 2, "average")
    frame = np.mean(baseline, axis=(0, 1))
    frame[2] = 0.
    velocity, grad, _, _ = reconstruct_center(u, v, w_faces, rho, rho_faces, spacing, dz)
    velocity = resize_horizontal(velocity - frame, pad_shape)
    grad = resize_horizontal(grad, pad_shape)
    nonlinear = np.einsum("...ij,...j->...i", grad, velocity)
    U, N, G = filter_horizontal(velocity, H), filter_horizontal(nonlinear, H), matched_kernel(H)
    endpoint = (np.sum(velocity * filter_horizontal(nonlinear, G), axis=-1)
                + np.sum(filter_horizontal(velocity, G) * nonlinear, axis=-1)
                - 2 * np.sum(U * N, axis=-1)) / 2
    origin = np.unravel_index(np.argmax(np.abs(endpoint)), endpoint.shape)
    results = []
    for order, factor, fraction in ((8, 2, 0.125), (16, 2, 0.125), (32, 2, 0.125),
                                    (32, 4, 0.125), (32, 4, 0.0625)):
        step = min(pad_spacing) * fraction
        print(f"Direct flux: quadrature={order}, interpolation={factor}, step={step:g} m", flush=True)
        value = commutator_flux_divergence(
            velocity, nonlinear, H, pad_spacing, origin, quadrature_order=order,
            interpolation_factor=factor, step=step,
        )
        results.append({
            "quadrature_order": order, "interpolation_factor": factor, "step_m": step,
            "direct_divergence": float(value), "difference_from_endpoint": float(value - endpoint[origin]),
        })
    return {
        "velocity_file": str(velocity_file), "reference_file": str(reference_file),
        "time_s": float(time), "height_m": float(heights[3]),
        "native_shape": list(shape), "padded_shape": list(pad_shape),
        "padded_origin_index": [int(index) for index in origin],
        "origin_selection": "maximum absolute endpoint divergence on the padded grid",
        "H_support_radius_m": float(support_radius),
        "native_continuity_rms_per_s": float(np.sqrt(np.mean(native[3]**2))),
        "endpoint_divergence": float(endpoint[origin]), "results": results,
        "method": "Explicit matched commutator flux, integrated over the complete discrete "
                  "padded H kernel and the connecting segment, then independently "
                  "finite-differenced in both horizontal directions at one grid point. "
                  "Cubic interpolation uses Fourier-upsampled fields. Quadrature order, "
                  "interpolation resolution and difference step are varied separately. "
                  "The endpoint value is the exact matched-filter commutator divergence "
                  "for the continuous periodic interpolant, up to numerical discretization.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--velocity-file", required=True, type=Path)
    parser.add_argument("--reference-file", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--time", type=float, default=21600.)
    parser.add_argument("--height", type=float, default=980.)
    parser.add_argument("--support-radius", type=float, default=800.)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    summary = run(args.velocity_file, args.reference_file, args.time, args.height, args.support_radius)
    with args.output.open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()

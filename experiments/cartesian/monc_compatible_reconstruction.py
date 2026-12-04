"""Experimental center-level reconstruction respecting MONC C-grid mass fluxes."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.cartesian.monc_discretization_checks import (
    _project_result, _rms, collocate, evaluate, horizontal_derivative, load_monc_staggered,
    remove_nyquist, resize_horizontal, shift_face_to_center, vertical_derivative,
)
from experiments.cartesian.monc_identity_pilot import _native_continuity
from experiments.cartesian.monc_transport_decomposition import decompose, summarize
from lossett.calc.cartesian_filter import mollifier_kernel


def _face_average_to_center(values, axis):
    """Apply the periodic face-to-center sinc multiplier, excluding Nyquist modes."""
    centered = shift_face_to_center(values, axis)
    shape = [1] * centered.ndim
    shape[axis] = centered.shape[axis]
    multiplier = np.sinc(np.fft.fftfreq(centered.shape[axis])).reshape(shape)
    return np.fft.ifft(np.fft.fft(centered, axis=axis) * multiplier, axis=axis).real


def compatible_levels(u, v, w_faces, rho, rho_faces):
    """Reconstruct scalar-level horizontal velocities and vertical mass fluxes."""
    u, v, w_faces, rho, rho_faces = (
        np.asarray(a, dtype=float) for a in (u, v, w_faces, rho, rho_faces)
    )
    if (u.ndim != 3 or u.shape[0] != 7 or v.shape != u.shape
            or w_faces.shape != (8,) + u.shape[1:]
            or rho.shape != (7,) or rho_faces.shape != (8,)):
        raise ValueError("seven horizontal levels, eight vertical faces and matching densities are required")
    if (not all(np.all(np.isfinite(a)) for a in (u, v, w_faces, rho, rho_faces))
            or np.any(rho <= 0) or np.any(rho_faces <= 0)):
        raise ValueError("velocity and positive reference densities must be finite")
    levels = []
    for i in range(7):
        w = (rho_faces[i] * w_faces[i] + rho_faces[i + 1] * w_faces[i + 1]) / (2 * rho[i])
        levels.append(np.stack((
            _face_average_to_center(u[i], 0),
            _face_average_to_center(v[i], 1),
            remove_nyquist(w),
        ), axis=-1))
    return np.stack(levels)


def reconstruct_center(u, v, w_faces, rho, rho_faces, spacing, dz, width=3):
    r"""Reconstruct velocity and gradients at a scalar level.

    The horizontal divergence is the native face difference represented
    spectrally at cell centers. The vertical derivative comes from the
    two bounding mass fluxes, so the resulting reference-mass divergence
    equals the native C-grid divergence after removing Nyquist modes.
    This is a center-level statement, not an everywhere-solenoidal
    interpolation between levels or an assertion of derivative accuracy.
    """
    spacing = np.asarray(spacing, dtype=float)
    if (spacing.shape != (2,) or not np.all(np.isfinite(spacing)) or np.any(spacing <= 0)
            or not np.isfinite(dz) or dz <= 0):
        raise ValueError("horizontal and vertical spacings must be positive and finite")
    levels = compatible_levels(u, v, w_faces, rho, rho_faces)
    rho = np.asarray(rho, dtype=float)
    rho_faces = np.asarray(rho_faces, dtype=float)
    w_faces = np.asarray(w_faces, dtype=float)
    h = float(vertical_derivative(np.log(rho), dz, width))
    velocity = levels[3]
    grad = np.empty(velocity.shape + (3,))
    for axis in (0, 1):
        grad[..., axis] = horizontal_derivative(velocity, axis, spacing[axis], "spectral")
    grad[..., 2] = vertical_derivative(levels, dz, width)
    mass_derivative = (rho_faces[4] * w_faces[4] - rho_faces[3] * w_faces[3]) / dz
    grad[..., 2, 2] = remove_nyquist(mass_derivative / rho[3]) - h * velocity[..., 2]
    native_chi = _native_continuity(
        np.asarray(u)[3:4], np.asarray(v)[3:4], w_faces[3:5], rho_faces[3:5],
        rho[3:4], spacing, np.array([dz]),
    )[0]
    return velocity, grad, h, native_chi


def run(velocity_file, reference_file, time, height, support_radius, horizontal_size=None):
    u, v, w_faces, rho, rho_faces, heights, spacing, native = load_monc_staggered(
        velocity_file, reference_file, time, height
    )
    native_shape = u.shape[1:]
    if horizontal_size is None:
        shape = native_shape
    elif (horizontal_size < 3 or any(n % horizontal_size for n in native_shape)
          or any(horizontal_size > n for n in native_shape)):
        raise ValueError("horizontal size must be at least three and divide both native dimensions")
    else:
        shape = (horizontal_size, horizontal_size)
    analysis_spacing = tuple(d * n / m for d, n, m in zip(spacing, native_shape, shape))
    dz = float(heights[1] - heights[0])
    H = remove_nyquist(mollifier_kernel(shape, analysis_spacing, support_radius))
    pad_shape = tuple(3 * n for n in shape)
    H_pad = resize_horizontal(H, pad_shape) / 9
    pad_spacing = tuple(d / 3 for d in analysis_spacing)
    w_average = (w_faces[:-1] + w_faces[1:]) / 2
    baseline = np.stack([collocate(u[i], v[i], w_average[i], "average") for i in range(7)])
    if shape != native_shape:
        baseline = np.stack([resize_horizontal(level, shape) for level in baseline])
    frame = np.mean(baseline[3], axis=(0, 1))
    frame[2] = 0.
    baseline_padded = np.stack([resize_horizontal(level - frame, pad_shape) for level in baseline])
    print("Evaluating face-average baseline", flush=True)
    baseline_result = evaluate(baseline_padded, rho, dz, pad_spacing, H_pad)
    fields = {"baseline": decompose(_project_result(baseline_result, shape))}
    compatible = compatible_levels(u, v, w_faces, rho, rho_faces)
    if shape != native_shape:
        compatible = np.stack([resize_horizontal(level, shape) for level in compatible])
    compatible_padded = np.stack([resize_horizontal(level - frame, pad_shape) for level in compatible])
    for width in (3, 5, 7):
        print(f"Evaluating compatible reconstruction, width {width}", flush=True)
        velocity, gradient, _, native_check = reconstruct_center(
            u, v, w_faces, rho, rho_faces, spacing, dz, width
        )
        if shape != native_shape:
            velocity = resize_horizontal(velocity, shape)
            gradient = resize_horizontal(gradient, shape)
        np.testing.assert_allclose(velocity, compatible[3], rtol=0, atol=1e-12)
        np.testing.assert_allclose(native_check, native[3], rtol=0, atol=1e-12)
        result = evaluate(
            compatible_padded, rho, dz, pad_spacing, H_pad, vertical=width,
            center_gradient=resize_horizontal(gradient, pad_shape),
        )
        projected = _project_result(result, shape)
        expected_chi = resize_horizontal(native[3], shape)
        error = _rms(projected["chi"] - expected_chi)
        if error > 1e-10:
            raise ArithmeticError(f"reconstructed and native continuity differ by RMS {error:g}")
        fields[f"compatible_{width}"] = decompose(projected)
        del fields[f"compatible_{width}"]["finite_difference_residual"]
    reference = fields["baseline"]
    summary = {
        "velocity_file": str(velocity_file),
        "reference_file": str(reference_file),
        "time_s": float(time),
        "height_m": float(heights[3]),
        "shape": list(shape),
        "native_shape": list(native_shape),
        "spacing_m": list(analysis_spacing),
        "vertical_spacing_m": dz,
        "H_support_radius_m": float(support_radius),
        "comoving_frame_velocity_m_per_s": frame.tolist(),
        "native_continuity_rms_per_s": _rms(native[3]),
        "native_continuity_retained_modes_rms_per_s": _rms(resize_horizontal(native[3], shape)),
        "center_velocity_change_rms_m_per_s": [
            _rms(compatible[3, ..., i] - baseline[3, ..., i]) for i in range(3)
        ],
        "method": "The compatible center reconstruction uses face-average Fourier "
                  "multipliers for horizontal velocity and linearly reconstructed "
                  "vertical mass flux from the two native faces. Its center-level "
                  "reference-mass divergence equals the native finite-volume divergence "
                  "on retained Fourier modes; native defects on those modes are not projected away. "
                  "Optional horizontal projection is applied after native-grid collocation. "
                  "Horizontal-velocity vertical derivatives use 3-, 5-, or 7-point "
                  "stencils. Baseline uses face averages and three-point derivatives. "
                  "All use the same constant mean-wind frame, threefold horizontal "
                  "padding, and matched G=H*H. Analytic transport closure is an "
                  "algebraic check, not an error estimate. Flux differences between "
                  "neighboring levels do not differentiate the same local compatible "
                  "reconstruction and are not an independent closure test.",
        "variants": {name: summarize(value, reference) for name, value in fields.items()},
    }
    return summary, fields


def save_plots(summary, fields, output):
    baseline = fields["baseline"]
    compatible = fields["compatible_3"]
    quantities = (
        (baseline["chi"], "Baseline continuity", r"s$^{-1}$"),
        (compatible["chi"], "Compatible continuity", r"s$^{-1}$"),
        (compatible["chi"] - baseline["chi"], "Continuity change", r"s$^{-1}$"),
        (baseline["difference"], r"Baseline $D_G^\rho-\Pi_H$", r"m$^2$ s$^{-3}$"),
        (compatible["difference"], r"Compatible $D_G^\rho-\Pi_H$", r"m$^2$ s$^{-3}$"),
        (compatible["difference"] - baseline["difference"], "Difference change", r"m$^2$ s$^{-3}$"),
    )
    extent = (0, summary["shape"][1] * summary["spacing_m"][1] / 1000,
              0, summary["shape"][0] * summary["spacing_m"][0] / 1000)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True, sharey=True, layout="constrained")
    for ax, (values, title, unit) in zip(axes.flat, quantities):
        limit = float(np.max(np.abs(values)))
        if limit == 0:
            limit = 1.
        image = ax.imshow(values, origin="lower", extent=extent, cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set_title(f"{title}\nRMS {_rms(values):.2e}")
        fig.colorbar(image, ax=ax, label=unit, shrink=0.85)
    for ax in axes[-1, :]:
        ax.set_xlabel("y (km)")
    for ax in axes[:, 0]:
        ax.set_ylabel("x (km)")
    fig.suptitle("C-grid-compatible center reconstruction; individual colour scales")
    fig.savefig(output / "compatible_reconstruction.png", dpi=180)
    fig.savefig(output / "compatible_reconstruction.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--velocity-file", required=True, type=Path)
    parser.add_argument("--reference-file", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--time", type=float, default=21600.)
    parser.add_argument("--height", type=float, default=980.)
    parser.add_argument("--support-radius", type=float, default=800.)
    parser.add_argument("--horizontal-size", type=int)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    summary, fields = run(args.velocity_file, args.reference_file, args.time, args.height,
                          args.support_radius, args.horizontal_size)
    args.output_dir.mkdir(parents=True)
    with (args.output_dir / "results.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    np.savez_compressed(args.output_dir / "fields.npz", **{
        f"{name}_{key}": value for name, variant in fields.items() for key, value in variant.items()
    })
    save_plots(summary, fields, args.output_dir)
    print(f"Wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()

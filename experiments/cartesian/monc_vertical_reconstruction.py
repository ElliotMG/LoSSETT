"""Check vertical flux derivatives on a reconstructed MONC velocity field."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.cartesian.monc_discretization_checks import (
    _analytic_flux_divergence, _filtered_state, _project_result, _rms, collocate,
    evaluate, horizontal_derivative, load_monc, remove_nyquist, resize_horizontal,
    vertical_derivative,
)
from lossett.calc.cartesian_filter import filter_horizontal, matched_kernel, mollifier_kernel


def reconstruct_quadratic(levels, dz, offset):
    """Interpolate the central three equally spaced levels, without extrapolation."""
    levels = np.asarray(levels)
    if levels.shape[0] != 3 or not np.isfinite(dz) or dz <= 0:
        raise ValueError("three levels and a positive finite spacing are required")
    if not np.isfinite(offset) or abs(offset) > dz:
        raise ValueError("offset must be finite and within the central three levels")
    s = offset / dz
    return levels[1] + s * (levels[2] - levels[0]) / 2 + s**2 * (
        levels[2] - 2 * levels[1] + levels[0]
    ) / 2


def reconstructed_flux_checks(levels, rho, dz, spacing, H, output_shape, steps):
    """Compare flux finite differences with the product rule and both identities.

    The centered finite difference is applied to the flux evaluated at two
    independently reconstructed velocity fields, not to the product-rule result.
    """
    steps = np.asarray(steps, dtype=float)
    if steps.ndim != 1 or not steps.size or not np.all(np.isfinite(steps)):
        raise ValueError("steps must be a nonempty finite sequence")
    if np.any(steps <= 0) or np.any(steps > dz):
        raise ValueError("steps must be positive and no larger than dz")
    result = evaluate(levels, rho, dz, spacing, H)
    velocity = levels[3]
    h = float(vertical_derivative(np.log(rho), dz, 3))
    grad = np.empty(velocity.shape + (3,))
    for axis in (0, 1):
        grad[..., axis] = horizontal_derivative(velocity, axis, spacing[axis], "spectral")
    grad[..., 2] = vertical_derivative(levels, dz, 3)
    kernels = {"same": H, "matched": matched_kernel(H)}
    states = {name: _filtered_state(velocity, H, K) for name, K in kernels.items()}
    horizontal_div = {}
    analytic_vertical = {}
    for name, state in states.items():
        B = state[-1]
        horizontal_div[name] = (
            horizontal_derivative(B[..., 0], 0, spacing[0], "spectral")
            + horizontal_derivative(B[..., 1], 1, spacing[1], "spectral")
        )
        analytic_vertical[name] = _analytic_flux_divergence(
            velocity, grad, h, H, kernels[name], state,
        )[..., 2]

    records = []
    for step in steps:
        plus = reconstruct_quadratic(levels[2:5], dz, step)
        minus = reconstruct_quadratic(levels[2:5], dz, -step)
        record = {"step_m": float(step)}
        for name, K in kernels.items():
            B_plus = _filtered_state(plus, H, K)[-1][..., 2]
            B_minus = _filtered_state(minus, H, K)[-1][..., 2]
            div_z = (B_plus - B_minus) / (2 * step) + h * states[name][-1][..., 2]
            field = result[name]
            residual = (field["transfer"] - field["les"] - horizontal_div[name] - div_z
                        - field["endpoint"] - field["continuity_correction"])
            error = resize_horizontal(div_z - analytic_vertical[name], output_shape)
            residual = resize_horizontal(residual, output_shape)
            record[name] = {
                "vertical_flux_derivative_difference_rms": _rms(error),
                "vertical_flux_derivative_difference_max_abs": float(np.max(np.abs(error))),
                "corrected_identity_residual_rms": _rms(residual),
                "corrected_identity_residual_max_abs": float(np.max(np.abs(residual))),
            }
        records.append(record)
    return result, records


def transfer_comparison(velocity, grad, H, transfer):
    """Compare D_G with LES transfers at H and the same matched kernel G."""
    fields = {}
    for name, kernel in (("pi_H", H), ("pi_G", matched_kernel(H))):
        U = filter_horizontal(velocity, kernel)
        tau = filter_horizontal(velocity[..., :, None] * velocity[..., None, :], kernel)
        tau -= U[..., :, None] * U[..., None, :]
        filtered_gradient = filter_horizontal(grad, kernel)
        fields[name] = -np.einsum("...ij,...ij->...", tau, filtered_gradient)
    return {"D_G_rho": transfer, **fields}


def summarize_comparison(fields):
    D = fields["D_G_rho"]
    stats = {"D_G_rho": {"rms": _rms(D), "mean": float(np.mean(D))}}
    for name in ("pi_H", "pi_G"):
        field = fields[name]
        centered_D = D - np.mean(D)
        centered_field = field - np.mean(field)
        denominator = _rms(centered_D) * _rms(centered_field)
        stats[name] = {
            "rms": _rms(field), "mean": float(np.mean(field)),
            "difference_from_D_rms": _rms(D - field),
            "pearson_correlation": (
                float(np.mean(centered_D * centered_field) / denominator) if denominator else None
            ),
        }
    return stats


def run(velocity_file, reference_file, time, height, support_radius):
    u, v, w, rho, heights, spacing, _ = load_monc(velocity_file, reference_file, time, height)
    shape = u.shape[1:]
    dz = float(heights[1] - heights[0])
    H = remove_nyquist(mollifier_kernel(shape, spacing, support_radius))
    levels = np.stack([collocate(u[i], v[i], w[i], "average") for i in range(7)])
    pad_shape = tuple(3 * n for n in shape)
    padded = np.stack([resize_horizontal(level, pad_shape) for level in levels])
    H_pad = resize_horizontal(H, pad_shape) * (np.prod(shape) / np.prod(pad_shape))
    pad_spacing = tuple(d / 3 for d in spacing)
    steps = dz * np.array([1., 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625])
    result, checks = reconstructed_flux_checks(padded, rho, dz, pad_spacing, H_pad, shape, steps)
    grad = np.empty(padded[3].shape + (3,))
    for axis in (0, 1):
        grad[..., axis] = horizontal_derivative(padded[3], axis, pad_spacing[axis], "spectral")
    grad[..., 2] = vertical_derivative(padded, dz, 3)
    transfers = transfer_comparison(padded[3], grad, H_pad, result["matched"]["transfer"])
    transfers = {key: resize_horizontal(value, shape) for key, value in transfers.items()}
    projected = _project_result(result, shape)
    np.testing.assert_allclose(transfers["pi_H"], projected["matched"]["les"], rtol=1e-8, atol=1e-12)
    summary = {
        "velocity_file": str(velocity_file), "reference_file": str(reference_file),
        "time_s": float(time), "height_m": float(heights[3]),
        "reconstruction_levels_m": heights[2:5].tolist(), "spacing_m": list(spacing),
        "shape": list(shape), "H_support_radius_m": float(support_radius),
        "rho_kg_m3": float(rho[3]),
        "method": "Quadratic interpolation of the three collocated velocity levels; "
                  "centered differences of independently evaluated flux at reconstructed heights. "
                  "Threefold horizontal padding and projection to original non-Nyquist modes. "
                  "G is the discrete convolution H*H. Log-density gradient is the three-point "
                  "derivative at the center. This tests the chosen reconstruction, not physical accuracy.",
        "flux_derivative_checks": checks,
        "product_rule_identity_residual_max_abs": {
            name: float(np.max(np.abs(projected[name]["analytic_residual"])))
            for name in ("same", "matched")
        },
        "transfer_comparison": summarize_comparison(transfers),
    }
    return summary, transfers


def save_plots(summary, transfers, output):
    checks = summary["flux_derivative_checks"]
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    for name in ("same", "matched"):
        ax.loglog([item["step_m"] for item in checks],
                  [item[name]["vertical_flux_derivative_difference_rms"] for item in checks],
                  "o-", label=f"{name}: flux derivative difference")
        ax.loglog([item["step_m"] for item in checks],
                  [item[name]["corrected_identity_residual_rms"] for item in checks],
                  "x--", label=f"{name}: corrected identity residual")
    ax.set_xlabel("Centered-difference half-step within reconstruction (m)")
    ax.set_ylabel(r"RMS (m$^2$ s$^{-3}$)")
    ax.grid(which="both", alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Vertical flux: reconstructed finite difference vs product rule")
    fig.savefig(output / "vertical_flux_convergence.png", dpi=180)
    fig.savefig(output / "vertical_flux_convergence.pdf")
    plt.close(fig)

    extent = (0, summary["shape"][1] * summary["spacing_m"][1] / 1000,
              0, summary["shape"][0] * summary["spacing_m"][0] / 1000)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True, sharey=True, layout="constrained")
    limit = max(float(np.max(np.abs(field))) for field in transfers.values())
    quantities = (("D_G_rho", r"$D_G^\rho$"), ("pi_H", r"$\Pi_H$"), ("pi_G", r"$\Pi_G$"))
    for column, (key, title) in enumerate(quantities):
        field = transfers[key]
        for row in (0, 1):
            ax = axes[row, column]
            scale = limit if row == 0 else float(np.max(np.abs(field)))
            image = ax.imshow(field, origin="lower", extent=extent, cmap="RdBu_r",
                              vmin=-scale, vmax=scale)
            fig.colorbar(image, ax=ax, label=r"m$^2$ s$^{-3}$", shrink=0.85)
            if row == 0:
                ax.set_title(f"{title}\nRMS {_rms(field):.2e}; common scale")
            else:
                ax.set_title(f"{title}: individual scale")
                ax.set_xlabel("y (km)")
    axes[0, 0].set_ylabel("x (km)")
    axes[1, 0].set_ylabel("x (km)")
    fig.suptitle(r"Matched $G=H*H$: common and individual colour scales, padded products")
    fig.savefig(output / "transfer_comparison.png", dpi=180)
    fig.savefig(output / "transfer_comparison.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--velocity-file", required=True, type=Path)
    parser.add_argument("--reference-file", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--time", type=float, default=21600.)
    parser.add_argument("--height", type=float, default=980.)
    parser.add_argument("--support-radius", type=float, default=800.)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    summary, transfers = run(args.velocity_file, args.reference_file, args.time,
                             args.height, args.support_radius)
    args.output_dir.mkdir(parents=True)
    with (args.output_dir / "results.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    save_plots(summary, transfers, args.output_dir)
    print(f"Wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()

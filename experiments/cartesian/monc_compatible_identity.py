"""Independently difference the full matched identity on a local MONC reconstruction."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.cartesian.monc_compatible_reconstruction import (
    compatible_levels, reconstruct_center,
)
from experiments.cartesian.monc_discretization_checks import (
    _filtered_state, _rms, collocate, evaluate, horizontal_derivative, load_monc_staggered, plot_context,
    remove_nyquist, resize_horizontal, vertical_derivative,
)
from lossett.calc.cartesian_filter import filter_horizontal, matched_kernel, mollifier_kernel


def centered_third_moment(velocity, kernel):
    r"""Return \(s_G(u_j,u_i,u_i)\) for every horizontal point."""
    mean = filter_horizontal(velocity, kernel)
    norm2 = np.sum(velocity**2, axis=-1)
    second = filter_horizontal(velocity[..., :, None] * velocity[..., None, :], kernel)
    return (filter_horizontal(velocity * norm2[..., None], kernel)
            - mean * filter_horizontal(norm2, kernel)[..., None]
            - 2 * np.einsum("...ij,...j->...i", second, mean)
            + 2 * mean * np.sum(mean**2, axis=-1)[..., None])


def local_velocity_at_offset(velocity, grad, h, dz, offset):
    """Evaluate one local reconstruction within the center's bounding faces."""
    velocity = np.asarray(velocity, dtype=float)
    grad = np.asarray(grad, dtype=float)
    if (velocity.ndim != 3 or velocity.shape[-1] != 3
            or grad.shape != velocity.shape + (3,)
            or not np.all(np.isfinite(velocity)) or not np.all(np.isfinite(grad))):
        raise ValueError("finite center velocity and matching gradient are required")
    if not np.isfinite(h) or not np.isfinite(dz) or dz <= 0:
        raise ValueError("density gradient and positive vertical spacing must be finite")
    if not np.isfinite(offset) or abs(offset) > dz / 2:
        raise ValueError("offset must be finite and within the two bounding faces")
    shifted = velocity + offset * grad[..., 2]
    mass_slope = grad[..., 2, 2] + h * velocity[..., 2]
    shifted[..., 2] = (velocity[..., 2] + offset * mass_slope) * np.exp(-h * offset)
    if not np.all(np.isfinite(shifted)):
        raise ValueError("local reconstruction produced non-finite velocity")
    return shifted


def independent_identity_checks(levels, rho, dz, spacing, H, grad, output_shape, steps, width=3):
    r"""Evaluate both full identities with independently differenced vertical flux.

    For the matched pair, the tested identity is

    \[
    D_G^\rho-\Pi_H=\nabla_\rho\cdot B+\nabla_h\cdot C+R_\chi.
    \]

    The nonlocal commutator divergence is evaluated through its exact endpoint
    formula, not by explicitly constructing the commutator flux vector.
    The vertical divergence of B is independently differenced using one local
    velocity and density reconstruction; horizontal products use padded grids.
    """
    steps = np.asarray(steps, dtype=float)
    if (steps.ndim != 1 or not steps.size or not np.all(np.isfinite(steps))
            or np.any(steps <= 0) or np.any(steps > dz / 2)):
        raise ValueError("steps must be positive and within the two bounding faces")
    velocity = levels[3]
    h = float(vertical_derivative(np.log(rho), dz, width))
    result = evaluate(levels, rho, dz, spacing, H, vertical=width, center_gradient=grad)
    kernels = {"same": H, "matched": matched_kernel(H)}
    states = {name: _filtered_state(velocity, H, kernel) for name, kernel in kernels.items()}
    horizontal = {}
    for name, state in states.items():
        B = state[-1]
        horizontal[name] = (
            horizontal_derivative(B[..., 0], 0, spacing[0], "spectral")
            + horizontal_derivative(B[..., 1], 1, spacing[1], "spectral")
        )
    moment = centered_third_moment(velocity, kernels["matched"])
    third_horizontal = -sum(
        horizontal_derivative(moment[..., j], j, spacing[j], "spectral") for j in range(2)
    ) / 4
    other_B = states["matched"][-1] + moment / 4
    other_horizontal = sum(
        horizontal_derivative(other_B[..., j], j, spacing[j], "spectral") for j in range(2)
    )

    records = []
    final_fields = {}
    for step in steps:
        plus = local_velocity_at_offset(velocity, grad, h, dz, step)
        minus = local_velocity_at_offset(velocity, grad, h, dz, -step)
        plus_moment = centered_third_moment(plus, kernels["matched"])
        minus_moment = centered_third_moment(minus, kernels["matched"])
        record = {"step_m": float(step)}
        for name, kernel in kernels.items():
            plus_Bz = _filtered_state(plus, H, kernel)[-1][..., 2]
            minus_Bz = _filtered_state(minus, H, kernel)[-1][..., 2]
            vertical = (np.exp(h * step) * plus_Bz - np.exp(-h * step) * minus_Bz) / (2 * step)
            center = result[name]
            divergence = horizontal[name] + vertical + center["endpoint"]
            uncorrected = center["transfer"] - center["les"] - divergence
            corrected = uncorrected - center["continuity_correction"]
            projected = {key: resize_horizontal(value, output_shape) for key, value in {
                "D_G": center["transfer"],
                "pi_H": center["les"],
                "difference": center["transfer"] - center["les"],
                "flux_divergence": divergence,
                "horizontal_B_divergence": horizontal[name],
                "vertical_B_divergence": vertical,
                "commutator_divergence": center["endpoint"],
                "continuity_correction": center["continuity_correction"],
                "uncorrected_residual": uncorrected,
                "corrected_residual": corrected,
                "chi": result["chi"],
            }.items()}
            if name == "matched":
                third_vertical = -(np.exp(h * step) * plus_moment[..., 2]
                                   - np.exp(-h * step) * minus_moment[..., 2]) / (8 * step)
                other_vertical = (
                    np.exp(h * step) * (plus_Bz + plus_moment[..., 2] / 4)
                    - np.exp(-h * step) * (minus_Bz + minus_moment[..., 2] / 4)
                ) / (2 * step)
                projected.update({
                    key: resize_horizontal(value, output_shape) for key, value in {
                        "third_moment_horizontal": third_horizontal,
                        "third_moment_vertical": third_vertical,
                        "third_moment_divergence": third_horizontal + third_vertical,
                        "other_B_divergence": other_horizontal + other_vertical,
                    }.items()
                })
            record[name] = {
                "corrected_residual_rms": _rms(projected["corrected_residual"]),
                "corrected_residual_max_abs": float(np.max(np.abs(projected["corrected_residual"]))),
                "uncorrected_residual_rms": _rms(projected["uncorrected_residual"]),
                "difference_rms": _rms(projected["difference"]),
                "flux_divergence_rms": _rms(projected["flux_divergence"]),
                "continuity_correction_rms": _rms(projected["continuity_correction"]),
            }
            if name == "matched":
                final_fields = projected
        records.append(record)
    return records, final_fields


def run(velocity_file, reference_file, time, height, support_radius, horizontal_size=None, width=3):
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
    baseline = collocate(u[3], v[3], (w_faces[3] + w_faces[4]) / 2, "average")
    if shape != native_shape:
        baseline = resize_horizontal(baseline, shape)
    frame = np.mean(baseline, axis=(0, 1))
    frame[2] = 0.
    levels = compatible_levels(u, v, w_faces, rho, rho_faces)
    _, grad, h, native_check = reconstruct_center(u, v, w_faces, rho, rho_faces, spacing, dz, width)
    if not np.allclose(native_check, native[3], rtol=0, atol=1e-12):
        raise ArithmeticError("reconstructed native divergence differs from the loaded native divergence")
    if shape != native_shape:
        levels = np.stack([resize_horizontal(level, shape) for level in levels])
        grad = resize_horizontal(grad, shape)
    padded = np.stack([resize_horizontal(level - frame, pad_shape) for level in levels])
    grad = resize_horizontal(grad, pad_shape)
    steps = dz * np.array([0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625])
    records, fields = independent_identity_checks(
        padded, rho, dz, pad_spacing, H_pad, grad, shape, steps, width=width
    )
    native_projected = resize_horizontal(native[3], shape)
    native_error = _rms(fields["chi"] - native_projected)
    if native_error > 1e-10:
        raise ArithmeticError(f"reconstructed and native continuity differ by RMS {native_error:g}")
    summary = {
        "velocity_file": str(velocity_file), "reference_file": str(reference_file),
        "time_s": float(time), "height_m": float(heights[3]),
        "native_shape": list(native_shape), "analysis_shape": list(shape),
        "horizontal_spacing_m": list(analysis_spacing), "vertical_spacing_m": dz,
        "H_support_radius_m": float(support_radius), "vertical_stencil_width": width,
        "density_log_gradient_per_m": h, "comoving_frame_velocity_m_per_s": frame.tolist(),
        "native_continuity_rms_per_s": _rms(native[3]),
        "retained_native_continuity_rms_per_s": _rms(native_projected),
        "reconstructed_continuity_rms_per_s": _rms(fields["chi"]),
        "native_continuity_field_difference_rms_per_s": native_error,
        "method": "The center field and its derivatives use the C-grid-compatible reconstruction. "
                  "Within the bounding vertical faces, horizontal velocity is linear with the "
                  "selected center derivative, density is exponential with the selected center "
                  "logarithmic derivative, and vertical mass flux is linear through the native "
                  "bounding faces. The vertical divergence of B is a centered finite difference "
                  "of rho(z) B_z(z) evaluated from this same reconstruction. The horizontal "
                  "divergence of B is spectral on a threefold padded grid. The nonlocal "
                  "B is also split into minus one quarter of the G-filtered centered "
                  "third moment and the remaining flux, with both vertical divergences "
                  "independently differenced on the same local reconstruction. The "
                  "commutator-flux divergence is evaluated by its exact matched-filter endpoint "
                  "expression; the commutator flux vector is not constructed. The explicit "
                  "continuity correction is retained. The field is only continuity-compatible "
                  "at the central level; step refinement checks the identity for this "
                  "reconstructed field, not physical accuracy or vertical-grid convergence.",
        "steps": records,
    }
    return summary, fields


def save_plots(summary, fields, output):
    extent = (0, summary["analysis_shape"][1] * summary["horizontal_spacing_m"][1] / 1000,
              0, summary["analysis_shape"][0] * summary["horizontal_spacing_m"][0] / 1000)
    quantities = (
        ("D_G", r"$D_G^\rho$"), ("pi_H", r"$\Pi_H$"),
        ("difference", r"$D_G^\rho-\Pi_H$"), ("flux_divergence", r"Full flux divergence"),
        ("continuity_correction", r"Continuity correction $R_\chi$"),
        ("corrected_residual", "Corrected identity residual"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True, sharey=True, layout="constrained")
    for ax, (key, title) in zip(axes.flat, quantities):
        values = fields[key]
        limit = float(np.max(np.abs(values)))
        if limit == 0:
            limit = 1.
        image = ax.imshow(values, origin="lower", extent=extent, cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set_title(f"{title}\nRMS {_rms(values):.2e}")
        fig.colorbar(image, ax=ax, label=r"m$^2$ s$^{-3}$", shrink=0.85)
    for ax in axes[-1, :]:
        ax.set_xlabel("y (km)")
    for ax in axes[:, 0]:
        ax.set_ylabel("x (km)")
    fig.suptitle(plot_context(summary) + "\nMatched identity: finest local vertical difference; "
                 "individual colour scales")
    fig.savefig(output / "full_identity_maps.png", dpi=180)
    fig.savefig(output / "full_identity_maps.pdf")
    plt.close(fig)

    components = (
        ("horizontal_B_divergence", r"$\nabla_h\cdot B_h$"),
        ("vertical_B_divergence", r"$\rho_0^{-1}\partial_z(\rho_0 B_z)$"),
        ("commutator_divergence", r"$\nabla_h\cdot C$"),
        ("flux_divergence", "Full flux divergence"),
        ("continuity_correction", r"$R_\chi$"),
        ("corrected_residual", "Corrected identity residual"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True, sharey=True, layout="constrained")
    for ax, (key, title) in zip(axes.flat, components):
        values = fields[key]
        limit = float(np.max(np.abs(values)))
        if limit == 0:
            limit = 1.
        image = ax.imshow(values, origin="lower", extent=extent, cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set_title(f"{title}\nRMS {_rms(values):.2e}")
        fig.colorbar(image, ax=ax, label=r"m$^2$ s$^{-3}$", shrink=0.85)
    for ax in axes[-1, :]:
        ax.set_xlabel("y (km)")
    for ax in axes[:, 0]:
        ax.set_ylabel("x (km)")
    fig.suptitle(plot_context(summary) + "\nFlux-divergence components; individual colour scales")
    fig.savefig(output / "flux_component_maps.png", dpi=180)
    fig.savefig(output / "flux_component_maps.pdf")
    plt.close(fig)

    split_identity = (
        r"$D_G^\rho-\Pi_H=Q_3+\nabla_\rho\cdot(B+M_G/4)"
        r"+\nabla_h\cdot C+R_\chi$"
    )
    third_components = (
        ("D_G", r"$D_G^\rho$"),
        ("pi_H", r"$\Pi_H$"),
        ("third_moment_divergence", r"$Q_3=-\frac{1}{4}\nabla_\rho\cdot M_G$"),
        ("other_B_divergence", r"$\nabla_\rho\cdot(B+M_G/4)$"),
        ("commutator_divergence", r"$\nabla_h\cdot C$"),
        ("flux_divergence", "Full flux divergence"),
        ("third_moment_horizontal", r"Horizontal $Q_3$"),
        ("third_moment_vertical", r"Vertical $Q_3$"),
    )
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharex=True, sharey=True, layout="constrained")
    for ax, (key, title) in zip(axes.flat, third_components):
        values = fields[key]
        limit = float(np.max(np.abs(values)))
        if limit == 0:
            limit = 1.
        image = ax.imshow(values, origin="lower", extent=extent, cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set_title(f"{title}\nRMS {_rms(values):.2e}")
        fig.colorbar(image, ax=ax, label=r"m$^2$ s$^{-3}$", shrink=0.85)
    for ax in axes[-1, :]:
        ax.set_xlabel("y (km)")
    for ax in axes[:, 0]:
        ax.set_ylabel("x (km)")
    fig.suptitle(plot_context(summary) + "\n" + split_identity + "\n"
                 + r"$M_{G,j}=s_G(u_j,u_i,u_i)$; individual colour scales")
    fig.savefig(output / "third_moment_flux_maps.png", dpi=180)
    fig.savefig(output / "third_moment_flux_maps.pdf")
    plt.close(fig)

    _, y_index = np.unravel_index(np.argmax(np.abs(fields["difference"])), fields["difference"].shape)
    x_km = np.arange(summary["analysis_shape"][0]) * summary["horizontal_spacing_m"][0] / 1000
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, layout="constrained")
    for key, label in (("D_G", r"$D_G^\rho$"), ("pi_H", r"$\Pi_H$")):
        axes[0].plot(x_km, fields[key][:, y_index], label=label)
    axes[0].set_title("Transfer diagnostics")
    axes[1].plot(x_km, fields["difference"][:, y_index], label=r"$D_G^\rho-\Pi_H$")
    axes[1].plot(x_km, fields["flux_divergence"][:, y_index],
                 label="Full flux divergence", linestyle="--")
    axes[1].plot(x_km, fields["continuity_correction"][:, y_index],
                 label=r"$R_\chi$", linestyle=":")
    axes[1].plot(x_km, (fields["flux_divergence"] + fields["continuity_correction"])[:, y_index],
                 label=r"Flux divergence $+R_\chi$", linestyle="-.")
    axes[1].set_title("Identity balance")
    axes[2].plot(x_km, fields["corrected_residual"][:, y_index], label="Corrected residual")
    axes[2].axhline(0, color="black", linewidth=0.6)
    axes[2].set_title("Residual (separate vertical scale)")
    for ax in axes:
        ax.set_ylabel(r"m$^2$ s$^{-3}$")
        ax.grid(alpha=0.3)
        ax.legend(ncol=2, fontsize=8)
    axes[-1].set_xlabel("x (km)")
    y_km = y_index * summary["horizontal_spacing_m"][1] / 1000
    fig.suptitle(plot_context(summary) + f"\nTransect at y = {y_km:g} km, through the peak transfer difference")
    fig.savefig(output / "identity_transect.png", dpi=180)
    fig.savefig(output / "identity_transect.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, layout="constrained")
    axes[0].plot(x_km, fields["D_G"][:, y_index], label=r"$D_G^\rho$")
    axes[0].plot(x_km, fields["pi_H"][:, y_index], label=r"$\Pi_H$")
    axes[0].plot(x_km, (fields["pi_H"] + fields["third_moment_divergence"])[:, y_index],
                 label=r"$\Pi_H+Q_3$")
    axes[0].set_title("Transfer diagnostics and centred-third-moment contribution")
    for key, label in (
        ("difference", r"$D_G^\rho-\Pi_H$"),
        ("third_moment_divergence", r"$Q_3$"),
        ("other_B_divergence", r"$\nabla_\rho\cdot(B+M_G/4)$"),
        ("commutator_divergence", r"$\nabla_h\cdot C$"),
    ):
        axes[1].plot(x_km, fields[key][:, y_index], label=label)
    axes[1].plot(x_km, (fields["flux_divergence"] + fields["continuity_correction"])[:, y_index],
                 label=r"Full flux divergence $+R_\chi$", linestyle="--")
    axes[1].set_title("Contributions to the identity")
    axes[2].plot(x_km, fields["corrected_residual"][:, y_index], label="Corrected residual")
    axes[2].axhline(0, color="black", linewidth=0.6)
    axes[2].set_title("Residual (separate vertical scale)")
    for ax in axes:
        ax.set_ylabel(r"m$^2$ s$^{-3}$")
        ax.grid(alpha=0.3)
        ax.legend(ncol=2, fontsize=8)
    axes[-1].set_xlabel("x (km)")
    fig.suptitle(plot_context(summary) + "\n" + split_identity
                 + f"\nCentred third moment: transect at y = {y_km:g} km")
    fig.savefig(output / "third_moment_flux_transect.png", dpi=180)
    fig.savefig(output / "third_moment_flux_transect.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    for name in ("same", "matched"):
        ax.loglog([record["step_m"] for record in summary["steps"]],
                  [record[name]["corrected_residual_rms"] for record in summary["steps"]],
                  "o-", label=name)
    ax.set_xlabel("Vertical half-step within local reconstruction (m)")
    ax.set_ylabel(r"Corrected residual RMS (m$^2$ s$^{-3}$)")
    ax.set_title(plot_context(summary))
    ax.grid(which="both", alpha=0.3)
    ax.legend()
    fig.savefig(output / "identity_step_convergence.png", dpi=180)
    fig.savefig(output / "identity_step_convergence.pdf")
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
    parser.add_argument("--width", type=int, choices=(3, 5, 7), default=3)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    summary, fields = run(args.velocity_file, args.reference_file, args.time, args.height,
                          args.support_radius, args.horizontal_size, args.width)
    args.output_dir.mkdir(parents=True)
    with (args.output_dir / "results.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    np.savez_compressed(args.output_dir / "fields.npz", **fields)
    save_plots(summary, fields, args.output_dir)
    print(f"Wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()

"""Check the same-filter three-budget transfer partition on MONC fields."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.cartesian.monc_compatible_identity import centered_third_moment, local_velocity_at_offset
from experiments.cartesian.monc_compatible_reconstruction import compatible_levels, reconstruct_center
from experiments.cartesian.monc_discretization_checks import (
    _increment_transfer, _rms, collocate, horizontal_derivative, load_monc_staggered, plot_context,
    remove_nyquist, resize_horizontal,
)
from lossett.calc.cartesian_filter import (
    filter_horizontal, increment_transfer_decomposition, les_transfer_decomposition,
    matched_kernel, mollifier_kernel,
)
from lossett.calc.transfer_orientation import les_transfer_orientation


def partition_checks(velocity, grad, h, dz, spacing, kernel, output_shape, steps):
    r"""Independently difference the stress and third-moment fluxes.

    For chi = div_rho(u), the partition for a general reconstructed field is
    D = (Pi + T)/2 + div_rho(-M + v tr(tau))/4
        - (chi tr(tau) + filtered_chi |v|^2)/4.
    """
    steps = np.asarray(steps, dtype=float)
    if (steps.ndim != 1 or not steps.size or not np.all(np.isfinite(steps))
            or np.any(steps <= 0) or np.any(steps > dz / 2)):
        raise ValueError("steps must be positive and within the bounding faces")

    def state(u):
        mean = filter_horizontal(u, kernel)
        stress = filter_horizontal(u[..., :, None] * u[..., None, :], kernel)
        stress -= mean[..., :, None] * mean[..., None, :]
        flux = -centered_third_moment(u, kernel)
        flux += (u - mean) * np.trace(stress, axis1=-2, axis2=-1)[..., None]
        return mean, stress, flux

    mean, stress, flux = state(velocity)
    grad_mean = filter_horizontal(grad, kernel)
    residual_velocity = velocity - mean
    trace = np.trace(stress, axis1=-2, axis2=-1)
    chi = np.trace(grad, axis1=-2, axis2=-1) + h * velocity[..., 2]
    correction = -(chi * trace + filter_horizontal(chi, kernel)
                   * np.sum(residual_velocity**2, axis=-1)) / 4
    pi = -np.einsum("...ij,...ij->...", stress, grad_mean)
    transfer = np.sum(_increment_transfer(velocity, grad, h, kernel), axis=-1)
    horizontal_stress_divergence = sum(
        horizontal_derivative(stress[..., :, j], j, spacing[j], "spectral") for j in range(2)
    )
    horizontal_flux_divergence = sum(
        horizontal_derivative(flux[..., j], j, spacing[j], "spectral") for j in range(2)
    )
    records = []
    final_fields = {}
    for step in steps:
        _, stress_plus, flux_plus = state(local_velocity_at_offset(velocity, grad, h, dz, step))
        _, stress_minus, flux_minus = state(local_velocity_at_offset(velocity, grad, h, dz, -step))
        plus_weight, minus_weight = np.exp(h * step), np.exp(-h * step)
        div_stress = horizontal_stress_divergence + (
            plus_weight * stress_plus[..., :, 2] - minus_weight * stress_minus[..., :, 2]
        ) / (2 * step)
        div_flux = horizontal_flux_divergence + (
            plus_weight * flux_plus[..., 2] - minus_weight * flux_minus[..., 2]
        ) / (2 * step)
        residual_transfer = (
            np.sum(residual_velocity * div_stress, axis=-1)
            - np.einsum("...i,...j,...ij->...", residual_velocity, residual_velocity, grad_mean)
        )
        partition = (pi + residual_transfer) / 2 + div_flux / 4
        fields = {
            "D": transfer, "pi": pi, "T": residual_transfer, "flux_divergence": div_flux,
            "continuity_correction": correction, "chi": chi,
            "uncorrected_residual": transfer - partition,
            "corrected_residual": transfer - partition - correction,
        }
        final_fields = {key: resize_horizontal(value, output_shape) for key, value in fields.items()}
        records.append({
            "step_m": float(step),
            **{f"{key}_rms": _rms(value) for key, value in final_fields.items()},
            "corrected_residual_max_abs": float(np.max(np.abs(final_fields["corrected_residual"]))),
        })
    return records, final_fields


def four_part_fields(velocity, grad, h, kernel, output_shape):
    """Evaluate matched increments and LES components on the same padded field."""
    increment_kernel = matched_kernel(kernel)
    increment_parts = increment_transfer_decomposition(
        velocity, grad, increment_kernel, density_log_gradient=h
    )
    mean = filter_horizontal(velocity, kernel)
    stress = filter_horizontal(velocity[..., :, None] * velocity[..., None, :], kernel)
    stress -= mean[..., :, None] * mean[..., None, :]
    grad_mean = filter_horizontal(grad, kernel)
    les_parts = les_transfer_decomposition(stress, grad_mean)
    result = {
        f"{prefix}_{name}": resize_horizontal(value, output_shape)
        for prefix, parts in (("increment", increment_parts), ("les", les_parts))
        for name, value in parts.items()
    }
    direct_increment = resize_horizontal(
        np.sum(_increment_transfer(velocity, grad, h, increment_kernel), axis=-1), output_shape
    )
    direct_les = resize_horizontal(-np.einsum("...ij,...ij->...", stress, grad_mean), output_shape)
    errors = {
        "increment_sum_error_rms": _rms(sum(result[f"increment_{name}"] for name in increment_parts)
                                        - direct_increment),
        "les_sum_error_rms": _rms(sum(result[f"les_{name}"] for name in les_parts) - direct_les),
    }
    if errors["increment_sum_error_rms"] > 1e-10 or errors["les_sum_error_rms"] > 1e-10:
        raise ArithmeticError(f"four-part decomposition failed to recover total transfers: {errors}")
    return result, errors


def orientation_fields(velocity, grad, kernel):
    """Evaluate orientation factors before projection of nonlinear products."""
    mean = filter_horizontal(velocity, kernel)
    stress = filter_horizontal(velocity[..., :, None] * velocity[..., None, :], kernel)
    stress -= mean[..., :, None] * mean[..., None, :]
    grad_mean = filter_horizontal(grad, kernel)
    normal = np.broadcast_to(np.array([0., 0., 1.]), velocity.shape)
    factors = les_transfer_orientation(stress, grad_mean, normal)
    parts = les_transfer_decomposition(stress, grad_mean)
    factors["deviatoric_transfer"] = parts["horizontal_deviatoric"]
    factors["mixed_transfer"] = parts["mixed"]
    deviatoric_mask = (np.isfinite(factors["horizontal_anisotropy"])
                       & np.isfinite(factors["cos_twice_principal_angle"]))
    mixed_mask = np.isfinite(factors["cos_mixed_angle"])
    errors = {}
    for name, mask, computed, expected in (
        ("deviatoric", deviatoric_mask,
         -2 * factors["horizontal_energy"] * factors["horizontal_anisotropy"]
         * factors["deviatoric_strain_magnitude"] * factors["cos_twice_principal_angle"],
         factors["deviatoric_transfer"]),
        ("mixed", mixed_mask,
         -2 * factors["mixed_stress_magnitude"] * factors["mixed_strain_magnitude"]
         * factors["cos_mixed_angle"], factors["mixed_transfer"]),
    ):
        errors[f"{name}_defined_fraction"] = float(np.mean(mask))
        errors[f"{name}_factorization_error_rms"] = _rms((computed - expected)[mask]) if np.any(mask) else None
        if np.any(mask) and not np.allclose(computed[mask], expected[mask], rtol=1e-10, atol=1e-12):
            raise ArithmeticError(f"{name} orientation factors do not reconstruct the LES transfer")
    return factors, errors


def run(velocity_file, reference_file, time, height, support_radius, horizontal_size=None, width=3,
        four_part=False, orientation=False):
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
    baseline = collocate(u[3], v[3], (w_faces[3] + w_faces[4]) / 2, "average")
    if shape != native_shape:
        baseline = resize_horizontal(baseline, shape)
    frame = np.mean(baseline, axis=(0, 1))
    frame[2] = 0.
    velocity = compatible_levels(u, v, w_faces, rho, rho_faces)[3]
    _, grad, h, native_check = reconstruct_center(u, v, w_faces, rho, rho_faces, spacing, dz, width)
    if not np.allclose(native_check, native[3], rtol=0, atol=1e-12):
        raise ArithmeticError("reconstructed native divergence differs from the loaded native divergence")
    if shape != native_shape:
        velocity = resize_horizontal(velocity, shape)
        grad = resize_horizontal(grad, shape)
    padded_velocity = resize_horizontal(velocity - frame, pad_shape)
    padded_grad = resize_horizontal(grad, pad_shape)
    records, fields = partition_checks(
        padded_velocity, padded_grad,
        h, dz, tuple(d / 3 for d in analysis_spacing), H_pad, shape,
        dz * np.array([0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625]),
    )
    native_error = _rms(fields["chi"] - resize_horizontal(native[3], shape))
    if native_error > 1e-10:
        raise ArithmeticError(f"reconstructed and native continuity differ by RMS {native_error:g}")
    summary = {
        "velocity_file": str(velocity_file), "reference_file": str(reference_file),
        "time_s": float(time), "height_m": float(heights[3]),
        "native_shape": list(native_shape), "analysis_shape": list(shape),
        "horizontal_spacing_m": list(analysis_spacing), "vertical_spacing_m": dz,
        "filter_support_radius_m": float(support_radius), "vertical_stencil_width": width,
        "density_log_gradient_per_m": h, "comoving_frame_velocity_m_per_s": frame.tolist(),
        "native_continuity_field_difference_rms_per_s": native_error,
        "method": "The same horizontal filter is used for D, Pi, T and the flux. "
                  "The vertical divergences of the stress and the third-moment flux are "
                  "centered differences of reference-mass-weighted quantities on one local "
                  "compatible reconstruction. Horizontal products are evaluated on a "
                  "threefold padded grid. The explicit continuity correction retains "
                  "the native continuity defect. This tests the transfer partition, not "
                  "the time-dependent energy budgets or physical derivative accuracy.",
        "steps": records,
    }
    if four_part:
        components, errors = four_part_fields(padded_velocity, padded_grad, h, H_pad, shape)
        fields.update(components)
        summary["four_part"] = {
            "increment_filter": "G=H*H", "les_filter": "H",
            "component_rms": {name: _rms(value) for name, value in components.items()},
            **errors,
        }
    if orientation:
        orientation_result, errors = orientation_fields(padded_velocity, padded_grad, H_pad)
        fields.update({f"orientation_{name}": value for name, value in orientation_result.items()})
        summary["orientation"] = {
            "shape": list(pad_shape),
            "spacing_m": [d / 3 for d in analysis_spacing],
            "description": "Factors are computed pointwise on the threefold padded grid before "
                           "projection of nonlinear products. Their products reconstruct the "
                           "padded-grid contractions, not the previously projected component maps. "
                           "Zero denominators produce NaN; near-zero magnitudes can make angles "
                           "ill-conditioned. The interpolated discrete filter may not preserve "
                           "positive stress, so normalized anisotropy is not constrained to [0, 1].",
            **errors,
        }
    return summary, fields


def save_orientation_plots(summary, fields, output):
    groups = (
        ("orientation_deviatoric", (
            ("horizontal_energy", r"$k_h$", r"m$^2$ s$^{-2}$"),
            ("horizontal_anisotropy", r"$a_h=\lambda_\tau/k_h$", "1"),
            ("deviatoric_stress_magnitude", r"$\lambda_\tau$", r"m$^2$ s$^{-2}$"),
            ("deviatoric_strain_magnitude", r"$\lambda_S$", r"s$^{-1}$"),
            ("cos_twice_principal_angle", r"$\cos(2\varphi)$", "1"),
            ("deviatoric_transfer", r"$\Pi_{H,\mathrm{dev}}$", r"m$^2$ s$^{-3}$"),
        ), r"$\Pi_{H,\mathrm{dev}}=-2k_h a_h\lambda_S\cos(2\varphi)$"),
        ("orientation_mixed", (
            ("mixed_stress_magnitude", r"$|\mathbf{q}_\tau|$", r"m$^2$ s$^{-2}$"),
            ("mixed_strain_magnitude", r"$|\mathbf{s}_r|$", r"s$^{-1}$"),
            ("cos_mixed_angle", r"$\cos\psi$", "1"),
            ("mixed_transfer", r"$\Pi_{H,\mathrm{mixed}}$", r"m$^2$ s$^{-3}$"),
        ), r"$\Pi_{H,\mathrm{mixed}}=-2|\mathbf{q}_\tau||\mathbf{s}_r|\cos\psi$"),
    )
    shape = summary["orientation"]["shape"]
    spacing = summary["orientation"]["spacing_m"]
    extent = (0, shape[1] * spacing[1] / 1000, 0, shape[0] * spacing[0] / 1000)
    for filename, components, title in groups:
        columns = 3 if len(components) == 6 else 2
        fig, axes = plt.subplots(2, columns, figsize=(5 * columns, 8),
                                 sharex=True, sharey=True, layout="constrained")
        for ax, (key, label, unit) in zip(axes.flat, components):
            values = fields[f"orientation_{key}"]
            finite = values[np.isfinite(values)]
            if finite.size:
                if key.startswith("cos_"):
                    vmin, vmax, cmap = -1., 1., "RdBu_r"
                elif key.endswith("transfer") or (np.min(finite) < 0):
                    limit = float(np.max(np.abs(finite)))
                    vmin, vmax, cmap = -limit, limit, "RdBu_r"
                else:
                    vmin, vmax, cmap = 0., float(np.max(finite)), "viridis"
                if vmin == vmax:
                    vmax = vmin + 1.
                image = ax.imshow(np.ma.masked_invalid(values), origin="lower", extent=extent,
                                  cmap=cmap, vmin=vmin, vmax=vmax)
                fig.colorbar(image, ax=ax, shrink=0.85, label=unit)
            else:
                ax.text(0.5, 0.5, "Undefined everywhere", ha="center", va="center",
                        transform=ax.transAxes)
            ax.set_title(label)
        for ax in axes[-1, :]:
            ax.set_xlabel("y (km)")
        for ax in axes[:, 0]:
            ax.set_ylabel("x (km)")
        fig.suptitle(plot_context(summary) + "\n" + title
                     + "\nPadded grid; individual colour scales; undefined factors masked")
        fig.savefig(output / f"{filename}.png", dpi=180)
        fig.savefig(output / f"{filename}.pdf")
        plt.close(fig)


def save_four_part_plots(summary, fields, output):
    names = ("horizontal_isotropic", "vertical_normal", "horizontal_deviatoric", "mixed")
    labels = ("Horizontal isotropic", "Vertical normal", "Horizontal deviatoric", "Mixed")
    les_expressions = (
        r"$-\frac{1}{2}(\tau_{xx}+\tau_{yy})(\partial_x U+\partial_y V)$",
        r"$-\tau_{zz}\partial_z W$",
        r"$-\frac{1}{2}(\tau_{xx}-\tau_{yy})(\partial_x U-\partial_y V)$"
        "\n" r"$-\tau_{xy}(\partial_y U+\partial_x V)$",
        r"$-\tau_{xz}(\partial_z U+\partial_x W)$"
        "\n" r"$-\tau_{yz}(\partial_z V+\partial_y W)$",
    )
    nx, ny = summary["analysis_shape"]
    dx, dy = summary["horizontal_spacing_m"]
    extent = (0, ny * dy / 1000, 0, nx * dx / 1000)
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharex=True, sharey=True, layout="constrained")
    for row, prefix in enumerate(("increment", "les")):
        for column, (name, label) in enumerate(zip(names, labels)):
            values = fields[f"{prefix}_{name}"]
            limit = float(np.max(np.abs(values)))
            if limit == 0:
                limit = 1.
            ax = axes[row, column]
            image = ax.imshow(values, origin="lower", extent=extent, cmap="RdBu_r", vmin=-limit, vmax=limit)
            title = label if prefix == "increment" else f"{label}\n{les_expressions[column]}"
            ax.set_title(f"{title}\nRMS {_rms(values):.2e}", fontsize=9)
            fig.colorbar(image, ax=ax, label=r"m$^2$ s$^{-3}$", shrink=0.85)
        axes[row, 0].set_ylabel(("Increment $D_G^\\rho$" if row == 0 else "LES $\\Pi_H$") + "\nx (km)")
    for ax in axes[-1, :]:
        ax.set_xlabel("y (km)")
    fig.suptitle(
        plot_context(summary) + "\nFour-part matched transfers; individual colour scales\n"
        r"$\tau_{ij}=s_H(u_i,u_j),\quad (U,V,W)=(u^r,v^r,w^r)$"
    )
    fig.savefig(output / "four_part_maps.png", dpi=180)
    fig.savefig(output / "four_part_maps.pdf")
    plt.close(fig)

    increment_total = sum(fields[f"increment_{name}"] for name in names)
    _, y_index = np.unravel_index(np.argmax(np.abs(increment_total)), increment_total.shape)
    x_km = np.arange(nx) * dx / 1000
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, layout="constrained")
    for ax, prefix, title in zip(axes, ("increment", "les"), (r"$D_G^\rho$", r"$\Pi_H$")):
        for name, label in zip(names, labels):
            ax.plot(x_km, fields[f"{prefix}_{name}"][:, y_index], label=label,
                    linestyle="--" if name == "horizontal_deviatoric" else "-")
        ax.plot(x_km, sum(fields[f"{prefix}_{name}"][:, y_index] for name in names),
                color="black", linewidth=1.5, label="Total")
        ax.set_title(title)
        ax.set_ylabel(r"m$^2$ s$^{-3}$")
        ax.grid(alpha=0.3)
        ax.legend(ncol=3, fontsize=8)
    axes[-1].set_xlabel("x (km)")
    fig.suptitle(plot_context(summary) + f"\nFour-part transfer transect at y = {y_index * dy / 1000:g} km")
    fig.savefig(output / "four_part_transect.png", dpi=180)
    fig.savefig(output / "four_part_transect.pdf")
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
    parser.add_argument("--four-part", action="store_true", help="also save matched increment and LES components")
    parser.add_argument("--orientation", action="store_true", help="also save LES magnitude and angle factors")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    summary, fields = run(args.velocity_file, args.reference_file, args.time, args.height,
                          args.support_radius, args.horizontal_size, args.width, args.four_part, args.orientation)
    args.output_dir.mkdir(parents=True)
    with (args.output_dir / "results.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    np.savez_compressed(args.output_dir / "fields.npz", **fields)
    if args.four_part:
        save_four_part_plots(summary, fields, args.output_dir)
    if args.orientation:
        save_orientation_plots(summary, fields, args.output_dir)
    print(f"Wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()

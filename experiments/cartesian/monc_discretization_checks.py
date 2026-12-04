"""Controlled collocation, derivative and aliasing checks on a MONC scalar level."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import resample
import xarray as xr

from lossett.calc.cartesian_filter import filter_horizontal, increment_moments, matched_kernel, mollifier_kernel
from experiments.cartesian.monc_identity_pilot import _horizontal_derivative, _native_continuity


def plot_context(summary):
    simulation = Path(summary["velocity_file"]).parent.name
    dx, dy = summary["horizontal_spacing_m"]
    support = (summary["filter_support_radius_m"] if "filter_support_radius_m" in summary
               else summary["H_support_radius_m"])
    return (f"MONC {simulation} | t = {summary['time_s']:g} s | z = {summary['height_m']:g} m | "
            f"H support = {support:g} m | "
            f"grid = {dx:g} x {dy:g} m")


def remove_nyquist(values):
    """Remove ambiguous even-grid Nyquist modes along the first two axes."""
    spectrum = np.fft.fft2(values, axes=(0, 1))
    for axis in (0, 1):
        if values.shape[axis] % 2 == 0:
            index = [slice(None)] * values.ndim
            index[axis] = values.shape[axis] // 2
            spectrum[tuple(index)] = 0
    return np.fft.ifft2(spectrum, axes=(0, 1)).real


def resize_horizontal(values, shape):
    """Periodically interpolate or project first two axes, with Nyquist modes omitted."""
    values = remove_nyquist(np.asarray(values))
    return remove_nyquist(resample(resample(values, shape[0], axis=0), shape[1], axis=1))


def shift_face_to_center(values, axis):
    """Band-limited periodic shift by minus half a grid cell."""
    values = remove_nyquist(values)
    n = values.shape[axis]
    shape = [1] * values.ndim
    shape[axis] = n
    phase = np.exp(-1j * np.pi * np.fft.fftfreq(n)).reshape(shape)
    return np.fft.ifft(np.fft.fft(values, axis=axis) * phase, axis=axis).real


def collocate(u, v, w, method):
    if method == "average":
        u = (u + np.roll(u, 1, axis=0)) / 2
        v = (v + np.roll(v, 1, axis=1)) / 2
    elif method == "fourier":
        u = shift_face_to_center(u, 0)
        v = shift_face_to_center(v, 1)
    else:
        raise ValueError(f"unknown collocation: {method}")
    return remove_nyquist(np.stack((u, v, w), axis=-1))


def vertical_derivative(values, spacing, width):
    """Centered derivative at the middle of seven uniformly spaced levels."""
    coefficients = {
        3: np.array([-1, 0, 1]) / 2,
        5: np.array([1, -8, 0, 8, -1]) / 12,
        7: np.array([-1, 9, -45, 0, 45, -9, 1]) / 60,
    }
    if width not in coefficients or values.shape[0] != 7:
        raise ValueError("seven levels and a 3, 5 or 7 point stencil are required")
    half = width // 2
    return np.tensordot(coefficients[width], values[3 - half:4 + half], axes=(0, 0)) / spacing


def horizontal_derivative(values, axis, spacing, method):
    if method == "spectral":
        return _horizontal_derivative(values, axis, spacing)
    if method == "centered":
        return (np.roll(values, -1, axis=axis) - np.roll(values, 1, axis=axis)) / (2 * spacing)
    raise ValueError(f"unknown horizontal derivative: {method}")


def _filtered_state(velocity, H, K):
    F = filter_horizontal
    U = F(velocity, H)
    tau = F(velocity[..., :, None] * velocity[..., None, :], H) - U[..., :, None] * U[..., None, :]
    energy = np.sum(velocity**2, axis=-1) / 2
    u_K = F(velocity, K)
    structure = F(2 * energy, K) - 2 * np.sum(velocity * u_K, axis=-1) + 2 * energy
    A = np.sum(U**2, axis=-1)[..., None] * U / 2 + np.einsum("...ij,...j->...i", tau, U)
    B = A - (F(energy[..., None] * velocity, K) + energy[..., None] * velocity) / 2
    B += velocity * structure[..., None] / 4
    return U, tau, energy, u_K, structure, B


def _increment_transfer(velocity, grad, h, kernel):
    """Expanded all-origin counterpart of the direct separation integral."""
    F = filter_horizontal
    norm2 = np.sum(velocity**2, axis=-1)
    parts = []
    for j in range(3):
        divergence = grad[..., j, j] + (h * velocity[..., 2] if j == 2 else 0)
        scalar = F(divergence * norm2, kernel) - 2 * np.sum(velocity * F(
            divergence[..., None] * velocity, kernel), axis=-1) + norm2 * F(divergence, kernel)
        advection = np.zeros_like(norm2)
        for i in range(3):
            derivative = grad[..., i, j]
            advection += (F(velocity[..., i] * velocity[..., j] * derivative, kernel)
                          - velocity[..., i] * F(velocity[..., j] * derivative, kernel)
                          - velocity[..., j] * F(velocity[..., i] * derivative, kernel)
                          + velocity[..., i] * velocity[..., j] * F(derivative, kernel))
        parts.append(-(scalar + 2 * advection) / 4)
    return np.stack(parts, axis=-1)


def _analytic_flux_divergence(velocity, grad, h, H, K, state):
    """Differentiate each flux component by the product rule before grid projection."""
    F = filter_horizontal
    U, tau, energy, u_K, structure, B = state
    parts = []
    for j in range(3):
        du = grad[..., :, j]
        dU = F(du, H)
        douter = du[..., :, None] * velocity[..., None, :] + velocity[..., :, None] * du[..., None, :]
        dtau = F(douter, H) - dU[..., :, None] * U[..., None, :] - U[..., :, None] * dU[..., None, :]
        denergy = np.sum(velocity * du, axis=-1)
        dE = np.sum(U * dU, axis=-1)
        dA = (dE * U[..., j] + np.sum(U**2, axis=-1) / 2 * dU[..., j]
              + np.sum(dU * tau[..., :, j] + U * dtau[..., :, j], axis=-1))
        deu = denergy * velocity[..., j] + energy * du[..., j]
        dstructure = (F(2 * denergy, K)
                      - 2 * np.sum(du * u_K + velocity * F(du, K), axis=-1) + 2 * denergy)
        part = dA - (F(deu, K) + deu) / 2 + (du[..., j] * structure + velocity[..., j] * dstructure) / 4
        parts.append(part + h * B[..., 2] if j == 2 else part)
    return np.stack(parts, axis=-1)


def evaluate(levels, rho, dz, spacing, H, *, horizontal="spectral", vertical=3,
             center_gradient=None):
    """Return full-grid terms for two identities, using the same represented field.

    An optional independently reconstructed center gradient is used for local
    terms; finite differences of fluxes still use the supplied level values.
    """
    velocity = levels[3]
    if center_gradient is None:
        grad = np.empty(velocity.shape + (3,))
        for j in range(2):
            grad[..., j] = horizontal_derivative(velocity, j, spacing[j], horizontal)
        grad[..., 2] = vertical_derivative(levels, dz, vertical)
    else:
        grad = np.asarray(center_gradient, dtype=float)
        if grad.shape != velocity.shape + (3,) or not np.all(np.isfinite(grad)):
            raise ValueError("center_gradient must be finite and match the velocity grid")
    h = float(vertical_derivative(np.log(rho), dz, vertical))
    chi = np.trace(grad, axis1=-2, axis2=-1) + h * velocity[..., 2]
    nonlinear = np.einsum("...ij,...j->...i", grad, velocity)
    energy = np.sum(velocity**2, axis=-1) / 2
    F = filter_horizontal
    U = F(velocity, H)
    grad_U = F(grad, H)
    n_H = F(nonlinear, H)
    chi_H = F(chi, H)
    uchi_H = F(velocity * chi[..., None], H)
    energy_gradient = np.einsum("...i,...ij->...j", velocity, grad)
    energy_flux = energy[..., None] * velocity
    product_defect = []
    for j in range(2):
        product_defect.append(horizontal_derivative(energy_flux[..., j], j, spacing[j], horizontal)
                              - velocity[..., j] * energy_gradient[..., j] - energy * grad[..., j, j])
    energy_flux_levels = np.sum(levels**2, axis=-1) * levels[..., 2] / 2
    product_defect.append(vertical_derivative(energy_flux_levels, dz, vertical)
                          - velocity[..., 2] * energy_gradient[..., 2] - energy * grad[..., 2, 2])
    results = {"chi": chi, "product_defect": np.stack(product_defect, axis=-1)}
    for label, K in (("same", H), ("matched", matched_kernel(H))):
        state = _filtered_state(velocity, H, K)
        _, tau, _, u_K, structure, B = state
        pi = -np.einsum("...ij,...ij->...", tau, grad_U)
        parts = _increment_transfer(velocity, grad, h, K)
        transfer = np.sum(parts, axis=-1)
        endpoint = (np.sum(velocity * F(nonlinear, K), axis=-1)
                    + np.sum(u_K * nonlinear, axis=-1) - 2 * np.sum(U * n_H, axis=-1)) / 2
        flux_levels = np.stack([_filtered_state(level, H, K)[-1][..., 2] for level in levels])
        div_parts = np.stack((horizontal_derivative(B[..., 0], 0, spacing[0], horizontal),
                              horizontal_derivative(B[..., 1], 1, spacing[1], horizontal),
                              vertical_derivative(flux_levels, dz, vertical) + h * B[..., 2]), axis=-1)
        analytic_parts = _analytic_flux_divergence(velocity, grad, h, H, K, state)
        div = np.sum(div_parts, axis=-1)
        div_analytic = np.sum(analytic_parts, axis=-1)
        chiq = (F(2 * energy * chi, K) - 2 * np.sum(velocity * F(velocity * chi[..., None], K), axis=-1)
                + 2 * energy * F(chi, K))
        correction = (-(chiq + chi * structure) / 4 + (F(energy * chi, K) + energy * chi) / 2
                      + np.sum(U**2, axis=-1) / 2 * chi_H - np.sum(U * uchi_H, axis=-1))
        residual = transfer - pi - div - endpoint - correction
        analytic_residual = transfer - pi - div_analytic - endpoint - correction
        results[label] = {"transfer": transfer, "horizontal_transfer": parts[..., 0] + parts[..., 1],
                          "vertical_transfer": parts[..., 2], "les": pi, "flux_divergence": div,
                          "endpoint": endpoint, "continuity_correction": correction,
                          "residual": residual, "analytic_residual": analytic_residual,
                          "flux_product_defect": div - div_analytic,
                          "flux_product_defect_xyz": div_parts - analytic_parts}
        for origin in ((0, 0), (velocity.shape[0] // 2, velocity.shape[1] // 2)):
            direct = increment_moments(velocity, grad, origin, K, density_log_gradient=h)
            if not np.isclose(direct["transfer"], transfer[origin], rtol=1e-8, atol=1e-12):
                raise ArithmeticError(f"{label} direct and expanded increments disagree at {origin}")
    return results


def _time_dimension(data, variable, spatial_dimensions):
    remaining = set(data[variable].dims) - set(spatial_dimensions)
    if len(remaining) != 1:
        raise ValueError(f"{variable} must have one time dimension")
    time_dim = remaining.pop()
    if time_dim not in data.coords:
        raise ValueError(f"{variable} lacks a time coordinate")
    return time_dim


def load_monc_staggered(velocity_file, reference_file, time, height):
    with xr.open_dataset(velocity_file, decode_timedelta=False) as data, \
            xr.open_dataset(reference_file, decode_timedelta=False) as reference:
        time_dim = _time_dimension(data, "u", ("x", "y", "zn"))
        if any(_time_dimension(data, name, dims) != time_dim for name, dims in (
            ("v", ("x", "y", "zn")), ("w", ("x", "y", "z")),
        )):
            raise ValueError("velocity fields must share a time dimension")
        reference_time_dim = _time_dimension(reference, "rho", ("z",))
        if _time_dimension(reference, "rhon", ("zn",)) != reference_time_dim:
            raise ValueError("reference densities must share a time dimension")
        zn = np.asarray(data.zn.values, dtype=float)
        center = int(np.argmin(np.abs(zn - height)))
        if center < 3 or center + 3 >= len(zn):
            raise ValueError("seven scalar levels are required around the selected height")
        heights = zn[center - 3:center + 4]
        if not np.allclose(np.diff(heights), heights[1] - heights[0]):
            raise ValueError("vertical stencils require uniform scalar levels")
        z = np.asarray(data.z.values, dtype=float)
        lower = np.searchsorted(z, heights, side="right") - 1
        if np.any(lower < 0) or np.any(lower + 1 >= len(z)):
            raise ValueError("w interpolation requires surrounding w levels")
        if not np.allclose(heights, (z[lower] + z[lower + 1]) / 2):
            raise ValueError("expected scalar levels midway between w levels")
        options = {k.decode().strip(): v.decode().strip() for k, v in data.options_database.values}
        spacing = float(options["dxx"]), float(options["dyy"])
        frame = data.sel({time_dim: time})
        ref = reference.sel({reference_time_dim: time})
        u = np.asarray(frame.u.sel(zn=heights).transpose("zn", "x", "y").values, dtype=float)
        v = np.asarray(frame.v.sel(zn=heights).transpose("zn", "x", "y").values, dtype=float)
        w_native = np.asarray(
            frame.w.sel(z=z[lower[0]:lower[-1] + 2]).transpose("z", "x", "y").values, dtype=float
        )
        rho_z = np.asarray(ref.rho.sel(z=z[lower[0]:lower[-1] + 2]).values, dtype=float)
        rho = np.asarray(ref.rhon.sel(zn=heights).values, dtype=float)
        if w_native.shape[0] != 8 or rho_z.shape != (8,) or np.any(rho <= 0) or np.any(rho_z <= 0):
            raise ValueError("invalid staggered fields or reference density")
        native_chi = _native_continuity(u, v, w_native, rho_z, rho, spacing, np.diff(z[lower[0]:lower[-1] + 2]))
    if not all(np.all(np.isfinite(a)) for a in (u, v, w_native, rho, rho_z, native_chi)):
        raise ValueError("MONC fields must be finite")
    return u, v, w_native, rho, rho_z, heights, spacing, native_chi


def load_monc(velocity_file, reference_file, time, height):
    u, v, w_native, rho, _, heights, spacing, native_chi = load_monc_staggered(
        velocity_file, reference_file, time, height
    )
    w = (w_native[:-1] + w_native[1:]) / 2
    return u, v, w, rho, heights, spacing, native_chi


def _rms(values):
    return float(np.sqrt(np.mean(np.asarray(values)**2)))


def _project_result(result, shape):
    projected = {}
    for key, value in result.items():
        if isinstance(value, dict):
            projected[key] = {name: resize_horizontal(field, shape) for name, field in value.items()}
        else:
            projected[key] = resize_horizontal(value, shape)
    return projected


def _summarize(result, reference):
    summary = {
        "continuity_rms_per_s": _rms(result["chi"]),
        "continuity_change_rms_per_s": _rms(result["chi"] - reference["chi"]),
        "energy_product_defect_rms_xyz": [_rms(result["product_defect"][..., j]) for j in range(3)],
    }
    for label in ("same", "matched"):
        fields = result[label]
        summary[label] = {f"{key}_rms": _rms(field) for key, field in fields.items() if field.ndim == 2}
        summary[label]["flux_product_defect_rms_xyz"] = [
            _rms(fields["flux_product_defect_xyz"][..., j]) for j in range(3)
        ]
        summary[label]["transfer_change_rms"] = _rms(fields["transfer"] - reference[label]["transfer"])
        summary[label]["les_change_rms"] = _rms(fields["les"] - reference[label]["les"])
        summary[label]["analytic_residual_max_abs"] = float(np.max(np.abs(fields["analytic_residual"])))
        summary[label]["sample_points"] = [
            {"index": list(idx), **{key: float(field[idx]) for key, field in fields.items() if field.ndim == 2}}
            for idx in ((0, 0), (fields["transfer"].shape[0] // 2, fields["transfer"].shape[1] // 2))
        ]
    return summary


def compare(velocity_file, reference_file, time, height, support_radius):
    u, v, w, rho, heights, spacing, native_chi = load_monc(velocity_file, reference_file, time, height)
    shape = u.shape[1:]
    dz = float(heights[1] - heights[0])
    H = remove_nyquist(mollifier_kernel(shape, spacing, support_radius))
    average = np.stack([collocate(u[i], v[i], w[i], "average") for i in range(7)])
    fourier = np.stack([collocate(u[i], v[i], w[i], "fourier") for i in range(7)])
    variants = [
        ("baseline", average, "spectral", 3),
        ("fourier_collocation", fourier, "spectral", 3),
        ("centered_horizontal", average, "centered", 3),
        ("vertical_5point", average, "spectral", 5),
        ("vertical_7point", average, "spectral", 7),
    ]
    fields = {}
    for name, levels, horizontal, vertical in variants:
        print(f"Evaluating {name}", flush=True)
        fields[name] = _project_result(
            evaluate(levels, rho, dz, spacing, H, horizontal=horizontal, vertical=vertical), shape,
        )
    pad_shape = tuple(3 * n for n in shape)
    levels_pad = np.stack([resize_horizontal(level, pad_shape) for level in average])
    H_pad = resize_horizontal(H, pad_shape) * (np.prod(shape) / np.prod(pad_shape))
    for name, width in (("padded_products", 3), ("padded_5point", 5), ("padded_7point", 7)):
        print(f"Evaluating {name}", flush=True)
        padded = evaluate(levels_pad, rho, dz, tuple(d / 3 for d in spacing), H_pad, vertical=width)
        fields[name] = _project_result(padded, shape)
    padded_filter = resize_horizontal(filter_horizontal(levels_pad[3], H_pad), shape)
    baseline_filter = remove_nyquist(filter_horizontal(average[3], H))
    filter_difference = float(np.max(np.abs(padded_filter - baseline_filter)))
    if filter_difference > 1e-10:
        raise ArithmeticError(f"padding changed the retained H response by {filter_difference:g}")
    baseline = fields["baseline"]
    summary = {
        "velocity_file": str(velocity_file), "reference_file": str(reference_file),
        "time_s": float(time), "height_m": float(heights[3]), "levels_m": heights.tolist(),
        "spacing_m": list(spacing), "shape": list(shape), "H_support_radius_m": float(support_radius),
        "rho_kg_m3": float(rho[3]), "native_continuity_rms_per_s": _rms(native_chi[3]),
        "native_retained_continuity_rms_per_s": _rms(remove_nyquist(native_chi[3])),
        "padded_filter_response_max_difference_m_per_s": filter_difference,
        "comparison": "All fields and results are projected to the original grid, excluding Nyquist modes. "
                      "The 3x calculation interpolates the same represented velocity and discrete H kernel; "
                      "the padded kernel is its trigonometric interpolant, not a resampled compact mollifier. "
                      "Analytic flux differentiation uses the product rule and is an algebraic consistency "
                      "check, not independent evidence of physical derivative accuracy.",
        "variants": {name: _summarize(result, baseline) for name, result in fields.items()},
    }
    return summary, fields, remove_nyquist(native_chi[3])


def _save_plots(summary, fields, native, output):
    names = list(fields)
    labels = ["Face\naverage", "Fourier\nshift", "Centered\nhorizontal", "5-point\nvertical",
              "7-point\nvertical", "3× pad\n3-point z", "3× pad\n5-point z", "3× pad\n7-point z"]
    base = fields["baseline"]
    shape = summary["shape"]
    spacing = summary["spacing_m"]
    extent = (0, shape[1] * spacing[1] / 1000, 0, shape[0] * spacing[0] / 1000)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True, layout="constrained")
    maps = [native, base["chi"], fields["fourier_collocation"]["chi"],
            fields["fourier_collocation"]["chi"] - base["chi"]]
    titles = ["Native C-grid divergence", "Face-average collocation",
              "Fourier-shift collocation", "Fourier minus face average"]
    limit = max(np.max(np.abs(value)) for value in maps[1:])
    for index, (ax, value, title) in enumerate(zip(axes.flat, maps, titles)):
        image = ax.imshow(value, origin="lower", extent=extent, cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set_title(f"{title}\nRMS {_rms(value):.2e} s$^{{-1}}$")
        if index >= 2:
            ax.set_xlabel("y (km)")
        if index % 2 == 0:
            ax.set_ylabel("x (km)")
    fig.colorbar(image, ax=axes, label=r"$\nabla\cdot(\rho_0 u)/\rho_0$ (s$^{-1}$)", shrink=0.85)
    fig.suptitle("MONC 980 m: continuity on a common scalar level", fontsize=13)
    fig.savefig(output / "continuity_maps.png", dpi=180, bbox_inches="tight")
    fig.savefig(output / "continuity_maps.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    metrics = [
        ("continuity_rms_per_s", r"Continuity RMS (s$^{-1}$)"),
        ("corrected", r"Corrected residual RMS (m$^2$ s$^{-3}$)"),
        ("transfer_rms", r"Increment transfer RMS (m$^2$ s$^{-3}$)"),
        ("les_rms", r"LES transfer RMS (m$^2$ s$^{-3}$)"),
    ]
    for ax, (metric, ylabel) in zip(axes.flat, metrics):
        if metric == "continuity_rms_per_s":
            ax.bar(np.arange(len(names)), [summary["variants"][name][metric] for name in names])
            ax.axhline(summary["native_continuity_rms_per_s"], color="black", ls=":", lw=1,
                       label="native C-grid")
            ax.legend(fontsize=8)
            ax.set_yscale("log")
        else:
            key = "residual_rms" if metric == "corrected" else metric
            x = np.arange(len(names))
            for offset, label in ((-0.18, "same"), (0.18, "matched")):
                ax.bar(x + offset, [summary["variants"][name][label][key] for name in names],
                       width=0.36, label=label)
            ax.legend(fontsize=8)
            ax.set_ylim(bottom=0)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
        ax.set_xticks(np.arange(len(names)), labels, fontsize=8)
    fig.suptitle("MONC 980 m: one-factor diagnostic comparisons\n"
                 "3× case projected to the same retained modes", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output / "comparison_metrics.png", dpi=180)
    fig.savefig(output / "comparison_metrics.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, label in zip(axes, ("same", "matched")):
        x = np.arange(len(names))
        for j, (component, color) in enumerate((("x", "tab:blue"), ("y", "tab:orange"), ("z", "tab:green"))):
            ax.bar(x + (j - 1) * 0.25,
                   [summary["variants"][name][label]["flux_product_defect_rms_xyz"][j] for name in names],
                   width=0.25, color=color, label=component)
        ax.set_xticks(x, labels, fontsize=8)
        ax.set_title(f"{label.capitalize()} filter")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(title="Direction")
    axes[0].set_ylabel(r"Flux product-rule defect RMS (m$^2$ s$^{-3}$)")
    fig.suptitle("Derivative-of-flux minus product-rule flux derivative\n"
                 "Directional RMS values can be correlated", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(output / "flux_product_defect.png", dpi=180)
    fig.savefig(output / "flux_product_defect.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 8), sharex=True, sharey=True, layout="constrained")
    matched = base["matched"]
    quantities = (("transfer", r"$D_G^\rho$"), ("les", r"$\Pi_H$"),
                  ("flux_divergence", r"$\nabla_\rho\cdot B_G$"), ("endpoint", "Endpoint term"),
                  ("continuity_correction", r"Continuity correction $R_\chi$"),
                  ("residual", "Continuity-corrected residual"))
    for index, (ax, (key, title)) in enumerate(zip(axes.flat, quantities)):
        value = matched[key]
        limit = np.max(np.abs(value))
        image = ax.imshow(value, origin="lower", extent=extent, cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set_title(f"{title}\nRMS {_rms(value):.2e}")
        if index >= 3:
            ax.set_xlabel("y (km)")
        if index % 3 == 0:
            ax.set_ylabel("x (km)")
        fig.colorbar(image, ax=ax, shrink=0.85, label=r"m$^2$ s$^{-3}$")
    fig.suptitle("Matched identity terms, original-grid products\n"
                 "Each panel has its own colour scale", fontsize=13)
    fig.savefig(output / "matched_identity_terms.png", dpi=180)
    fig.savefig(output / "matched_identity_terms.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True)
    residuals = [base["matched"]["residual"], fields["padded_products"]["matched"]["residual"]]
    limit = max(np.max(np.abs(value)) for value in residuals)
    for ax, value, title in zip(axes, residuals, ("Original-grid products", "3× padded products")):
        image = ax.imshow(value, origin="lower", extent=extent, cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set_title(f"{title}\nRMS {_rms(value):.2e}")
        ax.set_xlabel("y (km)")
        ax.set_ylabel("x (km)")
    fig.colorbar(image, ax=axes, label=r"Corrected residual (m$^2$ s$^{-3}$)", shrink=0.9)
    fig.suptitle("Matched identity residual on common retained modes")
    fig.savefig(output / "matched_residual_maps.png", dpi=180, bbox_inches="tight")
    fig.savefig(output / "matched_residual_maps.pdf", bbox_inches="tight")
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
    summary, fields, native = compare(args.velocity_file, args.reference_file, args.time,
                                      args.height, args.support_radius)
    args.output_dir.mkdir(parents=True)
    with (args.output_dir / "results.json").open("x") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    _save_plots(summary, fields, native, args.output_dir)
    print(f"Wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()

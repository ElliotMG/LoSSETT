"""Sample Cartesian matched-filter identities on a MONC C-grid snapshot."""

import argparse
import json
from pathlib import Path

import numpy as np
import xarray as xr

from lossett.calc.cartesian_filter import filter_horizontal, increment_moments, matched_kernel, mollifier_kernel


def _horizontal_derivative(values, axis, spacing):
    n = values.shape[axis]
    wave = 2 * np.pi * np.fft.fftfreq(n, d=spacing)
    if n % 2 == 0:
        wave[n // 2] = 0.
    shape = [1] * values.ndim
    shape[axis] = n
    return np.fft.ifft(1j * wave.reshape(shape) * np.fft.fft(values, axis=axis), axis=axis).real


def _collocate_horizontal(u, v, w):
    """Interpolate MONC u and v faces to the w-grid horizontal locations."""
    return np.stack(((u + np.roll(u, 1, axis=1)) / 2,
                     (v + np.roll(v, 1, axis=2)) / 2, w), axis=-1)


def _filter_levels(values, kernel):
    return np.stack([filter_horizontal(level, kernel) for level in values])


def _native_continuity(u, v, w, rho_z, rho_zn, spacing, dz):
    """Finite-volume mass divergence at MONC scalar points between w levels."""
    dx, dy = spacing
    horizontal = (u - np.roll(u, 1, axis=1)) / dx + (v - np.roll(v, 1, axis=2)) / dy
    mass_w = rho_z[:, None, None] * w
    return horizontal + np.diff(mass_w, axis=0) / (dz[:, None, None] * rho_zn[:, None, None])


def run(velocity_file, reference_file, time, height, support_radius):
    with xr.open_dataset(velocity_file, decode_timedelta=False) as data, \
            xr.open_dataset(reference_file, decode_timedelta=False) as reference:
        time_dim = "time_series_10_60"
        times = np.asarray(data[time_dim].values)
        matches = np.flatnonzero(np.isclose(times, time, rtol=0, atol=1e-8))
        if matches.size != 1:
            raise ValueError(f"requested time {time:g} must occur exactly once")
        time_index = int(matches[0])
        if not np.any(np.isclose(reference[time_dim].values, time, rtol=0, atol=1e-8)):
            raise ValueError("reference file lacks the requested time")
        z = np.asarray(data.z.values, dtype=float)
        center = int(np.argmin(np.abs(z - height)))
        if center < 2 or center + 2 >= len(z):
            raise ValueError("the selected level requires two neighboring z levels on each side")
        heights = z[center - 2:center + 3]
        zn = np.asarray(data.zn.values, dtype=float)
        if heights[0] < zn[0] or heights[-1] > zn[-1]:
            raise ValueError("velocity interpolation would extrapolate outside the zn grid")
        options = {key.decode().strip(): value.decode().strip() for key, value in data.options_database.values}
        spacing = float(options["dxx"]), float(options["dyy"])
        z_slice = slice(heights[0], heights[-1])
        zn_slice = slice(heights[0] - (zn[1] - zn[0]), heights[-1] + (zn[1] - zn[0]))
        u = data.u.isel({time_dim: time_index}).sel(zn=zn_slice).interp(zn=heights).transpose("zn", "x", "y").values
        v = data.v.isel({time_dim: time_index}).sel(zn=zn_slice).interp(zn=heights).transpose("zn", "x", "y").values
        w = data.w.isel({time_dim: time_index}).sel(z=z_slice).transpose("z", "x", "y").values
        rho = reference.rho.sel({time_dim: time, "z": heights}).values
        native_heights = (heights[1:3] + heights[2:4]) / 2
        if not all(np.any(np.isclose(zn, level, rtol=0, atol=1e-8)) for level in native_heights):
            raise ValueError("the z and zn levels do not form the expected MONC staggered grid")
        u_native = data.u.isel({time_dim: time_index}).sel(zn=native_heights).transpose("zn", "x", "y").values
        v_native = data.v.isel({time_dim: time_index}).sel(zn=native_heights).transpose("zn", "x", "y").values
        rho_native = reference.rhon.sel({time_dim: time, "zn": native_heights}).values
    if w.shape[0] != 5 or rho.shape != (5,) or np.any(rho <= 0):
        raise ValueError("expected five heights with positive reference density")
    velocity = _collocate_horizontal(u, v, w)
    if not np.all(np.isfinite(velocity)) or not np.all(np.isfinite(rho)):
        raise ValueError("MONC velocities and reference density must be finite")
    if not np.all(np.isfinite(rho_native)) or np.any(rho_native <= 0):
        raise ValueError("native reference density must be positive and finite")
    native_chi = _native_continuity(u_native, v_native, w[1:4], rho[1:4], rho_native,
                                    spacing, np.diff(heights[1:4]))
    nx, ny = velocity.shape[1:3]
    H = mollifier_kernel((nx, ny), spacing, support_radius)
    G = matched_kernel(H)
    grad = np.empty(velocity.shape + (3,))
    grad[..., 0] = _horizontal_derivative(velocity, 1, spacing[0])
    grad[..., 1] = _horizontal_derivative(velocity, 2, spacing[1])
    grad[..., 2] = np.gradient(velocity, heights, axis=0, edge_order=2)
    h = np.gradient(np.log(rho), heights, edge_order=2)
    chi = np.trace(grad, axis1=-2, axis2=-1) + h[:, None, None] * velocity[..., 2]
    nonlinear = np.einsum("...ij,...j->...i", grad, velocity)
    energy = np.sum(velocity**2, axis=-1) / 2
    energy_gradient = np.einsum("...i,...ij->...j", velocity, grad)
    energy_flux = energy[..., None] * velocity
    product_defect = np.stack((
        _horizontal_derivative(energy_flux[..., 0], 1, spacing[0])
        - velocity[..., 0] * energy_gradient[..., 0] - energy * grad[..., 0, 0],
        _horizontal_derivative(energy_flux[..., 1], 2, spacing[1])
        - velocity[..., 1] * energy_gradient[..., 1] - energy * grad[..., 1, 1],
        np.gradient(energy_flux[..., 2], heights, axis=0, edge_order=2)
        - velocity[..., 2] * energy_gradient[..., 2] - energy * grad[..., 2, 2],
    ), axis=-1)
    U = _filter_levels(velocity, H)
    tau = (_filter_levels(velocity[..., :, None] * velocity[..., None, :], H)
           - U[..., :, None] * U[..., None, :])
    grad_U = _filter_levels(grad, H)
    pi = -np.einsum("...ij,...ij->...", tau, grad_U)
    n_H = _filter_levels(nonlinear, H)
    A = np.sum(U**2, axis=-1)[..., None] * U / 2 + np.einsum("...ij,...j->...i", tau, U)
    origins = [(0, 0), (nx // 2, ny // 2)]
    results = []
    for label, K in (("same", H), ("matched", G)):
        u_K = _filter_levels(velocity, K)
        n_K = _filter_levels(nonlinear, K)
        structure = _filter_levels(2 * energy, K) - 2 * np.sum(velocity * u_K, axis=-1) + 2 * energy
        B = A - (_filter_levels(energy[..., None] * velocity, K) + energy[..., None] * velocity) / 2
        B += velocity * structure[..., None] / 4
        div_B = (_horizontal_derivative(B[..., 0], 1, spacing[0])
                 + _horizontal_derivative(B[..., 1], 2, spacing[1])
                 + np.gradient(B[..., 2], heights, axis=0, edge_order=2) + h[:, None, None] * B[..., 2])
        endpoint = (np.sum(velocity * n_K, axis=-1) + np.sum(u_K * nonlinear, axis=-1)
                    - 2 * np.sum(U * n_H, axis=-1)) / 2
        filtered_e_chi = _filter_levels(energy * chi, K)
        filtered_chi_H = _filter_levels(chi, H)
        filtered_u_chi_H = _filter_levels(velocity * chi[..., None], H)
        for origin in origins:
            ix, iy = origin
            idx = (2, ix, iy)
            delta = np.roll(velocity[2], (-ix, -iy), axis=(0, 1)) - velocity[idx]
            q = np.sum(delta**2, axis=-1)
            target_chi = np.roll(chi[2], (-ix, -iy), axis=(0, 1))
            correction = -(np.sum(K * target_chi * q) + chi[idx] * structure[idx]) / 4
            correction += (filtered_e_chi[idx] + energy[idx] * chi[idx]) / 2
            correction += np.sum(U[idx]**2) / 2 * filtered_chi_H[idx]
            correction -= np.dot(U[idx], filtered_u_chi_H[idx])
            moments = increment_moments(velocity[2], grad[2], origin, K, density_log_gradient=h[2])
            residual = moments["transfer"] - pi[idx] - div_B[idx] - endpoint[idx]
            results.append({
                "filter": label, "origin": list(origin), "increment_transfer": float(moments["transfer"]),
                "horizontal_transfer": float(moments["horizontal"]), "vertical_transfer": float(moments["vertical"]),
                "les_transfer": float(pi[idx]), "flux_divergence": float(div_B[idx]),
                "endpoint": float(endpoint[idx]), "residual": float(residual),
                "continuity_correction": float(correction), "corrected_residual": float(residual - correction),
                "continuity_per_s": float(chi[idx]),
                "energy_flux_product_rule_defect": float(np.sum(product_defect[idx])),
                "energy_flux_product_rule_defect_xyz": product_defect[idx].tolist(),
            })
    matching = _filter_levels(_filter_levels(velocity, H), H) - _filter_levels(velocity, G)
    return {
        "velocity_file": str(velocity_file), "reference_file": str(reference_file),
        "time_s": float(time), "height_m": float(heights[2]), "neighbor_heights_m": heights.tolist(),
        "shape": [nx, ny], "spacing_m": list(spacing), "H_support_radius_m": float(support_radius),
        "rho_kg_m3": float(rho[2]), "density_log_gradient_per_m": float(h[2]),
        "continuity_rms_per_s": float(np.sqrt(np.mean(chi[2]**2))),
        "native_continuity_heights_m": native_heights.tolist(),
        "native_continuity_rms_per_s": np.sqrt(np.mean(native_chi**2, axis=(1, 2))).tolist(),
        "energy_flux_product_rule_defect_rms": float(np.sqrt(np.mean(np.sum(product_defect[2], axis=-1)**2))),
        "energy_flux_product_rule_defect_rms_xyz": np.sqrt(np.mean(product_defect[2]**2, axis=(0, 1))).tolist(),
        "matching_max_abs_m_per_s": float(np.max(np.abs(matching[2]))),
        "method": "Periodic MONC C-grid u/v face averages to w horizontal points, linear vertical "
                  "interpolation to z; spectral horizontal and three-point vertical derivatives. "
                  "Two sampled origins; no claim of native discrete continuity or global convergence.",
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--velocity-file", required=True, type=Path)
    parser.add_argument("--reference-file", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--time", type=float, default=21600.)
    parser.add_argument("--height", type=float, default=1000.)
    parser.add_argument("--support-radius", type=float, default=800.)
    args = parser.parse_args()
    result = run(args.velocity_file, args.reference_file, args.time, args.height, args.support_radius)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

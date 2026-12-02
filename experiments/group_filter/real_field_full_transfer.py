"""Compare the full local increment and LES transfers on real pressure-level data."""

import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import socket
import sys

import numpy as np
import xarray as xr

from lossett.calc.compute_group_increments import _solid_angles
from lossett.calc.group_filter import group_filter_shell
from lossett.calc.group_increments import (
    _transport, group_increment_shell, hydrostatic_radius, latlon_shell_fields, reconstruct_group_vertical,
)
from lossett.filtering.group_kernels import heat_fiber_moments
from real_field_identities import explicit_increment_tendency, full_velocity_gradient
from tools.benchmark_real_fields import heat_time_for_increment_support, standard_atmosphere


def cartesian_jacobian_from_neighbors(latitude, longitude, radius, dlat, dlon,
                                      west, eastward, south, northward, radial_derivative):
    """Reconstruct a Cartesian vector Jacobian from neighboring spherical values."""
    normal = np.array([np.cos(latitude) * np.cos(longitude), np.cos(latitude) * np.sin(longitude),
                       np.sin(latitude)])
    east = np.array([-np.sin(longitude), np.cos(longitude), 0.])
    north = np.array([-np.sin(latitude) * np.cos(longitude), -np.sin(latitude) * np.sin(longitude),
                      np.cos(latitude)])
    return (np.outer((eastward - west) / (2 * dlon * radius * np.cos(latitude)), east)
            + np.outer((northward - south) / (2 * dlat * radius), north)
            + np.outer(radial_derivative, normal))


def compare_at(row, col, latitude, longitude, pressure, radii, density, gravity,
               points, weights, velocity, horizontal_gradient, radial_scalar_gradient, nonlinear, continuity,
               heat_time, normalization, mass_tolerance):
    r"""Evaluate the same- and matched-filter local transfer comparisons independently.

    For \(K=H\) and \(K=G=H*H\), respectively, the continuous anelastic identity is
    \[
    D_K-\Pi_H=\nabla_\rho\cdot
      [A_H-\tfrac12(F_K(eu)+eu)+\tfrac14uS_K]
      +\tfrac12[u\cdot F_K n+(F_Ku)\cdot n-2(F_Hu)\cdot(F_Hn)].
    \]
    \(D_K\) is computed from group increments and vertical reconstruction;
    \(\Pi_H=-\tau_H:\nabla F_Hu\) is computed independently. The final
    endpoint expression is not assumed to be a divergence when \(K=H\).
    """
    nlat, nlon = points.shape[:2]
    if not 0 < row < nlat - 1:
        raise ValueError("the origin must have non-polar latitude neighbors")
    if normalization not in ("none", "row"):
        raise ValueError("unknown normalization")
    targets, area = points.reshape(-1, 3), weights.ravel()
    empty = np.zeros((len(targets), 3, 3))

    @lru_cache(maxsize=None)
    def state(level, i, j):
        j %= nlon
        x, u = points[i, j], velocity[level, i, j]
        v = velocity[level].reshape(-1, 3)
        n = nonlinear[level].reshape(-1, 3)
        grad = horizontal_gradient[level].reshape(-1, 3, 3)
        gradw = radial_scalar_gradient[level].reshape(-1, 3)
        energy_velocity = np.sum(v * v, axis=1)[:, None] * v / 2
        tensors = v[:, :, None] * v[:, None, :]

        def filt(values, filter_time, tensor=empty):
            return group_filter_shell(
                x, targets, values, tensor, area, heat_time=filter_time,
                quadrature_tolerance=mass_tolerance, normalization=normalization,
            )

        les = filt(v, heat_time, tensors)
        hn = filt(n, heat_time)["vector"]
        U = les["vector"]
        stress = les["tensor"] - np.outer(U, U)
        A = (U @ U / 2) * U + stress @ U
        variants = {}
        for label, filter_time in (("same", heat_time), ("matched", 2 * heat_time)):
            inc = group_increment_shell(
                x, u, targets, v, grad, gradw, area, radius=radii[level],
                heat_time=filter_time / 2, normalization=normalization,
            )
            if abs(inc["kernel_mass"] - 1) > mass_tolerance:
                raise ValueError(f"{label} increment kernel mass exceeds tolerance: {inc['kernel_mass']:.8g}")
            ku = les["vector"] if label == "same" else filt(v, filter_time)["vector"]
            kn = hn if label == "same" else filt(n, filter_time)["vector"]
            keu = filt(energy_velocity, filter_time)["vector"]
            energy = u @ u / 2
            energy_flux = (keu + energy * u) / 2
            structure_flux = u * inc["structure"] / 4
            B = A - energy_flux + structure_flux
            variants[label] = {
                "inc": inc, "ku": ku, "kn": kn, "B": B,
                "energy_flux": energy_flux, "structure_flux": structure_flux,
            }
        return {"U": U, "stress": stress, "hn": hn, "A": A,
                "H_mass": les["kernel_mass"], "variants": variants}

    center = state(1, row, col)
    west, eastward = state(1, row, col - 1), state(1, row, col + 1)
    south, northward = state(1, row - 1, col), state(1, row + 1, col)
    levels = [state(level, row, col) for level in range(3)]
    dlat, dlon = latitude[1] - latitude[0], longitude[1] - longitude[0]
    if np.cos(latitude[row]) <= 0:
        raise ValueError("origin cannot be at a pole")
    factor = -density[1] * gravity

    def jacobian(key, label=None):
        def value(item):
            return item[key] if label is None else item["variants"][label][key]
        radial = np.gradient(np.stack([value(item) for item in levels]), pressure, axis=0, edge_order=2)[1] * factor
        return cartesian_jacobian_from_neighbors(
            latitude[row], longitude[col], radii[1], dlat, dlon,
            value(west), value(eastward), value(south), value(northward), radial,
        )

    J = jacobian("U")
    pi = -np.sum(center["stress"] * J)
    u, n, origin = velocity[1, row, col], nonlinear[1, row, col], points[row, col]
    density_gradient = np.gradient(np.log(density), pressure, edge_order=2)[1] * factor
    filtered_continuity = np.trace(J) + density_gradient * (center["U"] @ origin)
    h_scalar_moment = heat_fiber_moments(np.clip(targets @ origin, -1, 1), heat_time)[0]
    h_chi = np.dot(area * h_scalar_moment, continuity[1].ravel())
    if normalization == "row":
        h_chi /= center["H_mass"]
    velocity_chi = velocity[1].reshape(-1, 3) * continuity[1].reshape(-1, 1)
    filtered_velocity_chi = group_filter_shell(
        origin, targets, velocity_chi, empty, area, heat_time=heat_time,
        quadrature_tolerance=mass_tolerance, normalization=normalization,
    )["vector"]
    les_continuity = (center["U"] @ center["U"] / 2) * h_chi - center["U"] @ filtered_velocity_chi

    def weighted_divergence(key, label=None):
        value = center[key] if label is None else center["variants"][label][key]
        return np.trace(jacobian(key, label)) + density_gradient * (value @ origin)

    les_chain_residual = center["U"] @ center["hn"] - pi - weighted_divergence("A")
    result = {}
    for label, filter_time in (("same", heat_time), ("matched", 2 * heat_time)):
        middle = center["variants"][label]
        incs = [item["variants"][label]["inc"] for item in levels]
        vertical = reconstruct_group_vertical(
            pressure, radii, origin, velocity[:, row, col],
            np.array([inc["structure"] for inc in incs]), np.array([inc["vertical_flux"] for inc in incs]),
            np.stack([inc["mixed_moment"] for inc in incs]), coordinate_type="pressure", fluid="anelastic",
            reference_density=density, gravity=gravity,
        )[1]
        transfer = middle["inc"]["horizontal"] + vertical
        divergence = weighted_divergence("B", label)
        endpoint = (u @ middle["kn"] + middle["ku"] @ n - 2 * center["U"] @ center["hn"]) / 2
        mass = middle["inc"]["kernel_mass"]
        g, h, _ = heat_fiber_moments(np.clip(targets @ origin, -1, 1), filter_time)
        uv = velocity[1].reshape(-1, 3)
        nv = nonlinear[1].reshape(-1, 3)
        scalar = np.dot(area * g, np.sum(uv * nv, axis=1))
        if normalization == "row":
            scalar /= mass
            origin_mass = 1.
        else:
            origin_mass = mass
        X = (middle["ku"] @ n + u @ middle["kn"] - scalar - origin_mass * (u @ n)) / 2
        explicit = explicit_increment_tendency(origin, targets, uv, nv, area, u, n, filter_time)
        if normalization == "row":
            explicit /= mass
        cross = (u @ middle["kn"] + middle["ku"] @ n) / 2
        transport_chain_residual = transfer - X - weighted_divergence("structure_flux", label)
        energy_chain_residual = X - cross + weighted_divergence("energy_flux", label)
        energy_chi = np.sum(uv * uv, axis=1) * continuity[1].ravel() / 2
        filtered_energy_chi = np.dot(area * g, energy_chi)
        if normalization == "row":
            filtered_energy_chi /= mass
        continuity_energy_term = (
            filtered_energy_chi + origin_mass * (u @ u / 2) * continuity[1, row, col]
        ) / 2
        wx = u @ origin
        wy = np.sum(uv * targets, axis=-1)
        vx = u - wx * origin
        vy = uv - wy[:, None] * targets
        transported_vx = _transport(np.broadcast_to(vx, targets.shape), origin, targets)
        q_moment = (g * (np.sum(vy * vy, axis=1) + vx @ vx + (wy - wx)**2)
                    - 2 * h * np.sum(vy * transported_vx, axis=1))
        chi_q = np.dot(area * continuity[1].ravel(), q_moment)
        if normalization == "row":
            chi_q /= mass
        transport_continuity = -(chi_q + continuity[1, row, col] * middle["inc"]["structure"]) / 4
        continuity_correction = transport_continuity + continuity_energy_term + les_continuity
        residual = transfer - pi - divergence - endpoint
        decomposition = transport_chain_residual + energy_chain_residual + les_chain_residual
        if not np.isclose(residual, decomposition, rtol=1e-8, atol=1e-13):
            raise ArithmeticError("transfer residual decomposition is inconsistent")
        result[label] = {
            "increment_transfer": float(transfer), "horizontal_transfer": float(middle["inc"]["horizontal"]),
            "vertical_transfer": float(vertical), "les_transfer": float(pi),
            "flux_divergence": float(divergence), "endpoint_commutator": float(endpoint),
            "left_minus_right": float(residual),
            "transport_chain_residual": float(transport_chain_residual),
            "energy_chain_residual": float(energy_chain_residual),
            "les_chain_residual": float(les_chain_residual),
            "explicit_energy_continuity_term": float(continuity_energy_term),
            "explicit_transport_continuity_term": float(transport_continuity),
            "explicit_les_continuity_term": float(les_continuity),
            "filtered_continuity_commutator_per_s": float(filtered_continuity - h_chi),
            "continuity_correction": float(continuity_correction),
            "continuity_corrected_residual": float(residual - continuity_correction),
            "increment_tendency_expansion": float(X), "increment_tendency_explicit": float(explicit),
            "kernel_mass": float(mass),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--velocity-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--match-mollifier-radius-km", type=float, default=5000.)
    parser.add_argument("--mass-tolerance", type=float, default=0.01)
    parser.add_argument("--latitudes", nargs="+", type=float, default=(0., 45., 80.))
    parser.add_argument("--longitudes", nargs="+", type=float, default=(0., 90., 180., 270.))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not np.isfinite(args.mass_tolerance) or args.mass_tolerance <= 0:
        parser.error("mass tolerance must be positive and finite")
    with xr.open_dataset(args.velocity_file, decode_timedelta=False) as source:
        field = source.isel(time=0).sel(pressure=[150., 200., 250.]).load()
    pressure = np.asarray(field.pressure.values, dtype=float) * 100
    density, height, gravity = standard_atmosphere(pressure)
    radii = hydrostatic_radius(pressure, density, gravity, 6371000. + height[0])
    latitude, longitude = np.deg2rad(field.latitude.values), np.deg2rad(field.longitude.values)
    weights = _solid_angles(latitude, longitude)
    arrays = [np.asarray(field[name].transpose("pressure", "latitude", "longitude"), dtype=np.float64)
              for name in ("u", "v", "w")]
    shell = [latlon_shell_fields(latitude, longitude, *(array[level] for array in arrays), radius=radii[level])
             for level in range(3)]
    points = shell[0][0]
    velocity = np.stack([entry[1] for entry in shell])
    horizontal_gradient = np.stack([entry[2] for entry in shell])
    radial_scalar_gradient = np.stack([entry[3] for entry in shell])
    radial_derivative = np.gradient(velocity, pressure, axis=0, edge_order=2) * (
        -density * gravity)[:, None, None, None]
    jacobians = np.stack([
        full_velocity_gradient(points, velocity[i], horizontal_gradient[i], radial_scalar_gradient[i],
                               radial_derivative[i], radii[i]) for i in range(3)
    ])
    nonlinear = np.einsum("...ij,...j->...i", jacobians, velocity)
    density_gradient = np.gradient(np.log(density), pressure, edge_order=2) * (-density * gravity)
    continuity = np.trace(jacobians, axis1=-2, axis2=-1) + density_gradient[:, None, None] * arrays[2]
    time, response = heat_time_for_increment_support(args.match_mollifier_radius_km * 1000, radii[1])
    results = []
    selected = set()
    for requested_latitude in args.latitudes:
        row = int(np.argmin(np.abs(latitude - np.deg2rad(requested_latitude))))
        for requested_longitude in args.longitudes:
            col = int(np.argmin(np.abs(np.angle(np.exp(1j * (longitude - np.deg2rad(requested_longitude)))))))
            if (row, col) in selected:
                raise ValueError("requested origins map to duplicate grid points")
            selected.add((row, col))
            for normalization in ("none", "row"):
                comparisons = compare_at(
                    row, col, latitude, longitude, pressure, radii, density, gravity, points, weights,
                    velocity, horizontal_gradient, radial_scalar_gradient, nonlinear, continuity, time,
                    normalization, args.mass_tolerance,
                )
                results.append({
                    "latitude_degrees": float(np.rad2deg(latitude[row])),
                    "longitude_degrees": float(np.rad2deg(longitude[col])), "normalization": normalization,
                    "continuity_residual_per_s": float(continuity[1, row, col]), "comparisons": comparisons,
                })
            print(f"Completed origin ({np.rad2deg(latitude[row]):g}, {np.rad2deg(longitude[col]):g})", flush=True)
    report = {
        "host": socket.gethostname(), "job_id": os.environ.get("SLURM_JOB_ID"), "python": sys.executable,
        "velocity_file": str(args.velocity_file), "grid_shape": list(points.shape[:2]),
        "pressure_hPa": (pressure / 100).tolist(), "reference_density_kg_m3": density.tolist(),
        "reference_radius_m": radii.tolist(), "gravity_m_s2": gravity,
        "reference": "US Standard Atmosphere geopotential height; hydrostatic trapezoidal integration",
        "heat_time_H": time, "mollifier_radius_km_matched_at_degree_one": args.match_mollifier_radius_km,
        "mollifier_degree_one_response": response, "mass_tolerance": args.mass_tolerance,
        "continuity_rms_per_s": np.sqrt(np.einsum("ij,kij->k", weights, continuity**2) / (4 * np.pi)).tolist(),
        "caveats": "Heat kernels have global support; mollifier width matches degree one only. "
                   "Three-level pressure differences use reference hydrostatic density. "
                   "The local continuous identity assumes anelastic continuity and commuting central filters; "
                   "residuals also include quadrature, finite differences and independent normalization. "
                   "The endpoint term for the same filter is not asserted to be a divergence. The residual "
                   "decomposition isolates three identity steps, not independent pure error sources. "
                   "The continuity correction follows the continuous normalized-filter identity; "
                   "raw kernel-mass, discrete product-rule and filter-commutation errors remain.",
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()

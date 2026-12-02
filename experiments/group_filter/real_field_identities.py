"""Real-field group-filter increment identity and discrete matching diagnostics.

The increment-tendency expansion does not require anelastic continuity.
The matching experiment measures the discrete difference between G and H(H);
it is not a test of the full LES transfer identity.
"""

import argparse
import json
import os
from pathlib import Path
import socket
import sys

import numpy as np
import xarray as xr

from lossett.calc.compute_group_increments import _solid_angles
from lossett.calc.group_filter import group_filter_shell
from lossett.calc.group_increments import _transport, hydrostatic_radius, latlon_shell_fields
from lossett.filtering.group_kernels import _heat_weight, heat_fiber_moments
from tools.benchmark_real_fields import heat_time_for_increment_support, standard_atmosphere


def full_velocity_gradient(normal, velocity, horizontal_gradient, radial_scalar_gradient, radial_derivative, radius):
    """Reconstruct the Cartesian Jacobian from spherical horizontal and radial derivatives."""
    projector = np.eye(3) - normal[..., :, None] * normal[..., None, :]
    radial = np.sum(velocity * normal, axis=-1)
    tangential = velocity - radial[..., None] * normal
    return (horizontal_gradient + radial[..., None, None] * projector / radius
            + normal[..., :, None] * (radial_scalar_gradient - tangential / radius)[..., None, :]
            + radial_derivative[..., :, None] * normal[..., None, :])


def explicit_increment_tendency(origin, targets, velocity, nonlinear, weights, ux, nx, time, *, fibers=256):
    r"""Compute \(X=-\frac12\int G(R)\delta_Ru\cdot\delta_Rn\,dR\) by explicit fiber integration."""
    psi = 2 * np.pi * np.arange(fibers) / fibers
    cosine, sine = np.cos(psi), np.sin(psi)
    total = 0.
    for start in range(0, len(targets), 256):
        y = targets[start:start + 256]
        u = _transport(velocity[start:start + 256], y, origin)
        n = _transport(nonlinear[start:start + 256], y, origin)
        mu = np.clip(y @ origin, -1, 1)
        kernel = _heat_weight((1 + mu[:, None]) * (1 + cosine[None, :]) / 2 - 1, time) / (4 * np.pi)

        def rotate(vector):
            radial = np.sum(vector * origin, axis=-1)
            return (cosine[None, :, None] * vector[:, None, :]
                    + sine[None, :, None] * np.cross(origin, vector)[:, None, :]
                    + (1 - cosine)[None, :, None] * radial[:, None, None] * origin)

        du = rotate(u) - ux
        dn = rotate(n) - nx
        integrand = np.mean(kernel * np.sum(du * dn, axis=-1), axis=1)
        total -= 0.5 * np.dot(weights[start:start + 256], integrand)
    return float(total)


def filter_vectors_with_moments(origin, targets, weights, vectors, g, h):
    """Apply raw group vector moments to multiple vector channels."""
    transported = _transport(vectors, targets[:, None, :], origin)
    radial = np.sum(transported * origin, axis=-1)[..., None] * origin
    return (np.einsum("n,nci->ci", weights * h, transported - radial)
            + np.einsum("n,nci->ci", weights * g, radial))


def filter_vector_grid(points, weights, vectors, time):
    """Apply raw H to vector channels, reusing moments across each longitude ring."""
    nlat, nlon = points.shape[:2]
    if points.shape != (nlat, nlon, 3) or weights.shape != (nlat, nlon):
        raise ValueError("points and weights must have matching latitude-longitude shapes")
    if vectors.ndim != 4 or vectors.shape[:2] != (nlat, nlon) or vectors.shape[-1] != 3:
        raise ValueError("vectors must have shape (latitude, longitude, channel, 3)")
    targets = points.reshape(-1, 3)
    values = vectors.reshape(-1, vectors.shape[-2], 3)
    area = weights.ravel()
    result = np.empty_like(vectors, dtype=float)
    mass = np.empty((nlat, nlon))
    for row in range(nlat):
        mu = np.clip(targets @ points[row, 0], -1, 1)
        g, h, _ = heat_fiber_moments(mu, time)
        g, h = g.reshape(nlat, nlon), h.reshape(nlat, nlon)
        for col in range(nlon):
            origin = points[row, col]
            shifted_g = np.roll(g, col, axis=1).ravel()
            shifted_h = np.roll(h, col, axis=1).ravel()
            result[row, col] = filter_vectors_with_moments(
                origin, targets, area, values, shifted_g, shifted_h,
            )
            mass[row, col] = np.sum(area * shifted_g)
        print(f"Filtered H ring {row + 1}/{nlat}", flush=True)
    return result, mass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--velocity-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--match-mollifier-radius-km", type=float, default=4000.)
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
    latitude = np.deg2rad(field.latitude.values)
    longitude = np.deg2rad(field.longitude.values)
    weights = _solid_angles(latitude, longitude)
    arrays = [np.asarray(field[name].transpose("pressure", "latitude", "longitude"), dtype=np.float64)
              for name in ("u", "v", "w")]
    shell = [latlon_shell_fields(latitude, longitude, *(array[level] for array in arrays), radius=radii[level])
             for level in range(3)]
    points = shell[0][0]
    velocities = np.stack([level[1] for level in shell])
    radial_derivative = np.gradient(velocities, pressure, axis=0, edge_order=2) * (
        -density * gravity)[:, None, None, None]
    jacobians = np.stack([
        full_velocity_gradient(points, shell[i][1], shell[i][2], shell[i][3],
                               radial_derivative[i], radii[i]) for i in range(3)
    ])
    nonlinear = np.einsum("...ij,...j->...i", jacobians, velocities)
    density_gradient = np.gradient(np.log(density), pressure, edge_order=2) * (-density * gravity)
    continuity = np.trace(jacobians, axis1=-2, axis2=-1) + density_gradient[:, None, None] * arrays[2]
    time, response = heat_time_for_increment_support(args.match_mollifier_radius_km * 1000, radii[1])
    targets = points.reshape(-1, 3)
    area = weights.ravel()
    empty = np.zeros((len(targets), 3, 3))
    results = []
    selected = []
    for lat in args.latitudes:
        row = int(np.argmin(np.abs(latitude - np.deg2rad(lat))))
        if row in (0, len(latitude) - 1):
            raise ValueError(f"requested latitude {lat:g} selects a polar or endpoint row")
        for lon in args.longitudes:
            col = int(np.argmin(np.abs(np.angle(np.exp(1j * (longitude - np.deg2rad(lon)))))))
            selected.append((row, col))
    if len(set(selected)) != len(selected):
        raise ValueError("requested origins map to duplicate grid points")

    for level in range(3):
        u = velocities[level].reshape(-1, 3)
        n = nonlinear[level].reshape(-1, 3)
        scalar = np.sum(u * n, axis=1)
        for row, col in selected:
            origin, ux, nx = points[row, col], velocities[level, row, col], nonlinear[level, row, col]
            for label, filter_time in (("H", time), ("G", 2 * time)):
                fu = group_filter_shell(origin, targets, u, empty, area, heat_time=filter_time,
                                        quadrature_tolerance=args.mass_tolerance)
                fn = group_filter_shell(origin, targets, n, empty, area, heat_time=filter_time,
                                        quadrature_tolerance=args.mass_tolerance)
                g, _, _ = heat_fiber_moments(np.clip(targets @ origin, -1, 1), filter_time)
                fs = np.dot(area * g, scalar)
                mass = fu["kernel_mass"]
                expansion = 0.5 * (fu["vector"] @ nx + ux @ fn["vector"] - fs - mass * (ux @ nx))
                direct = explicit_increment_tendency(origin, targets, u, n, area, ux, nx, filter_time)
                refined = explicit_increment_tendency(origin, targets, u, n, area, ux, nx, filter_time, fibers=512)
                results.append({
                    "pressure_hPa": float(pressure[level] / 100), "latitude_degrees": float(np.rad2deg(latitude[row])),
                    "longitude_degrees": float(np.rad2deg(longitude[col])), "filter": label,
                    "kernel_mass": float(mass), "direct": direct, "direct_refined": refined,
                    "filtered_expansion": float(expansion),
                    "refined_minus_expansion": float(refined - expansion),
                    "fiber_refinement_difference": float(refined - direct),
                })
        print(f"Completed increment identities at {pressure[level] / 100:g} hPa", flush=True)

    level = 1
    fields = np.stack((velocities[level], nonlinear[level]), axis=-2)
    filtered, masses = filter_vector_grid(points, weights, fields, time)
    if np.max(np.abs(masses - 1)) > args.mass_tolerance:
        raise ValueError(f"H kernel mass exceeds tolerance globally: {np.max(np.abs(masses - 1)):.6g}")
    matching = []
    rms = np.sqrt(np.einsum("ij,ijc->c", weights, np.sum(fields**2, axis=-1)) / (4 * np.pi))
    if np.any(~np.isfinite(rms)) or np.any(rms <= 0):
        raise ValueError("matching input RMS must be positive and finite")
    for row, col in selected:
        origin = points[row, col]
        for normalization in ("none", "row"):
            first = filtered if normalization == "none" else filtered / masses[..., None, None]
            differences = []
            for channel in range(2):
                direct = group_filter_shell(
                    origin, targets, fields[..., channel, :].reshape(-1, 3), empty, area,
                    heat_time=2 * time, quadrature_tolerance=args.mass_tolerance, normalization=normalization,
                )["vector"]
                twice = group_filter_shell(
                    origin, targets, first[..., channel, :].reshape(-1, 3), empty, area,
                    heat_time=time, quadrature_tolerance=args.mass_tolerance, normalization=normalization,
                )["vector"]
                differences.append(float(np.linalg.norm(direct - twice) / rms[channel]))
            matching.append({
                "latitude_degrees": float(np.rad2deg(latitude[row])),
                "longitude_degrees": float(np.rad2deg(longitude[col])), "normalization": normalization,
                "G_minus_H_twice_over_input_rms": differences,
            })
    continuity_rms = np.sqrt(np.einsum("ij,kij->k", weights, continuity**2) / (4 * np.pi))
    report = {
        "host": socket.gethostname(), "job_id": os.environ.get("SLURM_JOB_ID"), "python": sys.executable,
        "velocity_file": str(args.velocity_file), "grid_shape": list(points.shape[:2]),
        "pressure_hPa": (pressure / 100).tolist(), "reference_density_kg_m3": density.tolist(),
        "reference_radius_m": radii.tolist(), "gravity_m_s2": gravity,
        "reference": "US Standard Atmosphere geopotential height; hydrostatic trapezoidal integration",
        "heat_time_H": time, "mollifier_radius_km_matched_at_degree_one": args.match_mollifier_radius_km,
        "mollifier_degree_one_response": response, "mass_tolerance": args.mass_tolerance,
        "continuity_rms_per_s": continuity_rms.tolist(), "matching_input_rms": rms.tolist(),
        "max_H_kernel_mass_error_global": float(np.max(np.abs(masses - 1))),
        "caveats": "Heat kernels have global support; mollifier width matches degree one only. "
                   "Three-level pressure differences use the reference hydrostatic density; endpoint "
                   "derivatives are one-sided. X is nonlinear increment tendency, not full LES transfer. "
                   "H(H) and G use discrete quadrature; no assumed exact matching or anelastic continuity.",
        "increment_tendency": results, "matching": matching,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()

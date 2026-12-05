"""Local matched-filter increment/LES budget and spherical spectral shell work.

The reported residual independently evaluates D_G - Pi_H - div_rho(B) - E - C.
Here B = A_H - (G(e u) + e u)/2 + u S_G/4, with
A_H = |H u|^2 H u/2 + tau_H H u, and
E = (u.G n + G u.n - 2 H u.H n)/2 for n=(u.grad)u.
C contains the three explicit reference-continuity terms.
"""

import ducc0
import numpy as np

from experiments.group_filter.harmonic_derivatives import spectral_shell_fields
from experiments.group_filter.harmonic_increment_filter import _shell_moments, calculate_increment
from experiments.group_filter.harmonic_les_filter import calculate_les
from experiments.group_filter.harmonic_vector_filter import (
    _basis, _filter_spin, _response, _validate_grid, filter_velocity, filter_velocity_product,
)
from lossett.calc.group_increments import full_velocity_gradient


def _dot(a, b):
    return np.sum(a * b, axis=-1)


def _mean(values):
    weights = ducc0.sht.get_gridweights("CC", values.shape[-2])[::-1, None]
    return np.sum(values * weights, axis=(-2, -1)) / (4 * np.pi * values.shape[-1])


def degree_work(lat, lon, velocity, nonlinear, lmax):
    """Return -Re(u_l* n_l)/(4 pi), with n=(u.grad)u."""
    theta, east, normal = _basis(lat, lon)
    options = dict(geometry="CC", nthreads=1, phi0=float(lon[0]))

    def coefficients(vector, degree):
        tangent = np.stack((_dot(vector, theta), _dot(vector, east)))
        radial = _dot(vector, normal)[None]
        return (ducc0.sht.analysis_2d(map=tangent[:, ::-1], spin=1, lmax=degree, **options),
                ducc0.sht.analysis_2d(map=radial[:, ::-1], spin=0, lmax=degree, **options))

    ut, ur = coefficients(velocity, lmax)
    nt, nr = coefficients(nonlinear, 2 * lmax)
    work = np.zeros(lmax + 1)
    for m in range(lmax + 1):
        degrees = np.arange(m, lmax + 1)
        i = m * (2 * lmax + 1 - m) // 2 + degrees
        j = m * (4 * lmax + 1 - m) // 2 + degrees
        product = np.sum(ut[:, i].conj() * nt[:, j], axis=0) + ur[0, i].conj() * nr[0, j]
        work[degrees] -= (1 if m == 0 else 2) * product.real / (4 * np.pi)
    return work


def calculate_budget(lat, lon, radii, pressure, density, gravity, eastward, northward, radial,
                     scale, *, lmax):
    """Evaluate the continuous matched identity with an explicit discrete residual.

    The grid must resolve cubic products of the projected velocity. Filtered
    moments use the same output bandlimit as the harmonic transfer prototype.
    """
    lat, lon = _validate_grid(lat, lon, lmax, 1, 2)
    if 3 * lmax + 1 > min(len(lat) - 2, (len(lon) - 1) // 2):
        raise ValueError("grid must resolve cubic products and their Cartesian derivatives")
    radii, pressure, density = (np.asarray(a, dtype=float) for a in (radii, pressure, density))
    theta, east, normal = _basis(lat, lon)
    unity = np.ones(lmax + 1)
    projected = []
    for u, v, w in zip(eastward, northward, radial):
        tangent = _filter_spin(np.stack((-v, u)), 1, unity, lat, lon, lmax, 1)
        wr = _filter_spin(np.asarray(w)[None], 0, unity, lat, lon, lmax, 1)[0]
        projected.append((tangent[1], -tangent[0], wr))
    projected = np.asarray(projected)
    shells = [spectral_shell_fields(lat, lon, *projected[i], radius=radii[i], lmax=lmax)
              for i in range(3)]
    velocities = np.stack([shell[1] for shell in shells])
    factor = -density[1] * gravity

    def radial_derivative(value):
        return np.gradient(value, pressure, axis=0, edge_order=2)[1] * factor

    density_gradient = radial_derivative(np.log(density))
    gradient = full_velocity_gradient(*shells[1], radial_derivative(velocities), radii[1])
    velocity = velocities[1]
    nonlinear = np.einsum("...ij,...j->...i", gradient, velocity)
    chi = np.trace(gradient, axis1=-2, axis2=-1) + density_gradient * _dot(velocity, normal)
    response_h = _response(scale, 3 * lmax, "les")
    response_g = _response(scale, 3 * lmax, "increment")

    def scalar(value, response, degree):
        return _filter_spin(value[None], 0, response[:degree + 1], lat, lon, degree, 1,
                            output_lmax=lmax)[0]

    def vector(value, response, degree):
        tangent = np.stack((_dot(value, theta), _dot(value, east)))
        filtered = _filter_spin(tangent, 1, response[:degree + 1], lat, lon, degree, 1,
                                output_lmax=lmax)
        wr = scalar(_dot(value, normal), response, degree)
        return filtered[0, ..., None] * theta + filtered[1, ..., None] * east + wr[..., None] * normal

    levels, filtered, tensors = [], [], []
    for i, (u, v, w) in enumerate(projected):
        levels.append(_shell_moments(lat, lon, u, v, w, radii[i], scale, lmax, 1, horizontal=False))
        uf, vf, wf = filter_velocity(lat, lon, u, v, w, scale, lmax=lmax)
        filtered.append(-vf[..., None] * theta + uf[..., None] * east + wf[..., None] * normal)
        tensors.append(filter_velocity_product(lat, lon, u, v, w, scale, lmax=lmax))
    filtered, tensors = np.stack(filtered), np.stack(tensors)
    incremental = calculate_increment(lat, lon, radii, pressure, density, gravity,
                                      projected[:, 0], projected[:, 1], projected[:, 2], scale, lmax=lmax)
    les = calculate_les(lat, lon, radii, pressure, density, gravity,
                        projected[:, 0], projected[:, 1], projected[:, 2], scale, lmax=lmax)[0]
    flux = []
    for i in range(3):
        U, Q, u = filtered[i], tensors[i], velocities[i]
        e = _dot(u, u) / 2
        stress = Q - U[..., :, None] * U[..., None, :]
        A = _dot(U, U)[..., None] * U / 2 + np.einsum("...ij,...j->...i", stress, U)
        structure = levels[i]["structure_horizontal"] + levels[i]["structure_vertical"]
        flux.append(A - (vector(e[..., None] * u, response_g, 3 * lmax) + e[..., None] * u) / 2
                    + u * structure[..., None] / 4)
    flux = np.stack(flux)
    b = flux[1]
    b_shell = spectral_shell_fields(lat, lon, _dot(b, east), -_dot(b, theta), _dot(b, normal),
                                    radius=radii[1], lmax=3 * lmax)
    b_gradient = full_velocity_gradient(*b_shell, radial_derivative(flux), radii[1])
    divergence = np.trace(b_gradient, axis1=-2, axis2=-1) + density_gradient * _dot(b, normal)
    horizontal_divergence = np.trace(b_shell[2], axis1=-2, axis2=-1)
    radial_divergence = (_dot(radial_derivative(flux), normal)
                         + (2 / radii[1] + density_gradient) * _dot(b, normal))
    np.testing.assert_allclose(divergence, horizontal_divergence + radial_divergence,
                               rtol=2e-8, atol=1e-14)
    Gu = vector(velocity, response_g, lmax)
    Gn = vector(nonlinear, response_g, 2 * lmax)
    Hn = vector(nonlinear, response_h, 2 * lmax)
    U = filtered[1]
    endpoint = (_dot(velocity, Gn) + _dot(Gu, nonlinear) - 2 * _dot(U, Hn)) / 2

    w = _dot(velocity, normal)
    v = velocity - w[..., None] * normal
    v2, e = _dot(v, v), _dot(velocity, velocity) / 2
    gchi = scalar(chi, response_g, lmax)
    gchi_v = vector(chi[..., None] * v, response_g, 2 * lmax)
    qchi = (scalar(chi * (v2 + w**2), response_g, 3 * lmax)
            + (v2 + w**2) * gchi - 2 * _dot(v, gchi_v)
            - 2 * w * scalar(chi * w, response_g, 2 * lmax))
    structure = levels[1]["structure_horizontal"] + levels[1]["structure_vertical"]
    transport_continuity = -(qchi + chi * structure) / 4
    energy_continuity = (scalar(e * chi, response_g, 3 * lmax) + e * chi) / 2
    hchi = scalar(chi, response_h, lmax)
    huchi = vector(chi[..., None] * velocity, response_h, 2 * lmax)
    les_continuity = _dot(U, U) * hchi / 2 - _dot(U, huchi)
    continuity = transport_continuity + energy_continuity + les_continuity
    difference = incremental[..., 0] - les[..., 0]
    residual = difference - divergence - endpoint - continuity
    work = degree_work(lat, lon, velocity, nonlinear, lmax)
    h = _response(scale, lmax, "les")
    direct_work = _mean(_dot(U, Hn))
    spectral_work = -np.sum(h**2 * work)
    return {
        "increment": incremental[..., 0], "les": les[..., 0], "flux_divergence": divergence,
        "horizontal_flux_divergence": horizontal_divergence, "radial_flux_divergence": radial_divergence,
        "endpoint": endpoint, "continuity": continuity, "residual": residual,
        "continuity_defect": chi, "degree_work": work, "weighted_spectral_work": spectral_work,
        "direct_filtered_nonlinear_work": direct_work,
        "sharp_lowpass_work": -np.cumsum(work),
    }

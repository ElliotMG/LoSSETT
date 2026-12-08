"""Continuum combined-flow budget terms from finite SO(3) cubature."""

import numpy as np

from tests.spherical_analytic_support import compact_mollifier_responses
from tests.spherical_anelastic_reference import (
    HEIGHT, SCALE, SURFACE, density_and_log_rate, horizontal_amplitude, horizontal_rate,
    radial_amplitude,
)
from tests.spherical_combined_group_quadrature import (
    _dot, _even_characters, _field_and_directional_derivative, _rotation,
)


def combined_budget_reference(profile, latitude, longitude, *, toroidal=True, poloidal=True):
    """Evaluate flux derivatives analytically before polynomial-exact group integration."""
    lat, lon = np.meshgrid(latitude, longitude, indexing="ij")
    normal = np.stack((np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)), axis=-1)
    shape = normal.shape[:-1]
    normal = normal.reshape(-1, 3)
    radius = SURFACE + HEIGHT
    a, b = horizontal_amplitude(HEIGHT), radial_amplitude(profile, HEIGHT)
    da = horizontal_rate(HEIGHT)
    log_rate = density_and_log_rate(profile, HEIGHT)[1]
    db = 2*a/radius - (2/radius + log_rate)*b
    if not poloidal:
        a = b = da = db = 0.
    t = 0.7*np.sin(np.pi*HEIGHT/8) if toroidal else 0.
    dt = 0.7*np.pi/8*np.cos(np.pi*HEIGHT/8) if toroidal else 0.
    axis, other = np.array([0., 0., 1.]), np.array([1., 0., 0.])

    def field(axis, other):
        velocity, derivative = _field_and_directional_derivative(
            normal, axis, other, a, b, t, da, db, dt, radius)
        gradient = np.stack([derivative(np.broadcast_to(direction, normal.shape))
                             for direction in np.eye(3)], axis=-1)
        return velocity, gradient

    velocity, gradient = field(axis, other)
    h = compact_mollifier_responses(SCALE, 6)
    g = h**2
    mean_h = np.zeros_like(velocity)
    mean_g = np.zeros_like(velocity)
    gradient_h = np.zeros_like(gradient)
    second_h = np.zeros_like(gradient)
    second_gradient_h = np.zeros((*gradient.shape, 3))
    energy_flux_g = np.zeros_like(velocity)
    energy_flux_gradient_g = np.zeros_like(gradient)
    structure_g = np.zeros(len(normal))
    structure_gradient_g = np.zeros_like(velocity)
    acceleration_h = np.zeros_like(velocity)
    acceleration_g = np.zeros_like(velocity)
    polar_nodes, polar_weights = np.polynomial.legendre.leggauss(7)
    orders = 2*np.arange(7) + 1
    for j in range(1, 15):
        angle = np.pi*j/15
        w, spin_radius = np.cos(angle), np.sin(angle)
        characters = _even_characters(w, 6)
        h_weight, g_weight = np.dot(orders*h, characters), np.dot(orders*g, characters)
        spin_weight = 2*spin_radius**2/15
        for polar, polar_weight in zip(polar_nodes, polar_weights):
            horizontal = np.sqrt(1 - polar**2)
            for azimuth in 2*np.pi*np.arange(13)/13:
                rotation = _rotation((w, spin_radius*horizontal*np.cos(azimuth),
                                      spin_radius*horizontal*np.sin(azimuth), spin_radius*polar))
                rotated, derivative = field(rotation @ axis, rotation @ other)
                weight = spin_weight*polar_weight/26
                wh, wg = weight*h_weight, weight*g_weight
                mean_h += wh*rotated
                mean_g += wg*rotated
                gradient_h += wh*derivative
                second_h += wh*np.einsum("ni,nj->nij", rotated, rotated)
                second_gradient_h += wh*(
                    np.einsum("nik,nj->nijk", derivative, rotated)
                    + np.einsum("ni,njk->nijk", rotated, derivative))
                speed2 = _dot(rotated, rotated)
                energy_flux_g += wg*speed2[:, None]*rotated/2
                energy_flux_gradient_g += wg*(
                    np.einsum("ni,nk->nik", rotated, np.einsum("ni,nik->nk", rotated, derivative))
                    + speed2[:, None, None]*derivative/2)
                delta, delta_gradient = rotated - velocity, derivative - gradient
                structure_g += wg*_dot(delta, delta)
                structure_gradient_g += 2*wg*np.einsum("ni,nik->nk", delta, delta_gradient)
                acceleration = np.einsum("nij,nj->ni", derivative, rotated)
                acceleration_h += wh*acceleration
                acceleration_g += wg*acceleration

    h2 = _dot(mean_h, mean_h)
    energy = _dot(velocity, velocity)/2
    flux = (np.einsum("nij,nj->ni", second_h, mean_h) - h2[:, None]*mean_h/2
            - (energy_flux_g + energy[:, None]*velocity)/2
            + velocity*structure_g[:, None]/4)
    flux_gradient = (
        np.einsum("nijk,nj->nik", second_gradient_h, mean_h)
        + np.einsum("nij,njk->nik", second_h, gradient_h)
        - np.einsum("ni,nk->nik", mean_h, np.einsum("ni,nik->nk", mean_h, gradient_h))
        - h2[:, None, None]*gradient_h/2
        - (energy_flux_gradient_g
           + np.einsum("ni,nk->nik", velocity, np.einsum("ni,nik->nk", velocity, gradient))
           + energy[:, None, None]*gradient)/2
        + (gradient*structure_g[:, None, None]
           + np.einsum("ni,nk->nik", velocity, structure_gradient_g))/4)
    radial_flux = _dot(flux, normal)
    radial_rate = np.einsum("ni,nij,nj->n", normal, flux_gradient, normal)
    horizontal = np.trace(flux_gradient, axis1=-2, axis2=-1) - radial_rate - 2*radial_flux/radius
    radial = radial_rate + (2/radius + log_rate)*radial_flux
    acceleration = np.einsum("nij,nj->ni", gradient, velocity)
    endpoint = (_dot(velocity, acceleration_g) + _dot(mean_g, acceleration)
                - 2*_dot(mean_h, acceleration_h))/2
    return {
        "horizontal_flux_divergence": horizontal.reshape(shape),
        "radial_flux_divergence": radial.reshape(shape),
        "endpoint": endpoint.reshape(shape),
        "continuity": np.zeros(shape),
    }

"""Independent finite SO(3) cubature for the combined manufactured flow."""

import numpy as np

from tests.spherical_analytic_support import compact_mollifier_responses
from tests.spherical_anelastic_reference import (
    HEIGHT, SCALE, SURFACE, density_and_log_rate, horizontal_amplitude, horizontal_rate,
    radial_amplitude,
)


def _dot(left, right):
    return np.sum(left * right, axis=-1)


def _field_and_directional_derivative(normal, axis, other, a, b, t, da, db, dt, radius):
    mu, nu = _dot(normal, axis), _dot(normal, other)
    tensor_normal = nu[..., None] * axis + mu[..., None] * other
    toroidal = np.cross(normal, tensor_normal)
    velocity = t * toroidal + a * axis + (b - a) * mu[..., None] * normal
    radial_rate = dt * toroidal + da * axis + (db - da) * mu[..., None] * normal

    def derivative(vector):
        radial = _dot(normal, vector)
        tangent = (vector - radial[..., None] * normal) / radius
        tensor_tangent = _dot(tangent, other)[..., None] * axis + _dot(tangent, axis)[..., None] * other
        return (t * (np.cross(tangent, tensor_normal) + np.cross(normal, tensor_tangent))
                + (b - a) * (_dot(tangent, axis)[..., None] * normal + mu[..., None] * tangent)
                + radial[..., None] * radial_rate)

    return velocity, derivative


def _rotation(quaternion):
    w, x, y, z = quaternion
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ])


def _even_characters(w, degree):
    values = [1., 2*w]
    for _ in range(2, 2*degree + 1):
        values.append(2*w*values[-1] - values[-2])
    return np.array(values[::2])


def combined_group_reference(profile, latitude, longitude, *, toroidal=True, poloidal=True):
    """Evaluate continuum transfers by polynomial-exact quaternion cubature.

    Cubic products of this degree-two field are polynomials of quaternion
    degree at most 12. The degree-six central kernel adds at most 12; 14
    Chebyshev-U nodes, 7 polar Gauss nodes and 13 azimuths integrate these
    moments exactly in exact arithmetic. Only kernel responses and the
    density-dependent radial amplitude use one-dimensional quadrature.
    """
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
    t = 0.7*np.sin(np.pi*HEIGHT/8)
    dt = 0.7*np.pi/8*np.cos(np.pi*HEIGHT/8)
    if not toroidal:
        t = dt = 0.
    h = compact_mollifier_responses(SCALE, 6)
    g = h**2
    axis, other = np.array([0., 0., 1.]), np.array([1., 0., 0.])
    velocity, _ = _field_and_directional_derivative(normal, axis, other, a, b, t, da, db, dt, radius)
    _, mean_derivative = _field_and_directional_derivative(
        normal, axis, other, h[1]*a, h[1]*b, h[2]*t,
        h[1]*da, h[1]*db, h[2]*dt, radius,
    )
    gradient = np.stack([mean_derivative(np.broadcast_to(direction, normal.shape))
                         for direction in np.eye(3)], axis=-1)
    strain = (gradient + np.swapaxes(gradient, -1, -2)) / 2
    mean = np.zeros_like(velocity)
    second = np.zeros((len(normal), 3, 3))
    increment = np.zeros((len(normal), 5))
    origin_w = _dot(velocity, normal)
    polar_nodes, polar_weights = np.polynomial.legendre.leggauss(7)
    azimuths = 2*np.pi*np.arange(13)/13
    orders = 2*np.arange(7) + 1
    for j in range(1, 15):
        angle = np.pi*j/15
        w, spin_radius = np.cos(angle), np.sin(angle)
        characters = _even_characters(w, 6)
        h_weight = np.dot(orders*h, characters)
        g_weight = np.dot(orders*g, characters)
        spin_weight = 2*spin_radius**2/15
        for polar, polar_weight in zip(polar_nodes, polar_weights):
            horizontal = np.sqrt(1 - polar**2)
            for azimuth in azimuths:
                quaternion = (w, spin_radius*horizontal*np.cos(azimuth),
                              spin_radius*horizontal*np.sin(azimuth), spin_radius*polar)
                rotation = _rotation(quaternion)
                rotated, derivative = _field_and_directional_derivative(
                    normal, rotation @ axis, rotation @ other, a, b, t, da, db, dt, radius,
                )
                weight = spin_weight*polar_weight/(2*len(azimuths))
                mean += weight*h_weight*rotated
                second += weight*h_weight*np.einsum("ni,nj->nij", rotated, rotated)
                delta = rotated - velocity
                dw = _dot(delta, normal)
                tangent = delta - dw[..., None]*normal
                qh, qv = _dot(tangent, tangent), dw**2
                wr = _dot(rotated, normal)
                radial_derivative = derivative(normal)
                wr_rate = _dot(radial_derivative, normal)
                tangential_rate = radial_derivative - wr_rate[..., None]*normal
                divergence = -log_rate*wr - wr_rate - 2*dw/radius
                tangent_derivative = derivative(tangent)
                isotropic = -0.25*(divergence*qh/2 + _dot(tangent, tangent_derivative) - dw*qh/radius)
                radial_normal = -0.25*qv*(3*wr_rate + 2*dw/radius + log_rate*wr)
                target_tangent = rotated - wr[..., None]*normal
                radial_gradient = _dot(normal, tangent_derivative) + _dot(tangent, target_tangent)/radius
                origin_tangent = velocity - origin_w[..., None]*normal
                horizontal_mixed = -0.25*(divergence*qv + 2*dw*radial_gradient
                                           - 2*dw*_dot(tangent, origin_tangent)/radius)
                vertical_mixed = -0.25*(wr_rate*qh + 2*dw*_dot(tangent, tangential_rate)
                                        + (2*dw/radius + log_rate*wr)*qh)
                increment += weight*g_weight*np.stack((
                    -_dot(delta, derivative(delta))/2, isotropic, isotropic,
                    radial_normal, horizontal_mixed + vertical_mixed,
                ), axis=-1)
    stress = second - np.einsum("ni,nj->nij", mean, mean)
    projection = np.eye(3) - np.einsum("ni,nj->nij", normal, normal)
    horizontal_stress = np.einsum("nij,njk,nkl->nil", projection, stress, projection)
    horizontal_strain = np.einsum("nij,njk,nkl->nil", projection, strain, projection)
    isotropic = -np.trace(horizontal_stress, axis1=-2, axis2=-1) * np.trace(
        horizontal_strain, axis1=-2, axis2=-1) / 2
    horizontal = -np.einsum("nij,nij->n", horizontal_stress, horizontal_strain)
    normal_stress = np.einsum("ni,nij,nj->n", normal, stress, normal)
    normal_strain = np.einsum("ni,nij,nj->n", normal, strain, normal)
    vertical = -normal_stress*normal_strain
    total = -np.einsum("nij,nij->n", stress, strain)
    mixed = total - horizontal - vertical
    les = np.stack((total, isotropic, horizontal - isotropic, vertical, mixed), axis=-1)
    return increment.reshape(*shape, 5), les.reshape(*shape, 5)

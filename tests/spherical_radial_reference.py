"""Discrete analytic transfer reference for a prescribed radial flow."""

import numpy as np

from tests.spherical_analytic_support import compact_mollifier_responses


def radial_flow_reference(latitude, longitude, pressure, density, gravity, amplitudes, radius, scale):
    """Analytic transfers for w=A(p) sin(latitude), u=v=0."""
    mu = np.broadcast_to(np.sin(latitude)[:, None], (len(latitude), len(longitude)))
    h = compact_mollifier_responses(scale, 3)
    g = h**2
    p2 = (3 * mu**2 - 1) / 2
    p3 = (5 * mu**3 - 3 * mu) / 2

    amplitude = amplitudes[1]
    radial_rate = -density[1] * gravity * (amplitudes[2] - amplitudes[0]) / (pressure[2] - pressure[0])
    log_density_rate = -density[1] * gravity * (
        np.log(density[2]) - np.log(density[0])
    ) / (pressure[2] - pressure[0])

    stress = amplitude**2 * (1 / 3 + 2 * h[2] * p2 / 3 - (h[1] * mu)**2)
    les_normal = -stress * h[1] * mu * radial_rate

    second = 1 / 3 + 2 * g[2] * p2 / 3 - 2 * g[1] * mu**2 + mu**2
    third = (3 * g[1] * mu / 5 + 2 * g[3] * p3 / 5
             - 3 * mu * (1 / 3 + 2 * g[2] * p2 / 3) + 3 * g[1] * mu**3 - mu**3)
    structure = amplitude**2 * second
    flux = amplitude**3 * third
    flux_rate = (-density[1] * gravity * (amplitudes[2]**3 - amplitudes[0]**3)
                 / (pressure[2] - pressure[0]) * third)
    vertical = -0.25 * (flux_rate + 3 * radial_rate * mu * structure + 2 * flux / radius
                        + log_density_rate * (flux + amplitude * mu * structure))
    mixed = -amplitude * mu * structure / (2 * radius)
    zero = np.zeros_like(mu)
    return (np.stack((les_normal, zero, zero, les_normal, zero), axis=-1),
            np.stack((vertical + mixed, zero, zero, vertical, mixed), axis=-1))

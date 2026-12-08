"""Continuum matched-budget reference for the degree-one anelastic flow.

The axisymmetric flux is B = f(r, mu) e + g(r, mu) n, where
mu = e.n. Its horizontal and radial divergences are respectively
((1-mu**2) f_mu - 2 mu f)/r and
mu f_r + g_r + (2/r + rho'/rho)(mu f + g).
The functions below derive f, g and the endpoint from independent
degree-one through degree-three moments of the rotated axis.
"""

from functools import lru_cache

import numpy as np
import sympy as sp

from tests.spherical_analytic_support import compact_mollifier_responses
from tests.test_spherical_anelastic_analytic import (
    HEIGHT, SCALE, SURFACE, density_and_log_rate, horizontal_amplitude, horizontal_rate,
    radial_amplitude,
)


@lru_cache(maxsize=1)
def _symbolic_budget_terms():
    a, b, da, db, radius, log_density, mu = sp.symbols("a b da db r q mu", real=True)
    h1, h2, g1, g2, g3 = sp.symbols("h1 h2 g1 g2 g3", real=True)
    c = b - a
    axis, normal = sp.Matrix([1, 0]), sp.Matrix([0, 1])

    def dot(left, right):
        return left[0] * right[0] + left[1] * right[1] + mu * (
            left[0] * right[1] + left[1] * right[0]
        )

    velocity = a * axis + c * mu * normal
    filtered_velocity = h1 * velocity
    alpha_h = (1 - h2) / 3
    axis_dot_u = dot(axis, filtered_velocity)
    normal_dot_u = dot(normal, filtered_velocity)
    second_times_u = (
        a**2 * (alpha_h * filtered_velocity + h2 * axis * axis_dot_u)
        + a * c * ((alpha_h * normal + h2 * mu * axis) * normal_dot_u
                   + normal * (alpha_h * normal_dot_u + h2 * mu * axis_dot_u))
        + c**2 * (alpha_h + h2 * mu**2) * normal * normal_dot_u
    )
    les_flux = second_times_u - dot(filtered_velocity, filtered_velocity) * filtered_velocity / 2
    alpha_g = (1 - g2) / 3
    mean_mu2_axis = g3 * mu**2 * axis + (g1 - g3) * (axis + 2 * mu * normal) / 5
    mean_mu3 = g3 * mu**3 + 3 * (g1 - g3) * mu / 5
    filtered_energy_flux = (
        a**2 * g1 * velocity + (b**2 - a**2) * (a * mean_mu2_axis + c * mean_mu3 * normal)
    ) / 2
    speed2 = dot(velocity, velocity)
    structure = (a**2 + (b**2 - a**2) * (alpha_g + g2 * mu**2)
                 + (1 - 2 * g1) * speed2)
    flux = les_flux - (filtered_energy_flux + speed2 * velocity / 2) / 2 + velocity * structure / 4
    f, g = (sp.expand(component) for component in flux)

    def radial_derivative(expression):
        return (sp.diff(expression, radius) + da * sp.diff(expression, a)
                + db * sp.diff(expression, b))

    horizontal_divergence = ((1 - mu**2) * sp.diff(f, mu) - 2 * mu * f) / radius
    radial_divergence = (mu * radial_derivative(f) + radial_derivative(g)
                         + (2 / radius + log_density) * (mu * f + g))
    aa = b * da + a * c / radius
    bb = a * c / radius
    cc = b * (db - da) - 2 * a * c / radius
    acceleration = aa * mu * axis + (bb + cc * mu**2) * normal
    g_acceleration = (aa * (g2 * mu * axis + alpha_g * normal)
                      + (bb + cc * (alpha_g + g2 * mu**2)) * normal)
    h_acceleration = (aa * (h2 * mu * axis + alpha_h * normal)
                      + (bb + cc * (alpha_h + h2 * mu**2)) * normal)
    endpoint = (dot(velocity, g_acceleration) + dot(g1 * velocity, acceleration)
                - 2 * dot(filtered_velocity, h_acceleration)) / 2
    variables = (a, b, da, db, radius, log_density, mu, h1, h2, g1, g2, g3)
    return variables, (horizontal_divergence, radial_divergence, endpoint)


@lru_cache(maxsize=1)
def _analytic_budget_terms():
    variables, expressions = _symbolic_budget_terms()
    return sp.lambdify(variables, expressions, "numpy")


def poloidal_budget_reference(profile, mu):
    radius = SURFACE + HEIGHT
    log_rate = density_and_log_rate(profile, HEIGHT)[1]
    a, b = horizontal_amplitude(HEIGHT), radial_amplitude(profile, HEIGHT)
    da = horizontal_rate(HEIGHT)
    db = 2 * a / radius - (2 / radius + log_rate) * b
    h = compact_mollifier_responses(SCALE, 3)
    g = h**2
    horizontal, radial, endpoint = _analytic_budget_terms()(
        a, b, da, db, radius, log_rate, mu, h[1], h[2], g[1], g[2], g[3]
    )
    return {
        "horizontal_flux_divergence": horizontal,
        "radial_flux_divergence": radial,
        "endpoint": endpoint,
        "continuity": np.zeros_like(mu),
    }

"""Analytic reference and vertical convergence for the matched shell budget."""

import numpy as np
import pytest
import sympy as sp
from scipy.integrate import quad

from experiments.group_filter.harmonic_transfer_budget import calculate_budget
from tests.spherical_analytic_budget_reference import _symbolic_budget_terms, poloidal_budget_reference
from tests.spherical_anelastic_reference import (
    HEIGHT, continuum_reference, density_and_log_rate, velocity_case,
)
from tests.spherical_combined_reference import (
    combined_velocity_case, reference_values, symbolic_combined_transfers,
)
from tests.spherical_combined_budget_reference import combined_budget_reference
from tests.spherical_combined_group_quadrature import combined_group_reference


@pytest.fixture(scope="module")
def combined_reference():
    axis = (sp.sqrt(3)/2, 0, sp.Rational(1, 2))
    other = (0, 1, 0)
    return symbolic_combined_transfers(axis, other)


def _analytic_case_budget(profile, args):
    lat, lon, radii, heights, density, _, east, north, radial, scale = args
    pressure = np.array([
        10 - quad(lambda z: density_and_log_rate(profile, z)[0], HEIGHT, height,
                  epsabs=1e-13, epsrel=1e-13)[0]
        for height in heights
    ])
    return calculate_budget(lat, lon, radii, pressure, density, 1.,
                            east, north, radial, scale, lmax=6)


def test_poloidal_continuum_budget_identity_symbolically():
    variables, (horizontal, radial, endpoint) = _symbolic_budget_terms()
    a, b, da, db, radius, log_density, mu, h1, h2, g1, g2, g3 = variables
    h3 = sp.symbols("h3", real=True)
    m1 = g1 * mu
    m2 = (1 + 2 * g2 * sp.legendre(2, mu)) / 3
    m3 = (3 * g1 * mu + 2 * g3 * sp.legendre(3, mu)) / 5
    dot = mu * (1 + 2 * g2) / 3
    e1 = (2 - mu**2) * m1 - 2 * dot - m3 + 2 * mu * m2
    e2 = m3 - 2 * mu * m2 + mu**2 * m1
    e3 = m1 - mu - m3 + 2 * mu * m2 - dot + mu * g1 - mu**2 * m1
    shear = da + (b - a) / radius
    increment = -(a**2 * (b - a) * e1 / radius + b**2 * db * e2 + a * b * shear * e3) / 2
    alpha, beta = (1 - h2) / 3, h2 - h1**2
    les = -h1 * mu * (
        a**2 * (b - a) / radius * (2 * alpha + beta * (1 - mu**2))
        + a * b * beta * (1 - mu**2) * shear + b**2 * (alpha + beta * mu**2) * db
    )
    continuity = 2 * a / radius - (2 / radius + log_density) * b
    identity = (increment - les - horizontal - radial - endpoint).subs({
        db: continuity, g1: h1**2, g2: h2**2, g3: h3**2,
    })
    assert sp.simplify(identity) == 0


@pytest.mark.parametrize("profile", ["constant", "linear", "exponential"])
def test_combined_budget_reference_recovers_poloidal_terms(profile):
    args, mu = velocity_case(profile, 25, 0.02)
    expected = poloidal_budget_reference(profile, mu)
    actual = combined_budget_reference(profile, args[0], args[1], toroidal=False)
    for name in expected:
        np.testing.assert_allclose(actual[name], expected[name], rtol=0, atol=1e-11)


@pytest.mark.parametrize("profile", ["constant", "linear", "exponential"])
def test_combined_continuum_budget_identity_at_two_origins(profile):
    latitude = np.array([np.pi/6])
    longitude = np.array([np.pi/2, np.pi/4])
    reference = combined_budget_reference(profile, latitude, longitude)
    increment, les = combined_group_reference(profile, latitude, longitude)
    difference = increment[..., 0] - les[..., 0]
    np.testing.assert_allclose(
        difference, reference["horizontal_flux_divergence"] + reference["radial_flux_divergence"]
        + reference["endpoint"], rtol=0, atol=1e-11,
    )


@pytest.mark.parametrize("profile", ["constant", "linear", "exponential"])
def test_combined_budget_cross_terms_converge(profile):
    latitude = np.array([np.pi/6])
    longitude = np.array([np.pi/2])
    full = combined_budget_reference(profile, latitude, longitude)
    poloidal = combined_budget_reference(profile, latitude, longitude, toroidal=False)
    toroidal = combined_budget_reference(profile, latitude, longitude, poloidal=False)
    names = ("horizontal_flux_divergence", "radial_flux_divergence", "endpoint")
    expected = np.array([(full[name] - poloidal[name] - toroidal[name])[0, 0] for name in names])
    assert np.all(np.abs(expected) > 1e-6)
    errors = []
    for step in (0.08, 0.04, 0.02):
        args, poloidal_field, toroidal_field = combined_velocity_case(profile, 25, step)
        budgets = [_analytic_case_budget(profile, args)]
        for field in (poloidal_field, toroidal_field):
            budgets.append(_analytic_case_budget(profile, (*args[:6], *field, args[-1])))
        actual = np.array([budgets[0][name][16, 12] - budgets[1][name][16, 12]
                           - budgets[2][name][16, 12] for name in names])
        errors.append(np.abs(actual - expected))
    errors = np.array(errors)
    assert np.all((errors[1:] < 0.27*errors[:-1]) | (errors[1:] < 1e-10))
    assert np.max(errors[-1]) < 1e-6


@pytest.mark.parametrize("profile", ["constant", "linear", "exponential"])
def test_anelastic_budget_terms_converge_to_continuum_reference(profile):
    errors = []
    residuals = []
    for step in (0.08, 0.04, 0.02):
        args, mu = velocity_case(profile, 25, step)
        budget = _analytic_case_budget(profile, args)
        increment, les = (reference[0] for reference in continuum_reference(profile, mu))
        reference = poloidal_budget_reference(profile, mu)
        assert all(np.max(np.abs(reference[name])) > 1e-6 for name in (
            "horizontal_flux_divergence", "radial_flux_divergence", "endpoint",
        ))
        expected = {"increment": increment, "les": les, **reference}
        errors.append(np.array([np.max(np.abs(budget[name] - exact))
                                for name, exact in expected.items()]))
        residuals.append(np.max(np.abs(budget["residual"])))
        assert np.max(np.abs(budget["continuity_defect"])) > 0
    errors, residuals = np.array(errors), np.array(residuals)
    assert np.all((errors[1:] < 0.27 * errors[:-1]) | (errors[1:] < 1e-10))
    assert np.max(errors[-1]) < 5e-7
    assert np.all(residuals[1:] < 0.27 * residuals[:-1])
    assert residuals[-1] < 2e-7


@pytest.mark.parametrize("profile", ["constant", "linear", "exponential"])
def test_combined_anelastic_budget_converges_with_cross_terms(profile, combined_reference):
    expected, expected_cross = reference_values(profile, combined_reference)
    assert np.all(np.abs(expected_cross) > 1e-5)
    args, _, _ = combined_velocity_case(profile, 25, 0.02)
    reference = combined_budget_reference(profile, args[0], args[1])
    assert all(np.max(np.abs(reference[name])) > 1e-6 for name in (
        "horizontal_flux_divergence", "radial_flux_divergence", "endpoint",
    ))
    errors = []
    residuals = []
    for step in (0.08, 0.04, 0.02):
        args, _, _ = combined_velocity_case(profile, 25, step)
        budget = _analytic_case_budget(profile, args)
        actual = np.array([budget[name][16, 12] for name in ("increment", "les")])
        errors.append(np.r_[np.abs(actual - expected),
                            [np.max(np.abs(budget[name] - exact)) for name, exact in reference.items()]])
        residuals.append(np.max(np.abs(budget["residual"])))
    errors, residuals = np.array(errors), np.array(residuals)
    assert np.all((errors[1:] < 0.27 * errors[:-1]) | (errors[1:] < 1e-10))
    assert np.max(errors[-1]) < 1e-6
    assert np.all(residuals[1:] < 0.27 * residuals[:-1])
    assert residuals[-1] < 7e-7

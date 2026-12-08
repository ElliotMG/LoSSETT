"""Full continuity-compatible toroidal/poloidal/radial transfer reference."""

import numpy as np
import pytest
import sympy as sp

from lossett.calc.harmonic_increment_filter import calculate_increment
from lossett.calc.harmonic_les_filter import calculate_les
from lossett.calc.spherical_fft_increment_filter import calculate_increment as fft_increment
from lossett.calc.spherical_fft_les_filter import calculate_les as fft_les
from lossett.calc.spherical_pairwise_filter import PairwiseMap
from tests.spherical_combined_group_quadrature import combined_group_reference
from tests.spherical_combined_reference import (
    combined_velocity_case, reference_les_components, reference_values, symbolic_combined_transfers,
)


@pytest.fixture(scope="module")
def combined_reference():
    axis = (sp.sqrt(3)/2, 0, sp.Rational(1, 2))
    other = (0, 1, 0)
    return symbolic_combined_transfers(axis, other)


def test_combined_symbolic_reference_recovers_separate_flow_limits(combined_reference):
    variables, h, g, increment, les = combined_reference
    a, b, t, da, db, dt, radius = variables
    no_toroidal = {t: 0, dt: 0}
    no_poloidal = {a: 0, b: 0, da: 0, db: 0}
    mu = sp.Rational(1, 2)
    p2, p3 = sp.legendre(2, mu), sp.legendre(3, mu)
    m1 = g[1]*mu
    m2 = (1 + 2*g[2]*p2)/3
    m3 = (3*g[1]*mu + 2*g[3]*p3)/5
    dot = mu*(1 + 2*g[2])/3
    e1 = (2-mu**2)*m1 - 2*dot - m3 + 2*mu*m2
    e2 = m3 - 2*mu*m2 + mu**2*m1
    e3 = m1 - mu - m3 + 2*mu*m2 - dot + mu*g[1] - mu**2*m1
    shear = da + (b-a)/radius
    expected_increment = -(a*a*(b-a)*e1/radius + b*b*db*e2 + a*b*shear*e3)/2
    alpha, beta = (1-h[2])/3, h[2] - h[1]**2
    expected_les = -h[1]*mu*(
        a*a*(b-a)/radius*(2*alpha + beta*(1-mu**2))
        + a*b*beta*(1-mu**2)*shear + b*b*(alpha+beta*mu**2)*db)
    f = -sp.sqrt(3)/8
    expected_toroidal_increment = t**3*f*((5*g[2]+2*g[4])/7-g[3])/(2*radius)
    expected_toroidal_les = -t**3*h[2]*f*((3*h[2]+4*h[4])/7-h[2]**2)/radius
    for actual, expected in (
        (increment.subs(no_toroidal), expected_increment),
        (les.subs(no_toroidal), expected_les),
        (increment.subs(no_poloidal), expected_toroidal_increment),
        (les.subs(no_poloidal), expected_toroidal_les),
    ):
        assert sp.simplify(sp.expand(actual - expected)) == 0


@pytest.mark.parametrize("profile", ["constant", "linear", "exponential"])
def test_combined_transfers_and_cross_terms_converge_to_exact_reference(profile, combined_reference):
    expected, expected_cross = reference_values(profile, combined_reference)
    assert np.all(np.abs(expected_cross) > 1e-5)
    errors = []
    cross_errors = []
    for step in (0.04, 0.02):
        args, poloidal, toroidal = combined_velocity_case(profile, 25, step)
        options = dict(lmax=12, coordinate_type="height", fluid="anelastic", atmosphere="deep")

        def transfers(velocity):
            field = (*args[:6], *velocity, args[-1])
            return np.array([calculate_increment(*field, **options)[16, 12, 0],
                             calculate_les(*field, **options)[0][16, 12, 0]])

        full = transfers(args[6:9])
        separate = transfers(poloidal) + transfers(toroidal)
        errors.append(np.abs(full - expected))
        cross_errors.append(np.abs(full - separate - expected_cross))
    assert np.all(errors[1] < 0.27*errors[0])
    assert np.all(cross_errors[1] < 0.27*cross_errors[0])
    assert np.max(errors[1]) < 3e-7
    assert np.max(cross_errors[1]) < 3e-7


@pytest.mark.parametrize("profile", ["constant", "linear", "exponential"])
def test_combined_les_components_and_cross_terms_converge_to_exact_reference(profile, combined_reference):
    axis = (sp.sqrt(3)/2, 0, sp.Rational(1, 2))
    other = (0, 1, 0)
    expected, expected_cross = reference_les_components(profile, combined_reference, axis, other)
    assert np.all(np.abs(expected) > 1e-7)
    assert np.all(np.abs(expected_cross[[0, 1, 3]]) > 1e-7)
    assert expected_cross[2] == 0
    errors, cross_errors = [], []
    for step in (0.04, 0.02):
        args, poloidal, toroidal = combined_velocity_case(profile, 25, step)
        options = dict(lmax=12, coordinate_type="height", fluid="anelastic", atmosphere="deep")

        def components(velocity):
            field = (*args[:6], *velocity, args[-1])
            return calculate_les(*field, **options)[0][16, 12, 1:]

        full = components(args[6:9])
        errors.append(np.abs(full - expected))
        cross_errors.append(np.abs(full - components(poloidal) - components(toroidal) - expected_cross))
    assert np.all((np.array(errors[1]) < 0.27 * np.array(errors[0]))
                  | (np.array(errors[1]) < 1e-11))
    assert np.all((np.array(cross_errors[1]) < 0.27 * np.array(cross_errors[0]))
                  | (np.array(cross_errors[1]) < 1e-11))
    assert np.max(errors[1]) < 2e-8
    assert np.max(cross_errors[1]) < 2e-8


@pytest.mark.parametrize("profile", ["constant", "linear", "exponential"])
def test_combined_increment_component_cross_terms(profile):
    latitude, longitude = np.array([np.pi/6]), np.array([np.pi/2])
    combined, _ = combined_group_reference(profile, latitude, longitude)
    poloidal_reference, _ = combined_group_reference(profile, latitude, longitude, toroidal=False)
    toroidal_reference, _ = combined_group_reference(profile, latitude, longitude, poloidal=False)
    expected = (combined - poloidal_reference - toroidal_reference)[0, 0]
    assert np.max(np.abs(expected[1:])) > 1e-5
    errors = []
    for step in (0.04, 0.02):
        args, poloidal, toroidal = combined_velocity_case(profile, 25, step)
        options = dict(lmax=12, coordinate_type="height", fluid="anelastic", atmosphere="deep")
        full = calculate_increment(*args, **options)[16, 12]
        separate = sum(calculate_increment(*(*args[:6], *field, args[-1]), **options)[16, 12]
                       for field in (poloidal, toroidal))
        errors.append(np.abs(full - separate - expected))
    assert np.all((errors[1] < 0.27*errors[0]) | (errors[1] < 1e-10))
    assert np.max(errors[1]) < 3e-7


@pytest.mark.parametrize("profile", ["constant", "linear", "exponential"])
def test_combined_fft_and_pairwise_refine_toward_exact_total(profile, combined_reference):
    expected, _ = reference_values(profile, combined_reference)
    axis = (sp.sqrt(3)/2, 0, sp.Rational(1, 2))
    expected_components, _ = reference_les_components(profile, combined_reference, axis, (0, 1, 0))
    expected_increment, _ = combined_group_reference(profile, np.array([np.pi/6]), np.array([np.pi/2]))
    expected_increment = expected_increment[0, 0]
    errors = []
    component_errors = []
    increment_component_errors = []
    for nlat in (25, 49):
        args, _, _ = combined_velocity_case(profile, nlat, 0.01)
        row, col = 2*(nlat-1)//3, (nlat-1)//2
        options = dict(coordinate_type="height", fluid="anelastic", atmosphere="deep",
                       quadrature_tolerance=0.1)
        pairwise = PairwiseMap(*args, **options)
        fft_i = fft_increment(*args, **options)[0][row, col]
        pair_i = pairwise.increment_at(row, col, decomposition=True)[0]
        fft_l = fft_les(*args, **options)[0][row, col]
        pair_l = pairwise.les_at(row, col, decomposition=True)[0]
        actual = np.array([
            [fft_i[0], fft_l[0]],
            [pair_i[0], pair_l[0]],
        ])
        errors.append(np.abs(actual - expected))
        component_errors.append(np.abs(np.stack((fft_l[1:], pair_l[1:])) - expected_components))
        increment_component_errors.append(np.abs(np.stack((fft_i[1:], pair_i[1:])) - expected_increment[1:]))
    assert np.all(errors[1] < 0.65*errors[0])
    assert np.max(errors[1]) < 2e-5
    assert np.all(component_errors[1] < 0.5*component_errors[0])
    assert np.max(component_errors[1]) < 1e-6
    assert np.all(increment_component_errors[1] < 0.5*increment_component_errors[0])
    assert np.max(increment_component_errors[1]) < 2e-5


def test_combined_reference_matches_a_second_nonaxisymmetric_origin():
    axis = (sp.sqrt(3)/2, 0, sp.Rational(1, 2))
    other = (-sp.sqrt(2)/4, sp.sqrt(2)/2, sp.sqrt(6)/4)
    reference = symbolic_combined_transfers(axis, other)
    expected, expected_cross = reference_values("exponential", reference)
    assert np.all(np.abs(expected_cross) > 1e-5)
    expected_components, expected_component_cross = reference_les_components("exponential", reference, axis, other)
    args, poloidal, toroidal = combined_velocity_case("exponential", 25, 0.01)
    options = dict(lmax=12, coordinate_type="height", fluid="anelastic", atmosphere="deep")
    les = calculate_les(*args, **options)[0][16, 6]
    actual = np.array([calculate_increment(*args, **options)[16, 6, 0], les[0]])
    np.testing.assert_allclose(actual, expected, rtol=0, atol=3e-7)
    np.testing.assert_allclose(les[1:], expected_components, rtol=0, atol=3e-7)
    separate = sum(calculate_les(*(*args[:6], *velocity, args[-1]), **options)[0][16, 6, 1:]
                   for velocity in (poloidal, toroidal))
    np.testing.assert_allclose(les[1:] - separate, expected_component_cross, rtol=0, atol=3e-7)

"""Full continuity-compatible toroidal/poloidal/radial transfer reference."""

import numpy as np
import pytest
import sympy as sp

from lossett.calc.harmonic_increment_filter import calculate_increment
from lossett.calc.harmonic_les_filter import calculate_les
from lossett.calc.spherical_fft_increment_filter import calculate_increment as fft_increment
from lossett.calc.spherical_fft_les_filter import calculate_les as fft_les
from lossett.calc.spherical_pairwise_filter import PairwiseMap
from tests.spherical_analytic_support import compact_mollifier_responses
from tests.spherical_combined_reference import symbolic_combined_transfers
from tests.test_spherical_anelastic_analytic import (
    HEIGHT, SCALE, SURFACE, density_and_log_rate, horizontal_amplitude, horizontal_rate,
    radial_amplitude, velocity_case,
)


@pytest.fixture(scope="module")
def combined_reference():
    axis = (sp.sqrt(3)/2, 0, sp.Rational(1, 2))
    other = (0, 1, 0)
    return symbolic_combined_transfers(axis, other)


def reference_values(profile, combined_reference):
    variables, h, g, increment, les = combined_reference
    a, b, t, da, db, dt, radius = variables
    height = HEIGHT
    log_rate = density_and_log_rate(profile, height)[1]
    aa, bb = horizontal_amplitude(height), radial_amplitude(profile, height)
    tt = 0.7*np.sin(np.pi*height/8)
    responses = compact_mollifier_responses(SCALE, 6)
    values = {a: aa, b: bb, t: tt, da: horizontal_rate(height),
              db: 2*aa/(SURFACE+height) - (2/(SURFACE+height)+log_rate)*bb,
              dt: 0.7*np.pi/8*np.cos(np.pi*height/8), radius: SURFACE+height,
              **dict(zip(h[1:], responses[1:5])), **dict(zip(g[1:], responses[1:7]**2))}
    cross = lambda expr: expr - expr.subs({t: 0, dt: 0}) - expr.subs({a: 0, b: 0, da: 0, db: 0})
    return (np.array([float(expr.subs(values)) for expr in (increment, les)]),
            np.array([float(cross(expr).subs(values)) for expr in (increment, les)]))


def combined_velocity_case(profile, nlat, step):
    args, _ = velocity_case(profile, nlat, step)
    lat, lon, radii, z, density, gravity, zero, poloidal, radial, scale = args
    lat_grid, lon_grid = np.meshgrid(lat, lon, indexing="ij")
    amp = 0.7*np.sin(np.pi*z/8)
    tor_u = -amp[:, None, None]*np.cos(2*lat_grid)*np.cos(lon_grid)
    tor_v = -amp[:, None, None]*np.sin(lat_grid)*np.sin(lon_grid)
    return (lat, lon, radii, z, density, gravity, tor_u, poloidal + tor_v, radial, scale), \
        (zero, poloidal, radial), (tor_u, tor_v, zero)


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
def test_combined_fft_and_pairwise_refine_toward_exact_total(profile, combined_reference):
    expected, _ = reference_values(profile, combined_reference)
    errors = []
    for nlat in (25, 49):
        args, _, _ = combined_velocity_case(profile, nlat, 0.01)
        row, col = 2*(nlat-1)//3, (nlat-1)//2
        options = dict(coordinate_type="height", fluid="anelastic", atmosphere="deep",
                       quadrature_tolerance=0.1)
        pairwise = PairwiseMap(*args, **options)
        actual = np.array([
            [fft_increment(*args, **options)[0][row, col, 0],
             fft_les(*args, **options)[0][row, col, 0]],
            [pairwise.increment_at(row, col, decomposition=True)[0][0],
             pairwise.les_at(row, col, decomposition=True)[0][0]],
        ])
        errors.append(np.abs(actual - expected))
    assert np.all(errors[1] < 0.65*errors[0])
    assert np.max(errors[1]) < 2e-5


def test_combined_reference_matches_a_second_nonaxisymmetric_origin():
    axis = (sp.sqrt(3)/2, 0, sp.Rational(1, 2))
    other = (-sp.sqrt(2)/4, sp.sqrt(2)/2, sp.sqrt(6)/4)
    reference = symbolic_combined_transfers(axis, other)
    expected, expected_cross = reference_values("exponential", reference)
    assert np.all(np.abs(expected_cross) > 1e-5)
    args, _, _ = combined_velocity_case("exponential", 25, 0.01)
    options = dict(lmax=12, coordinate_type="height", fluid="anelastic", atmosphere="deep")
    actual = np.array([calculate_increment(*args, **options)[16, 6, 0],
                       calculate_les(*args, **options)[0][16, 6, 0]])
    np.testing.assert_allclose(actual, expected, rtol=0, atol=3e-7)

"""Continuum transfer references for an anelastic poloidal/radial flow."""

import numpy as np
import pytest
from scipy.integrate import quad

from lossett.calc.harmonic_increment_filter import calculate_increment
from lossett.calc.harmonic_les_filter import calculate_les
from lossett.calc.spherical_fft_increment_filter import calculate_increment as fft_increment
from lossett.calc.spherical_fft_les_filter import calculate_les as fft_les
from lossett.calc.spherical_pairwise_filter import PairwiseMap
from tests.spherical_analytic_support import compact_mollifier_responses


SURFACE, HEIGHT, PEAK, SCALE = 5., 1.5, 4., 0.55


def horizontal_amplitude(z):
    return 0.9 * np.sin(np.pi * z / (2 * PEAK))


def horizontal_rate(z):
    return 0.9 * np.pi / (2 * PEAK) * np.cos(np.pi * z / (2 * PEAK))


def density_and_log_rate(profile, z):
    if profile == "constant":
        return np.ones_like(z), np.zeros_like(z)
    if profile == "linear":
        return 1 - 0.1*z, -0.1 / (1 - 0.1*z)
    if profile == "exponential":
        return np.exp(-0.2*z), np.full_like(z, -0.2)
    raise ValueError(f"unknown density profile: {profile}")


def radial_amplitude(profile, z):
    integral = quad(
        lambda value: (SURFACE + value) * density_and_log_rate(profile, value)[0]
        * horizontal_amplitude(value), 0, z, epsabs=1e-13, epsrel=1e-13,
    )[0]
    return 2 * integral / ((SURFACE + z)**2 * density_and_log_rate(profile, z)[0])


def continuum_reference(profile, mu):
    radius = SURFACE + HEIGHT
    _, log_rate = density_and_log_rate(profile, HEIGHT)
    a, b = horizontal_amplitude(HEIGHT), radial_amplitude(profile, HEIGHT)
    da = horizontal_rate(HEIGHT)
    db = 2*a/radius - (2/radius + log_rate)*b
    shear = da + (b - a)/radius
    h = compact_mollifier_responses(SCALE, 4)
    g = h**2
    p2, p3 = (3*mu**2 - 1)/2, (5*mu**3 - 3*mu)/2
    mean1 = g[1] * mu
    mean2 = (1 + 2*g[2]*p2) / 3
    mean3 = (3*g[1]*mu + 2*g[3]*p3) / 5
    mean_dot = mu * (1 + 2*g[2]) / 3
    e1 = (2 - mu**2)*mean1 - 2*mean_dot - mean3 + 2*mu*mean2
    e2 = mean3 - 2*mu*mean2 + mu**2*mean1
    e3 = mean1 - mu - mean3 + 2*mu*mean2 - mean_dot + mu*g[1] - mu**2*mean1
    s2 = mean2 - 2*mu*mean1 + mu**2
    s3 = mean3 - 3*mu*mean2 + 3*mu**2*mean1 - mu**3
    horizontal_structure = 2 - 2*g[1] - s2
    cross = (mean_dot - mu*g[1] - mu*(mean2 - mu*mean1)
             - (1 - mu**2)*(mean1 - mu))
    increment_total = -0.5 * (a*a*(b-a)/radius*e1 + b*b*db*e2 + shear*a*b*e3)
    increment_normal = -0.25*b*b * (
        (3*db + (2/radius + log_rate)*b)*s3 + (3*db + log_rate*b)*mu*s2)
    flux = e1 - mu*horizontal_structure
    horizontal_mixed = -0.25 * (
        -2*a/radius*b*b*e2 + 2*b*mu/radius*b*b*s2
        - 2*a*a*b/radius*cross + 2*a*b*b/radius*e3)
    vertical_mixed = -0.25 * (
        (db*a*a + 2*b*a*da)*flux + db*mu*a*a*horizontal_structure
        + 2*a*b*da*cross + 2/radius*b*a*a*flux
        + log_rate*b*a*a*(flux + mu*horizontal_structure))
    alpha, beta = (1 - h[2])/3, h[2] - h[1]**2
    les_normal = -h[1]*mu*b*b*(alpha + beta*mu**2)*db
    les_mixed = -h[1]*mu*a*b*beta*(1 - mu**2)*shear
    les_total = (-h[1]*mu*a*a*(2*alpha + beta*(1 - mu**2))*(b - a)/radius
                 + les_normal + les_mixed)
    return np.stack((increment_total, increment_normal, horizontal_mixed + vertical_mixed)), \
        np.stack((les_total, les_normal, les_mixed))


def velocity_case(profile, nlat, step):
    nlon = 2 * (nlat - 1)
    latitude = np.linspace(-np.pi/2, np.pi/2, nlat)
    longitude = np.arange(nlon) * 2*np.pi/nlon
    lat, _ = np.meshgrid(latitude, longitude, indexing="ij")
    mu = np.sin(lat)
    z = HEIGHT + np.array([-step, 0., step])
    a = horizontal_amplitude(z)
    b = np.array([radial_amplitude(profile, value) for value in z])
    v = a[:, None, None] * np.cos(lat)[None]
    w = b[:, None, None] * mu[None]
    u = np.zeros_like(v)
    density = density_and_log_rate(profile, z)[0]
    return (latitude, longitude, SURFACE + z, z, density, None, u, v, w, SCALE), mu


@pytest.mark.parametrize("profile", ["constant", "linear", "exponential"])
@pytest.mark.parametrize("degree", [8, 12, 16])
def test_anelastic_poloidal_radial_transfer_and_vertical_refinement(profile, degree):
    _, mu = velocity_case(profile, 25, 0.04)
    expected = continuum_reference(profile, mu)
    assert all(np.all(np.max(np.abs(reference), axis=(1, 2)) > 1e-6) for reference in expected)
    errors = []
    for step in (0.04, 0.02):
        args, _ = velocity_case(profile, 25, step)
        options = dict(lmax=degree, coordinate_type="height", fluid="anelastic", atmosphere="deep")
        increment = calculate_increment(*args, **options)[..., [0, 3, 4]]
        les = calculate_les(*args, **options)[0][..., [0, 3, 4]]
        errors.append(np.array([
            np.max(np.abs(actual - np.moveaxis(reference, 0, -1)), axis=(0, 1))
            for actual, reference in zip((increment, les), expected)
        ]))
    assert np.all(errors[1] < 0.26 * errors[0])
    assert np.max(errors[1][0]) < 3e-7
    assert np.max(errors[1][1]) < 1e-8


@pytest.mark.parametrize("profile", ["constant", "linear", "exponential"])
def test_anelastic_fft_and_pairwise_converge_to_analytic_components(profile):
    options = dict(coordinate_type="height", fluid="anelastic", atmosphere="deep",
                   quadrature_tolerance=0.1)
    errors = []
    for nlat in (17, 65):
        args, mu = velocity_case(profile, nlat, 0.02)
        row, col = 3 * (nlat - 1) // 4, 0
        increment, les = (reference[:, row, col] for reference in continuum_reference(profile, mu))
        pairwise = PairwiseMap(*args, **options)
        values = (
            (fft_increment(*args, **options)[0][row, col, [0, 3, 4]], increment),
            (pairwise.increment_at(row, col, decomposition=True)[0][[0, 3, 4]], increment),
            (fft_les(*args, **options)[0][row, col, [0, 3, 4]], les),
            (pairwise.les_at(row, col, decomposition=True)[0][[0, 3, 4]], les),
        )
        errors.append(np.stack([np.abs(actual - reference) for actual, reference in values]))
    assert np.all(errors[1] < 0.5 * errors[0])
    assert np.max(errors[1]) < 1e-6

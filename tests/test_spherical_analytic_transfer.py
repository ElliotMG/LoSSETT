"""Independent references for spherical toroidal and poloidal manufactured flows."""

import numpy as np
import pytest
from scipy.integrate import quad

from lossett.calc.harmonic_increment_filter import calculate_increment as harmonic_increment
from lossett.calc.harmonic_les_filter import calculate_les as harmonic_les
from lossett.calc.spherical_fft_increment_filter import calculate_increment as fft_increment
from lossett.calc.spherical_fft_les_filter import calculate_les as fft_les
from lossett.calc.spherical_pairwise_filter import PairwiseMap


def responses(scale):
    def integral(degree):
        def integrand(theta):
            profile = np.exp(-1 / (1 - (theta / (2 * scale))**2))
            return profile * np.sin(theta) * np.polynomial.legendre.Legendre.basis(degree)(np.cos(theta))

        return quad(integrand, 0, 2 * scale, epsabs=1e-13, epsrel=1e-13)[0]

    h = np.array([integral(degree) for degree in range(5)])
    return h / h[0]


def toroidal_case(nlat, scale):
    nlon = 2 * (nlat - 1)
    latitude = np.linspace(-np.pi / 2, np.pi / 2, nlat)
    longitude = np.arange(nlon) * 2 * np.pi / nlon
    lat, lon = np.meshgrid(latitude, longitude, indexing="ij")
    x = np.cos(lat) * np.cos(lon)
    y = np.cos(lat) * np.sin(lon)
    z = np.sin(lat)
    amplitude, radius = 0.9, 10.
    u = -amplitude * np.cos(2 * lat) * np.cos(lon)
    v = -amplitude * np.sin(lat) * np.sin(lon)
    u, v = (np.broadcast_to(field, (3, *field.shape)) for field in (u, v))
    w = np.zeros_like(u)
    args = (latitude, longitude, [9.9, 10., 10.1], [-0.1, 0., 0.1], None, None, u, v, w, scale)
    return args, amplitude, radius, y * (x*x - z*z)


def poloidal_case(nlat, scale):
    nlon = 2 * (nlat - 1)
    latitude = np.linspace(-np.pi / 2, np.pi / 2, nlat)
    longitude = np.arange(nlon) * 2 * np.pi / nlon
    lat, _ = np.meshgrid(latitude, longitude, indexing="ij")
    amplitude, radius = 0.9, 10.
    v = np.broadcast_to(amplitude * np.cos(lat), (3, *lat.shape))
    zero = np.zeros_like(v)
    args = (latitude, longitude, [9.9, 10., 10.1], [-0.1, 0., 0.1], None, None, zero, v, zero, scale)
    return args, amplitude, radius, np.sin(lat)


def poloidal_references(mu, amplitude, radius, h, g):
    p2 = (3*mu**2 - 1) / 2
    les = amplitude**3 * h[1]*mu / radius * (2*(1 - h[2]*p2)/3 - h[1]**2*(1 - mu**2))
    increment = amplitude**3 * mu / radius * (
        7*g[1]/5 - 2*g[2] + 3*g[3]/5 + mu**2*(-g[1] + 2*g[2] - g[3])
    )
    return les, increment


@pytest.mark.parametrize("scale", [0.35, 0.7])
@pytest.mark.parametrize("degree", [8, 12, 16])
def test_toroidal_harmonic_transfers_match_closed_form(scale, degree):
    args, amplitude, radius, field = toroidal_case(2 * degree + 1, scale)
    options = dict(lmax=degree, coordinate_type="height", fluid="boussinesq", atmosphere="deep")
    h = responses(scale)
    les = -amplitude**3 * h[2] / radius * ((3*h[2] + 4*h[4]) / 7 - h[2]**2) * field
    assert np.max(np.abs(les)) > 1e-6
    actual_les = harmonic_les(*args, **options)[0]
    np.testing.assert_allclose(actual_les[..., 0], les, rtol=0, atol=1e-11)
    for relation in ("same", "matched"):
        g = h if relation == "same" else h**2
        expected = amplitude**3 / (2*radius) * ((5*g[2] + 2*g[4]) / 7 - g[3]) * field
        assert np.max(np.abs(expected)) > 1e-6
        actual = harmonic_increment(*args, kernel_relationship=relation, **options)
        np.testing.assert_allclose(actual[..., 0], expected, rtol=0, atol=1e-11)
        np.testing.assert_allclose(actual[..., 1], expected / 2, rtol=0, atol=1e-11)
        np.testing.assert_allclose(actual[..., 2], expected / 2, rtol=0, atol=1e-11)
        np.testing.assert_allclose(actual[..., 3:], 0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual_les[..., 3:], 0, rtol=0, atol=1e-12)


def test_toroidal_fft_and_pairwise_converge_to_closed_form():
    scale = 0.55
    h = responses(scale)
    g = h**2
    options = dict(coordinate_type="height", fluid="boussinesq", atmosphere="deep",
                   quadrature_tolerance=0.1)
    errors = {"fft_les": [], "pairwise_les": [], "fft_increment": [], "pairwise_increment": []}
    for nlat in (17, 65):
        args, amplitude, radius, field = toroidal_case(nlat, scale)
        row, col = (nlat - 1) // 2, (2 * (nlat - 1)) // 8
        les = -amplitude**3 * h[2] / radius * ((3*h[2] + 4*h[4]) / 7 - h[2]**2) * field[row, col]
        inc = amplitude**3 / (2*radius) * ((5*g[2] + 2*g[4]) / 7 - g[3]) * field[row, col]
        fft_l = fft_les(*args, **options)[0][row, col, 0]
        fft_i = fft_increment(*args, **options)[0][row, col, 0]
        pairwise = PairwiseMap(*args, **options)
        pair_l = pairwise.les_at(row, col, decomposition=True)[0][0]
        pair_i = pairwise.increment_at(row, col, decomposition=True)[0][0]
        for name, actual, expected in (("fft_les", fft_l, les), ("pairwise_les", pair_l, les),
                                       ("fft_increment", fft_i, inc), ("pairwise_increment", pair_i, inc)):
            assert abs(expected) > 1e-6
            errors[name].append(abs((actual - expected) / expected))
    for name, (coarse, fine) in errors.items():
        assert fine < coarse * 0.3, (name, coarse, fine)
        assert fine < 0.003, (name, fine)


@pytest.mark.parametrize("scale", [0.35, 0.7])
@pytest.mark.parametrize("degree", [8, 12, 16])
def test_poloidal_harmonic_transfers_match_closed_form(scale, degree):
    args, amplitude, radius, mu = poloidal_case(2 * degree + 1, scale)
    options = dict(lmax=degree, coordinate_type="height", fluid="boussinesq", atmosphere="deep")
    h = responses(scale)
    les, _ = poloidal_references(mu, amplitude, radius, h, h)
    assert np.max(np.abs(les)) > 1e-6
    np.testing.assert_allclose(harmonic_les(*args, **options)[0][..., 0], les, rtol=0, atol=1e-11)
    for relation in ("same", "matched"):
        g = h if relation == "same" else h**2
        _, increment = poloidal_references(mu, amplitude, radius, h, g)
        assert np.max(np.abs(increment)) > 1e-6
        actual = harmonic_increment(*args, kernel_relationship=relation, **options)
        np.testing.assert_allclose(actual[..., 0], increment, rtol=0, atol=1e-11)
        np.testing.assert_allclose(actual[..., 3:], 0, rtol=0, atol=1e-12)


def test_poloidal_fft_and_pairwise_converge_to_closed_form():
    scale = 0.55
    h = responses(scale)
    options = dict(coordinate_type="height", fluid="boussinesq", atmosphere="deep",
                   quadrature_tolerance=0.1)
    errors = {"fft_les": [], "pairwise_les": [], "fft_increment": [], "pairwise_increment": []}
    for nlat in (17, 65):
        args, amplitude, radius, mu = poloidal_case(nlat, scale)
        row, col = 3 * (nlat - 1) // 4, 0
        les, inc = poloidal_references(mu[row, col], amplitude, radius, h, h**2)
        fft_l = fft_les(*args, **options)[0][row, col, 0]
        fft_i = fft_increment(*args, **options)[0][row, col, 0]
        pairwise = PairwiseMap(*args, **options)
        pair_l = pairwise.les_at(row, col, decomposition=True)[0][0]
        pair_i = pairwise.increment_at(row, col, decomposition=True)[0][0]
        for name, actual, expected in (("fft_les", fft_l, les), ("pairwise_les", pair_l, les),
                                       ("fft_increment", fft_i, inc), ("pairwise_increment", pair_i, inc)):
            assert abs(expected) > 1e-6
            errors[name].append(abs((actual - expected) / expected))
    for name, (coarse, fine) in errors.items():
        assert fine < coarse * 0.3, (name, coarse, fine)
        assert fine < 0.0002, (name, fine)

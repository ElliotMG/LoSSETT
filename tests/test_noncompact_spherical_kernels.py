import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import eval_jacobi

from experiments.group_filter.noncompact_cutoff_mass import cutoff_tail_fraction
from lossett.calc.harmonic_vector_filter import _gaussian_scalar_multipliers
from lossett.filtering.group_kernels import (
    _heat_scalar_density, heat_fiber_moments, noncompact_les_fiber_moments, noncompact_matched_fiber_moments,
    noncompact_matched_fiber_table, noncompact_matched_scalar,
)


@pytest.mark.parametrize("kernel", ["gaussian", "heat"])
def test_cutoff_tail_approaches_planar_limit(kernel):
    actual = cutoff_tail_fraction(kernel, effective_radius_km=100., multiplier=2.)
    np.testing.assert_allclose(actual, np.exp(-4), rtol=0.001, atol=0)


def test_cutoff_tail_is_zero_when_cutoff_covers_sphere():
    assert cutoff_tail_fraction("gaussian", effective_radius_km=4000., multiplier=6.) == 0.


@pytest.mark.parametrize("scale", [0.001, 0.02, 0.2, 0.4, 1.])
def test_heat_scalar_density_matches_independent_group_fiber_quadrature(scale):
    mu = np.cos(np.array([0., scale, 2 * scale, min(6 * scale, np.pi), np.pi]))
    expected = heat_fiber_moments(mu, scale**2)[0]
    actual = _heat_scalar_density(mu, scale**2)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-13 * expected[0])


def test_heat_scalar_density_without_optional_acceleration(monkeypatch):
    from lossett.filtering import group_kernels

    group_kernels._heat_series_evaluator.cache_clear()
    try:
        monkeypatch.setattr(group_kernels, "find_spec", lambda name: None)
        assert group_kernels._heat_series_evaluator() is np.polynomial.legendre.legval
        mu = np.cos(np.array([[0., 0.1, 0.4], [0.8, 1.2, 1.6]]))
        expected = heat_fiber_moments(mu, 0.2**2)[0]
        np.testing.assert_allclose(_heat_scalar_density(mu, 0.2**2), expected, atol=2e-13 * expected[0, 0])
    finally:
        group_kernels._heat_series_evaluator.cache_clear()


def test_accelerated_heat_series_preserves_shapes_and_numpy_values():
    pytest.importorskip("numba")
    from lossett.filtering._heat_numba import legendre_series

    degree = 198
    orders = np.arange(degree + 1)
    coefficients = (2 * orders + 1) * np.exp(-0.031**2 * orders * (orders + 1)) / (4 * np.pi)
    for mu in (np.array(1.), np.cos(np.linspace(0, 0.3, 33))[::2], np.empty((0, 3))):
        actual = legendre_series(np.ascontiguousarray(mu.ravel()), coefficients).reshape(mu.shape)
        expected = np.polynomial.legendre.legval(mu, coefficients)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-13)


def _spectral_fiber_reference(mu, coefficients):
    degree = len(coefficients) - 1
    half = (1 + mu) / 2
    expected = [np.polynomial.legendre.legval(mu, coefficients)]
    for spin in (1, 2):
        orders = np.arange(degree + 1 - spin)
        expected.append(half**spin * np.array([
            coefficients[spin:] @ eval_jacobi(orders, 0, 2 * spin, x) for x in mu
        ]))
    return expected


@pytest.mark.parametrize("kernel", ["gaussian", "heat"])
@pytest.mark.parametrize("cutoff_multiplier", [None, 2.])
def test_noncompact_les_moments_match_endpoint_quadrature(kernel, cutoff_multiplier):
    scale = 0.4
    cutoff = np.pi if cutoff_multiplier is None else min(2 * scale * cutoff_multiplier, np.pi)
    lower = np.cos(cutoff)

    def profile(mu):
        if kernel == "gaussian":
            return np.exp(-(np.arccos(np.clip(mu, -1, 1)) / (2 * scale))**2)
        return float(heat_fiber_moments(np.asarray(mu), scale**2)[0])

    normalization = 2 * np.pi * quad(profile, lower, 1, epsabs=1e-13)[0]
    mu = np.array([-1., -0.5, 0.3, 0.9, 1.])
    expected = np.zeros((3, len(mu)))
    for i, x in enumerate(mu):
        if x < lower:
            continue
        g = profile(x) / normalization
        expected[0, i] = g
        if x == -1:
            continue
        integral = quad(profile, lower, x, epsabs=1e-13)[0] / normalization
        weighted = quad(lambda y: profile(y) * (1 + 2 * y - x), lower, x, epsabs=1e-13)[0] / normalization
        h = g - integral / (1 + x)
        expected[1, i] = h
        expected[2, i] = h - 3 * weighted / (1 + x)**2
    actual = noncompact_les_fiber_moments(mu, scale, kernel=kernel, cutoff_multiplier=cutoff_multiplier)
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-11)


@pytest.mark.parametrize("cutoff_multiplier", [0., -1., np.nan, np.inf])
def test_noncompact_les_moments_reject_invalid_cutoff(cutoff_multiplier):
    with pytest.raises(ValueError, match="cutoff"):
        noncompact_les_fiber_moments(np.array([1.]), 0.4, kernel="gaussian",
                                     cutoff_multiplier=cutoff_multiplier)


def test_full_sphere_gaussian_moments_resolve_narrow_peak():
    scale = 1e-4
    normalization = 2 * np.pi * quad(
        lambda theta: np.exp(-(theta / (2 * scale))**2) * np.sin(theta), 0, 24 * scale, epsabs=1e-20,
    )[0]
    mu = np.array([1., np.cos(2 * scale), np.cos(6 * scale), -1.])
    g, h, k = noncompact_les_fiber_moments(mu, scale, kernel="gaussian")
    np.testing.assert_allclose(g, np.exp(-(np.arccos(mu) / (2 * scale))**2) / normalization,
                               rtol=2e-9, atol=1e-12)
    assert np.isfinite(h).all() and np.isfinite(k).all()


@pytest.mark.parametrize("scale", [0.02, 0.4])
@pytest.mark.parametrize("cutoff_multiplier", [0.2, 2.])
def test_truncated_heat_moments_are_consistent_at_endpoint_cutoff(scale, cutoff_multiplier):
    edge = np.cos(2 * scale * cutoff_multiplier)
    g, h, k = noncompact_les_fiber_moments(np.array([edge]), scale, kernel="heat",
                                           cutoff_multiplier=cutoff_multiplier)
    np.testing.assert_allclose(h, g, rtol=2e-12, atol=0)
    np.testing.assert_allclose(k, g, rtol=2e-12, atol=0)


def test_heat_cutoff_normalization_resolves_narrow_kernel():
    mu = np.array([1.])
    full = noncompact_les_fiber_moments(mu, 0.001, kernel="heat")
    truncated = noncompact_les_fiber_moments(mu, 0.001, kernel="heat", cutoff_multiplier=1000.)
    np.testing.assert_allclose(truncated, full, rtol=1e-8, atol=0)


def test_truncated_heat_moments_near_antipodal_cutoff():
    scale = 0.4
    cutoff = np.pi - 0.001
    lower = np.cos(cutoff)
    mu = np.array([lower, -1 + 1e-6, -1 + 1e-5, -1 + 1e-4])

    def profile(x):
        return float(heat_fiber_moments(np.asarray(x), scale**2)[0])

    mass = 2 * np.pi * quad(profile, lower, 1, epsabs=1e-13)[0]
    expected = []
    for x in mu:
        g = profile(x) / mass
        integral = quad(profile, lower, x, epsabs=1e-20)[0] / mass
        weighted = quad(lambda y: profile(y) * (1 + 2 * y - x),
                        lower, x, epsabs=1e-25)[0] / mass
        h = g - integral / (1 + x)
        expected.append([g, h, h - 3 * weighted / (1 + x)**2])
    actual = noncompact_les_fiber_moments(
        mu, scale, kernel="heat", cutoff_multiplier=cutoff / (2 * scale),
    )
    np.testing.assert_allclose(actual, np.array(expected).T, rtol=2e-8, atol=1e-13)


@pytest.mark.parametrize("cutoff_multiplier", [None, 2.])
def test_matched_gaussian_scalar_is_spherical_convolution(cutoff_multiplier):
    scale, degree = 0.2, 4096
    theta = np.array([0.05, 0.3, 0.8, 1.2, 1.55, 1.6, 2.])
    response = _gaussian_scalar_multipliers(scale, degree, cutoff_multiplier=cutoff_multiplier)
    coefficients = (2 * np.arange(degree + 1) + 1) * response**2 / (4 * np.pi)
    expected = np.polynomial.legendre.legval(np.cos(theta), coefficients)
    actual = noncompact_matched_scalar(np.cos(theta), scale, kernel="gaussian",
                                       cutoff_multiplier=cutoff_multiplier)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=3e-9)
    if cutoff_multiplier is not None:
        assert actual[-1] == 0.


def test_matched_heat_scalar_matches_exact_heat_semigroup():
    mu = np.linspace(-1., 1., 9)
    actual = noncompact_matched_scalar(mu, 0.4, kernel="heat")
    expected = heat_fiber_moments(mu, 2 * 0.4**2)[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-13)


def test_matched_truncated_heat_scalar_matches_spectral_reference():
    scale, cutoff, degree = 0.2, 2., 1024
    nodes, weights = np.polynomial.legendre.leggauss(1200)
    theta = scale * cutoff * (nodes + 1)
    g = heat_fiber_moments(np.cos(theta), scale**2)[0]
    weighted = weights * np.sin(theta) * g
    response = weighted @ np.polynomial.legendre.legvander(np.cos(theta), degree)
    response /= response[0]
    coefficients = (2 * np.arange(degree + 1) + 1) * response**2 / (4 * np.pi)
    angles = np.array([0.1, 0.3, 0.8, 1.2, 1.55, 2.])
    expected = np.polynomial.legendre.legval(np.cos(angles), coefficients)
    actual = noncompact_matched_scalar(np.cos(angles), scale, kernel="heat", cutoff_multiplier=cutoff)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-8)
    assert actual[-1] == 0.


@pytest.mark.parametrize("scale", [0.001, 0.00001])
def test_matched_full_gaussian_approaches_planar_narrow_kernel(scale):
    theta = np.array([0., 2 * scale, 6 * scale])
    actual = noncompact_matched_scalar(np.cos(theta), scale, kernel="gaussian")
    planar = np.exp(-theta**2 / (8 * scale**2)) / (8 * np.pi * scale**2)
    np.testing.assert_allclose(actual, planar, rtol=1e-5, atol=0)


def test_matched_full_gaussian_handles_antipodal_separation():
    scale, degree = 0.7, 512
    response = _gaussian_scalar_multipliers(scale, degree)
    coefficients = (2 * np.arange(degree + 1) + 1) * response**2 / (4 * np.pi)
    mu = np.array([-1., -0.999, -0.5, 0., 1.])
    expected = np.polynomial.legendre.legval(mu, coefficients)
    actual = noncompact_matched_scalar(mu, scale, kernel="gaussian")
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-9)


def test_matched_truncated_gaussian_overlaps_at_antipode():
    scale, cutoff, degree = 0.4, 2.5, 4096
    response = _gaussian_scalar_multipliers(scale, degree, cutoff_multiplier=cutoff)
    coefficients = (2 * np.arange(degree + 1) + 1) * response**2 / (4 * np.pi)
    mu = np.cos(np.array([2., 2.8, np.pi]))
    expected = np.polynomial.legendre.legval(mu, coefficients)
    actual = noncompact_matched_scalar(mu, scale, kernel="gaussian", cutoff_multiplier=cutoff)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-8)
    assert actual[-1] > 0


@pytest.mark.parametrize("cutoff", [None, 2.])
def test_matched_gaussian_fiber_moments_match_spectral_reference(cutoff):
    scale, degree = 0.2, 4096
    angles = [0.3, 0.8, 1.55, 2., np.pi]
    if cutoff is None:
        angles.insert(0, 0.)
    mu = np.cos(angles)
    response = _gaussian_scalar_multipliers(scale, degree, cutoff_multiplier=cutoff)
    coefficients = (2 * np.arange(degree + 1) + 1) * response**2 / (4 * np.pi)
    expected = _spectral_fiber_reference(mu, coefficients)
    actual = noncompact_matched_fiber_moments(mu, scale, kernel="gaussian",
                                              cutoff_multiplier=cutoff)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=3e-8)


def test_matched_full_heat_fiber_moments_use_exact_semigroup():
    mu = np.linspace(-1., 1., 9)
    actual = noncompact_matched_fiber_moments(mu, 0.4, kernel="heat")
    expected = heat_fiber_moments(mu, 2 * 0.4**2)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-13)


def test_matched_truncated_heat_fiber_moments_match_spectral_reference():
    scale, cutoff, degree = 0.2, 2., 1024
    nodes, weights = np.polynomial.legendre.leggauss(1200)
    theta = scale * cutoff * (nodes + 1)
    profile = heat_fiber_moments(np.cos(theta), scale**2)[0]
    response = (weights * np.sin(theta) * profile) @ np.polynomial.legendre.legvander(
        np.cos(theta), degree,
    )
    response /= response[0]
    coefficients = (2 * np.arange(degree + 1) + 1) * response**2 / (4 * np.pi)
    mu = np.cos(np.array([0.4, 1.3, 1.6, 2.]))
    expected = _spectral_fiber_reference(mu, coefficients)
    actual = noncompact_matched_fiber_moments(mu, scale, kernel="heat", cutoff_multiplier=cutoff)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=3e-8)


def test_matched_gaussian_fiber_moments_near_antipode():
    scale, degree = 0.7, 512
    mu = np.array([-1., -1 + 1e-8, -1 + 1e-4])
    response = _gaussian_scalar_multipliers(scale, degree)
    coefficients = (2 * np.arange(degree + 1) + 1) * response**2 / (4 * np.pi)
    expected = _spectral_fiber_reference(mu, coefficients)
    actual = noncompact_matched_fiber_moments(mu, scale, kernel="gaussian")
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    assert actual[1][0] == actual[2][0] == 0.


def test_matched_truncated_gaussian_fiber_moments_overlap_at_antipode():
    scale, cutoff, degree = 0.4, 2.5, 4096
    mu = np.array([-1., -0.999, -0.5, 0.2])
    response = _gaussian_scalar_multipliers(scale, degree, cutoff_multiplier=cutoff)
    coefficients = (2 * np.arange(degree + 1) + 1) * response**2 / (4 * np.pi)
    expected = _spectral_fiber_reference(mu, coefficients)
    actual = noncompact_matched_fiber_moments(mu, scale, kernel="gaussian",
                                              cutoff_multiplier=cutoff)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=3e-8)


@pytest.mark.parametrize("kernel,scale,cutoff", [
    ("gaussian", 0.2, 2.),
    ("heat", 0.2, 2.),
    ("gaussian", 0.7, None),
    ("gaussian", 0.4, 2.5),
])
def test_matched_fiber_table_matches_direct_quadrature(kernel, scale, cutoff):
    support = np.pi if cutoff is None else min(4 * scale * cutoff, np.pi)
    angles = np.r_[0., support * np.array([0.031, 0.137, 0.267, 0.483, 0.716, 0.927, 0.997]),
                   support, min(support + 0.1, np.pi)]
    mu = np.cos(angles).reshape(2, 5)
    table = noncompact_matched_fiber_table(scale, kernel=kernel, cutoff_multiplier=cutoff,
                                           tolerance=1e-4)
    actual = table(mu)
    expected = noncompact_matched_fiber_moments(mu, scale, kernel=kernel, cutoff_multiplier=cutoff)
    peak = float(noncompact_matched_scalar(np.array([1.]), scale, kernel=kernel,
                                           cutoff_multiplier=cutoff)[0])
    assert all(value.shape == mu.shape for value in actual)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-4 * max(peak, 1.))
    if support < np.pi:
        assert all(value[-1, -1] == 0. for value in actual)


def test_matched_fiber_table_rejects_invalid_endpoints():
    table = noncompact_matched_fiber_table(0.4, kernel="heat")
    for mu in (np.nan, 1.1, -1.1):
        with pytest.raises(ValueError, match="mu"):
            table(np.array([mu]))


def test_full_heat_fiber_table_matches_exact_semigroup():
    mu = np.linspace(-1., 1., 11)
    table = noncompact_matched_fiber_table(0.4, kernel="heat")
    np.testing.assert_allclose(table(mu), heat_fiber_moments(mu, 2 * 0.4**2), rtol=1e-12, atol=1e-13)


def test_matched_fiber_table_reports_missing_spatial_dependency(monkeypatch):
    import builtins

    original_import = builtins.__import__

    def reject_scipy(name, *args, **kwargs):
        if name == "scipy.interpolate":
            raise ModuleNotFoundError("No module named 'scipy'", name="scipy")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_scipy)
    assert np.isfinite(noncompact_matched_fiber_table(0.41, kernel="heat")(np.array([1.]))[0]).all()
    with pytest.raises(ModuleNotFoundError, match=r"lossett\[spatial\]"):
        noncompact_matched_fiber_table(0.27, kernel="gaussian", cutoff_multiplier=2.)


def test_matched_fiber_table_resolves_narrow_kernel():
    scale, cutoff, tolerance = 0.02, 2., 1e-6
    angles = 4 * scale * cutoff * np.array([0., 0.001, 0.08, 0.213, 0.471, 0.699, 0.961, 0.999])
    mu = np.cos(angles)
    table = noncompact_matched_fiber_table(scale, kernel="gaussian",
                                           cutoff_multiplier=cutoff, tolerance=tolerance)
    actual = table(mu)
    expected = noncompact_matched_fiber_moments(mu, scale, kernel="gaussian",
                                                cutoff_multiplier=cutoff, tolerance=1e-9)
    peak = float(actual[0][0])
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance * peak)

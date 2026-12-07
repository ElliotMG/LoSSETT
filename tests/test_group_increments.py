import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss

import lossett.calc.group_increments as group_increments
from lossett.calc.group_filter import group_filter_shell
from lossett.calc.group_increments import (
    group_increment_grid,
    group_increment_shell,
    hydrostatic_radius,
    latlon_shell_fields,
    reconstruct_group_vertical,
    reconstruct_group_vertical_decomposition,
)
from lossett.filtering.group_kernels import (
    _heat_weight, _mollifier_spectral_coefficients, heat_fiber_moments, mollifier_fiber_moments,
    mollifier_fiber_moments_quadrature,
)


@pytest.mark.parametrize("time", [0.002, 0.1, 0.5])
def test_heat_moments_normalization_and_matched_scalar_multipliers(time):
    r"""Check \(2\pi\int g\,d\mu=1\) and \(m_\ell(G)=e^{-2t\ell(\ell+1)}\)."""
    mu, weights = leggauss(400 if time < 0.01 else 100)
    g, h, k = heat_fiber_moments(mu, 2 * time)
    np.testing.assert_allclose(2 * np.pi * weights @ g, 1, atol=2e-11)
    for degree in (1, 2, 4):
        coeff = np.zeros(degree + 1)
        coeff[-1] = 1
        response = 2 * np.pi * weights @ (g * np.polynomial.legendre.legval(mu, coeff))
        np.testing.assert_allclose(response, np.exp(-2 * time * degree * (degree + 1)), atol=2e-11)
    assert np.all(np.abs(h) <= g + 1e-12)
    assert np.all(np.abs(k) <= g + 1e-12)


def test_mollifier_matched_group_multipliers():
    r"""Check matched scalar multipliers \(m_\ell(G)=m_\ell(H)^2\) for \(G=H*H\)."""
    mu, weights = leggauss(128)
    scale = 0.6
    g, h, k = mollifier_fiber_moments(mu, scale)
    lower = np.cos(2 * scale)
    x = lower + (1 - lower) * (mu + 1) / 2
    profile = np.exp(-1 / (1 - (np.arccos(x) / (2 * scale))**2))
    for degree in (0, 1, 2, 4):
        coeff = np.zeros(degree + 1)
        coeff[-1] = 1
        h_response = weights @ (profile * np.polynomial.legendre.legval(x, coeff)) / (weights @ profile)
        g_response = 2 * np.pi * weights @ (g * np.polynomial.legendre.legval(mu, coeff))
        np.testing.assert_allclose(g_response, h_response**2, atol=1e-10)
    assert np.all(g >= -1e-12)
    assert np.all(np.abs(h) <= g + 1e-12)
    assert np.all(np.abs(k) <= g + 1e-12)


def test_mollifier_has_exact_compact_support_at_pilot_scale():
    r"""Check \(g=h=k=0\) outside \(4a\), and \(m_\ell(G)=m_\ell(H)^2\)."""
    scale = 1e6 / 6382758.772639869
    angles = np.array([0., 4 * scale - 0.01, 4 * scale + 0.01, np.pi])
    moments = mollifier_fiber_moments(np.cos(angles), scale)
    for moment in moments:
        np.testing.assert_array_equal(moment[2:], 0.)
    assert moments[0][0] > 0
    nodes, weights = leggauss(256)
    g, _, _ = mollifier_fiber_moments(nodes, scale)
    lower = np.cos(2 * scale)
    x = lower + (1 - lower) * (nodes + 1) / 2
    profile = np.exp(-1 / (1 - (np.arccos(x) / (2 * scale))**2))
    for degree in (0, 1, 4):
        coeff = np.zeros(degree + 1)
        coeff[-1] = 1
        h_response = weights @ (profile * np.polynomial.legendre.legval(x, coeff)) / (weights @ profile)
        g_response = 2 * np.pi * weights @ (g * np.polynomial.legendre.legval(nodes, coeff))
        np.testing.assert_allclose(g_response, h_response**2, atol=1e-10)


@pytest.mark.parametrize("scale,degree", [(1e6 / 6382758.772639869, 1024), (0.6, 512), (1.4, 512)])
def test_mollifier_moments_against_direct_fiber_quadrature(scale, degree):
    support_edge = np.cos(min(4 * scale, np.pi))
    mu = np.unique(np.array([
        -1., -1. + 1e-12, -0.5, 0., support_edge, min(support_edge + 1e-8, 1.), 0.9, 1.,
    ]))
    coeff = _mollifier_spectral_coefficients(scale, degree)
    summed = np.cumsum(coeff[::-1])[::-1]
    chebyshev = np.r_[summed[0], 2 * summed[1:]]
    psi = 2 * np.pi * np.arange(degree + 3) / (degree + 3)
    cosine = np.cos(psi)
    rotation_cosine = (1 + mu[:, None]) * (1 + cosine[None, :]) / 2 - 1
    weight = np.polynomial.chebyshev.chebval(rotation_cosine, chebyshev)
    reference = np.stack([
        np.mean(weight, axis=1),
        np.mean(weight * cosine, axis=1),
        np.mean(weight * (2 * cosine**2 - 1), axis=1),
    ]) / (4 * np.pi)
    actual = mollifier_fiber_moments(mu, scale)
    np.testing.assert_allclose(actual, reference, rtol=2e-10, atol=2e-10)


def test_mollifier_reuses_spectral_coefficients(monkeypatch):
    original = np.polynomial.legendre.leggauss
    counts = []

    def count_quadrature(n):
        counts.append(n)
        return original(n)

    monkeypatch.setattr(np.polynomial.legendre, "leggauss", count_quadrature)
    _mollifier_spectral_coefficients.cache_clear()
    try:
        mu = np.array([1., 0.9, 0.7, -0.5])
        first = mollifier_fiber_moments(mu, 0.5)
        initial_calls = len(counts)
        second = mollifier_fiber_moments(mu[::-1], 0.5)
        assert initial_calls > 0
        assert len(counts) == initial_calls
        for expected, actual in zip(first, second):
            np.testing.assert_array_equal(actual[::-1], expected)
    finally:
        _mollifier_spectral_coefficients.cache_clear()


def test_latlon_gradients_for_solid_rotation():
    lat = np.linspace(-1.2, 1.2, 129)
    lon = np.arange(128) * 2 * np.pi / 128
    u = np.broadcast_to(np.cos(lat)[:, None], (len(lat), len(lon)))
    zero = np.zeros_like(u)
    points, velocity, grad, gradw = latlon_shell_fields(lat, lon, u, zero, zero, radius=2.)
    expected = np.cross(np.array([0., 0., 1.]), points)
    np.testing.assert_allclose(velocity, expected, atol=1e-14)
    strain_twice = grad + np.swapaxes(grad, -1, -2)
    np.testing.assert_allclose(strain_twice[1:-1], 0, atol=3e-5)
    np.testing.assert_allclose(strain_twice, 0, atol=6e-5)
    np.testing.assert_array_equal(gradw, 0)


@pytest.mark.parametrize("nlat", [33, 65])
def test_polar_gradients_for_smooth_cartesian_velocity(nlat):
    lat = np.linspace(-np.pi / 2, np.pi / 2, nlat)
    lon = np.arange(64) * 2 * np.pi / 64
    lat2, lon2 = np.meshgrid(lat, lon, indexing="ij")
    normal = np.stack((np.cos(lat2) * np.cos(lon2), np.cos(lat2) * np.sin(lon2), np.sin(lat2)), axis=-1)
    east = np.stack((-np.sin(lon2), np.cos(lon2), np.zeros_like(lon2)), axis=-1)
    north = np.cross(normal, east)
    fixed = np.array([0.3, -0.5, 0.4])
    omega = np.array([-0.2, 0.1, 0.6])
    velocity = fixed + np.cross(omega, normal)
    u = np.sum(velocity * east, axis=-1)
    v = np.sum(velocity * north, axis=-1)
    w = np.sum(velocity * normal, axis=-1)
    points, actual_velocity, grad, gradw = latlon_shell_fields(lat, lon, u, v, w, radius=2.)
    np.testing.assert_allclose(actual_velocity, velocity, atol=1e-14)
    for i in (0, -1):
        p = np.eye(3) - np.outer(points[i, 0], points[i, 0])
        cross = np.cross(omega, np.eye(3)).T
        expected_grad = p @ cross @ p / 2 - np.dot(fixed, points[i, 0]) * p / 2
        expected_gradw = p @ fixed / 2
        np.testing.assert_allclose(grad[i], np.broadcast_to(expected_grad, grad[i].shape), atol=1e-14)
        np.testing.assert_allclose(gradw[i], np.broadcast_to(expected_gradw, gradw[i].shape), atol=1e-14)


def test_polar_fields_reject_inconsistent_vectors():
    lat = np.linspace(-np.pi / 2, np.pi / 2, 9)
    lon = np.arange(16) * 2 * np.pi / 16
    u = np.ones((lat.size, lon.size))
    with pytest.raises(ValueError, match="same Cartesian vector"):
        latlon_shell_fields(lat, lon, u, np.zeros_like(u), np.zeros_like(u), radius=1.)


def test_polar_gradient_converges_on_nonlinear_field():
    errors = []
    for nlat in (33, 65):
        lat = np.linspace(-np.pi / 2, np.pi / 2, nlat)
        lon = np.arange(64) * 2 * np.pi / 64
        lat2, lon2 = np.meshgrid(lat, lon, indexing="ij")
        n = np.stack((np.cos(lat2) * np.cos(lon2), np.cos(lat2) * np.sin(lon2), np.sin(lat2)), axis=-1)
        east = np.stack((-np.sin(lon2), np.cos(lon2), np.zeros_like(lon2)), axis=-1)
        north = np.cross(n, east)
        velocity = np.zeros_like(n)
        velocity[..., 0] = n[..., 0] * n[..., 2]
        u = np.sum(velocity * east, axis=-1)
        v = np.sum(velocity * north, axis=-1)
        w = np.sum(velocity * n, axis=-1)
        _, _, grad, _ = latlon_shell_fields(lat, lon, u, v, w, radius=1.)
        errors.append(abs(grad[-1, 0, 0, 0] - 1))
    assert 3.9 < errors[0] / errors[1] < 4.1


def test_hydrostatic_radius_constant_density():
    pressure = np.array([100., 90., 70.])
    np.testing.assert_allclose(hydrostatic_radius(pressure, [2., 2., 2.], 5., 10.), [10., 11., 13.])


def test_grid_rejects_underresolved_filter():
    points = np.concatenate((np.eye(3), -np.eye(3)))
    with pytest.raises(ValueError, match="under-resolves"):
        group_increment_grid(
            points, np.zeros((6, 3)), np.zeros((6, 3, 3)), np.zeros((6, 3)),
            np.full(6, 4 * np.pi / 6), radius=1., heat_time=0.001,
        )


@pytest.mark.parametrize("backend", ["numpy", "numba"])
@pytest.mark.parametrize("kernel", [{"heat_time": 0.3}, {"mollifier_scale": 0.6}])
def test_row_normalized_increments_use_raw_kernel_mass(backend, kernel):
    if backend == "numba":
        pytest.importorskip("numba")
    points = np.concatenate((np.eye(3), -np.eye(3)))
    velocity = np.array([[.2, .4, .6], [.3, -.1, .2], [.4, .3, -.2],
                         [-.2, .1, .5], [.1, -.4, .3], [-.3, -.2, .7]])
    weights = np.pi * np.array([.2, .3, .8, .2, .3, 2.2])
    grad = np.zeros((6, 3, 3))
    gradw = np.zeros((6, 3))
    kwargs = dict(radius=1., quadrature_tolerance=10, pair_backend=backend, **kernel)
    raw = group_increment_grid(points, velocity, grad, gradw, weights, **kwargs)
    row = group_increment_grid(points, velocity, grad, gradw, weights, normalization="row", **kwargs)
    np.testing.assert_allclose(row["kernel_mass"], raw["kernel_mass"])
    for key in ("horizontal", "structure", "vertical_flux"):
        np.testing.assert_allclose(row[key], raw[key] / raw["kernel_mass"], atol=1e-14)
    np.testing.assert_allclose(row["mixed_moment"], raw["mixed_moment"] / raw["kernel_mass"][:, None], atol=1e-14)
    single = group_increment_shell(
        points[0], velocity[0], points, velocity, grad, gradw, weights,
        radius=1., normalization="row", **kernel,
    )
    for key in row:
        np.testing.assert_allclose(single[key], row[key][0], atol=1e-14)


def test_row_normalization_rejects_zero_kernel_mass(monkeypatch):
    points = np.concatenate((np.eye(3), -np.eye(3)))
    monkeypatch.setattr(group_increments, "heat_fiber_moments", lambda mu, *_args, **_kwargs: (mu * 0,) * 3)
    with pytest.raises(ValueError, match="positive finite kernel mass"):
        group_increment_shell(
            points[0], np.zeros(3), points, np.zeros((6, 3)), np.zeros((6, 3, 3)),
            np.zeros((6, 3)), np.full(6, 4 * np.pi / 6),
            radius=1., heat_time=0.3, normalization="row",
        )


@pytest.mark.parametrize("kernel", [{"heat_time": 0.2}, {"mollifier_scale": 0.6}])
def test_cached_longitude_moments_match_reference(kernel):
    lat = np.linspace(-np.pi / 2, np.pi / 2, 3)
    lon = 0.37 + np.arange(4) * np.pi / 2
    lat2, lon2 = np.meshgrid(lat, lon, indexing="ij")
    points = np.stack((np.cos(lat2) * np.cos(lon2), np.cos(lat2) * np.sin(lon2), np.sin(lat2)), axis=-1)
    velocity = np.stack((points[..., 1] + 0.2, points[..., 2]**2, points[..., 0] - 0.3), axis=-1)
    projector = np.eye(3) - points[..., :, None] * points[..., None, :]
    grad = np.einsum("...ij,jk,...kl->...il", projector, np.diag([0.3, -0.5, 0.2]), projector)
    gradw = np.einsum("...ij,j->...i", projector, [0.2, -0.1, 0.4])
    weights = np.broadcast_to(np.array([1., 2., 1.])[:, None] * np.pi / 4, lat2.shape)
    args = (points, velocity, grad, gradw, weights)
    reference = group_increment_grid(*args, radius=2., quadrature_tolerance=1., **kernel)
    cached = group_increment_grid(*args, radius=2., quadrature_tolerance=1., cache_longitude_moments=True, **kernel)
    for key in reference:
        np.testing.assert_allclose(cached[key], reference[key], rtol=2e-12, atol=2e-12)
    for caching in (False, True):
        with pytest.raises(ValueError, match="under-resolves"):
            group_increment_grid(*args, radius=2., quadrature_tolerance=1e-8,
                                 cache_longitude_moments=caching, **kernel)


def test_cached_longitude_moments_reject_irregular_grid():
    lat, lon = np.meshgrid(np.linspace(-1, 1, 3), np.arange(4) * np.pi / 2, indexing="ij")
    points = np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)
    points[1, 1] = points[1, 0]
    with pytest.raises(ValueError, match="uniform global longitude"):
        group_increment_grid(
            points, np.zeros_like(points), np.zeros(points.shape + (3,)),
            np.zeros_like(points), np.full((3, 4), np.pi / 3),
            radius=1., heat_time=0.2, cache_longitude_moments=True,
        )


@pytest.mark.parametrize("scale", [np.pi / 8, 0.5, 1.0])
@pytest.mark.parametrize("cache", [False, True])
def test_compact_support_matches_full_grid(scale, cache, monkeypatch):
    lat, lon = np.meshgrid(np.linspace(-np.pi / 2, np.pi / 2, 5), 0.37 + np.arange(8) * np.pi / 4, indexing="ij")
    points = np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)
    velocity = np.stack((points[..., 1] + 0.2, points[..., 2]**2, points[..., 0] - 0.3), axis=-1)
    projector = np.eye(3) - points[..., :, None] * points[..., None, :]
    grad = np.einsum("...ij,jk,...kl->...il", projector, np.diag([0.3, -0.5, 0.2]), projector)
    gradw = np.einsum("...ij,j->...i", projector, [0.2, -0.1, 0.4])
    weights = np.full(lat.shape, 4 * np.pi / lat.size)
    args = (points, velocity, grad, gradw, weights)
    options = dict(radius=2., quadrature_tolerance=5., mollifier_scale=scale, cache_longitude_moments=cache)
    reference = group_increment_grid(*args, **options)
    sizes = []
    original = group_increments._group_increment_shell

    def record_targets(*args, **kwargs):
        sizes.append(len(args[2]))
        return original(*args, **kwargs)

    monkeypatch.setattr(group_increments, "_group_increment_shell", record_targets)
    subset = group_increment_grid(*args, compact_support=True, **options)
    assert len(sizes) == lat.size
    if 4 * scale < np.pi:
        assert max(sizes) < lat.size
    else:
        assert min(sizes) == lat.size
    for key in reference:
        np.testing.assert_allclose(subset[key], reference[key], rtol=2e-11, atol=2e-11)


def test_compact_support_validates_whole_grid_and_rejects_heat():
    lat, lon = np.meshgrid(np.linspace(-np.pi / 2, np.pi / 2, 5), np.arange(8) * np.pi / 4, indexing="ij")
    points = np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)
    velocity = np.zeros_like(points)
    grad = np.zeros(points.shape + (3,))
    weights = np.full(lat.shape, 4 * np.pi / lat.size)
    args = (points, velocity, grad, velocity.copy(), weights)
    with pytest.raises(ValueError, match="matched mollifier"):
        group_increment_grid(*args, radius=1., heat_time=0.2, compact_support=True)
    velocity[-1, 0] = np.nan
    with pytest.raises(ValueError, match="inputs must be finite"):
        group_increment_grid(*args, radius=1., mollifier_scale=0.5, compact_support=True)


def test_compact_support_reports_empty_selection():
    lat, lon = np.meshgrid(np.linspace(-np.pi / 2, np.pi / 2, 3), np.arange(4) * np.pi / 2, indexing="ij")
    points = (1 - 4e-11) * np.stack(
        (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1,
    )
    velocity = np.zeros_like(points)
    weights = np.full(lat.shape, 4 * np.pi / lat.size)
    with pytest.raises(ValueError, match="under-resolves.*no targets in support"):
        group_increment_grid(
            points, velocity, np.zeros(points.shape + (3,)), velocity, weights,
            radius=1., mollifier_scale=1e-8, compact_support=True, cache_longitude_moments=True,
        )


@pytest.mark.parametrize(
    "kernel,cache,compact,atmosphere",
    [
        ({"heat_time": 0.3}, False, False, "deep"),
        ({"heat_time": 0.3}, True, False, "shallow"),
        ({"mollifier_scale": 0.5}, False, True, "deep"),
        ({"mollifier_scale": 0.5}, True, True, "shallow"),
        ({"mollifier_scale": 1.0}, True, False, "deep"),
    ],
)
@pytest.mark.parametrize("normalization", ["none", "row"])
@pytest.mark.parametrize("decomposition", [False, True])
def test_numba_pair_backend_matches_numpy(kernel, cache, compact, atmosphere, normalization, decomposition):
    pytest.importorskip("numba")
    lat, lon = np.meshgrid(np.linspace(-np.pi / 2, np.pi / 2, 5), 0.37 + np.arange(8) * np.pi / 4, indexing="ij")
    points = np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)
    velocity = np.stack((points[..., 1] + 0.2, points[..., 2]**2, points[..., 0] - 0.3), axis=-1)
    projector = np.eye(3) - points[..., :, None] * points[..., None, :]
    grad = np.einsum("...ij,jk,...kl->...il", projector, np.diag([0.3, -0.5, 0.2]), projector)
    gradw = np.einsum("...ij,j->...i", projector, [0.2, -0.1, 0.4])
    weights = np.full(lat.shape, 4 * np.pi / lat.size)
    args = (points, velocity, grad, gradw, weights)
    options = dict(radius=2., quadrature_tolerance=5., atmosphere=atmosphere, normalization=normalization,
                   cache_longitude_moments=cache, compact_support=compact, decomposition=decomposition, **kernel)
    expected = group_increment_grid(*args, **options)
    actual = group_increment_grid(*args, pair_backend="numba", **options)
    for key in expected:
        np.testing.assert_allclose(actual[key], expected[key], rtol=2e-11, atol=2e-11)


def test_numba_pair_backend_rejects_invalid_inputs():
    pytest.importorskip("numba")
    points = np.array([[1., 0., 0.]])
    velocity = np.zeros((1, 3))
    grad = np.zeros((1, 3, 3))
    gradw = np.zeros((1, 3))
    weights = np.array([4 * np.pi])
    args = (points, velocity, grad, gradw, weights)
    options = dict(radius=2., heat_time=0.3, pair_backend="numba", quadrature_tolerance=5.)
    for changed, message in [
        ({"radius": 0.}, "radius must be positive"),
        ({"atmosphere": "invalid"}, "atmosphere must be"),
        ({"mollifier_scale": 0.5}, "specify exactly one"),
        ({"quadrature_tolerance": 1e-12}, "under-resolves"),
        ({"pair_backend": "invalid"}, "pair_backend must be"),
    ]:
        with pytest.raises(ValueError, match=message):
            group_increment_grid(*args, **(options | changed))
    invalid_velocity = velocity.copy()
    invalid_velocity[0, 0] = np.nan
    with pytest.raises(ValueError, match="inputs must be finite"):
        group_increment_grid(points, invalid_velocity, grad, gradw, weights, **options)
    with pytest.raises(ValueError, match="weights must be nonnegative"):
        group_increment_grid(points, velocity, grad, gradw, -weights, **options)


def test_shell_against_explicit_fiber_quadrature():
    x = np.array([0., 0., 1.])
    y = np.array([[0.6, 0, 0.8], [-0.8, 0, 0.6]])
    u = np.array([0.3, -0.5, 0.4])
    uy = np.array([[0.1, 0.7, -0.3], [0.5, -0.4, 0.9]])
    grad = np.array([np.diag([0., 1.2, 0.]), np.diag([0., -0.4, 0.])])
    gradw = np.array([[0., 0.2, 0.], [0., -0.6, 0.]])
    weights = np.array([2 * np.pi, 2 * np.pi])
    radius, time = 3., 0.2
    actual = group_increment_shell(
        x, u, y, uy, grad, gradw, weights, radius=radius, heat_time=time, decomposition=True,
    )
    psi = 2 * np.pi * np.arange(4096) / 4096
    c, s = np.cos(psi), np.sin(psi)
    wx = u @ x
    expected = dict(
        horizontal=0., structure=0., vertical_flux=0., mixed_moment=np.zeros(3),
        horizontal_isotropic=0., horizontal_deviatoric=0., horizontal_mixed=0.,
        structure_horizontal=0., structure_vertical=0., vertical_flux_normal=0., vertical_flux_mixed=0.,
    )
    cubic = np.zeros(3)
    for j in range(len(y)):
        e1 = np.array([y[j, 2], 0., -y[j, 0]])
        e2 = np.array([0., 1., 0.])
        wy = uy[j] @ y[j]
        vy = uy[j] - wy * y[j]
        p = u[0] * e1 + u[1] * e2
        rp = (c[:, None] * p + s[:, None] * np.cross(y[j], p))
        d = vy - rp
        dw = wy - wx
        q = np.sum(d * d, axis=1) + dw**2
        cos_rotation = (1 + y[j, 2]) * (1 + c) / 2 - 1
        weight = _heat_weight(cos_rotation, 2 * time) / (4 * np.pi)
        projection = np.eye(3) - np.outer(y[j], y[j])
        strain = (grad[j] + grad[j].T) / 2 + wy * projection / radius
        b = gradw[j] - vy / radius
        horizontal = (np.trace(grad[j]) + 2 * wx / radius) * q
        horizontal += 2 * np.einsum("ni,ij,nj->n", d, strain, d) + 2 * dw * (d @ b)
        qh = np.sum(d * d, axis=1)
        divh = np.trace(grad[j]) + 2 * wx / radius
        strainh = (grad[j] + grad[j].T) / 2 + wx * projection / radius
        iso = divh * qh / 2 + np.einsum("ni,ij,nj->n", d, strainh, d)
        mixed = divh * dw**2 + 2 * dw * np.sum(d * (gradw[j] - rp / radius), axis=1)
        d_unrotated = c[:, None] * d - s[:, None] * np.cross(y[j], d)
        back = np.stack((d_unrotated @ e1, d_unrotated @ e2, np.full(len(psi), dw)), axis=1)
        expected["horizontal"] -= weights[j] * np.mean(weight * horizontal) / 4
        expected["structure"] += weights[j] * np.mean(weight * q)
        expected["vertical_flux"] += weights[j] * np.mean(weight * dw * q)
        expected["mixed_moment"] += weights[j] * np.mean((weight * dw)[:, None] * back, axis=0)
        cubic += weights[j] * np.mean((weight * q)[:, None] * back, axis=0)
        expected["horizontal_isotropic"] -= weights[j] * np.mean(weight * iso) / 4
        expected["horizontal_deviatoric"] -= weights[j] * np.mean(weight * iso) / 4
        expected["horizontal_mixed"] -= weights[j] * np.mean(weight * mixed) / 4
        expected["structure_horizontal"] += weights[j] * np.mean(weight * qh)
        expected["structure_vertical"] += weights[j] * np.mean(weight * dw**2)
        expected["vertical_flux_normal"] += weights[j] * np.mean(weight * dw**3)
        expected["vertical_flux_mixed"] += weights[j] * np.mean(weight * dw * qh)
    for key in expected:
        np.testing.assert_allclose(actual[key], expected[key], rtol=2e-12, atol=2e-12)
    zeros = np.zeros((len(y), 3, 3))
    squared = np.sum(uy**2, axis=1)
    group = group_filter_shell(x, y, uy, uy[:, :, None] * uy[:, None, :], weights,
                               heat_time=2*time, quadrature_tolerance=100)
    scalar = group_filter_shell(x, y, squared[:, None] * y, zeros, weights,
                                heat_time=2*time, quadrature_tolerance=100)["vector"] @ x
    third = group_filter_shell(x, y, squared[:, None] * uy, zeros, weights,
                               heat_time=2*time, quadrature_tolerance=100)["vector"]
    filtered_u = group["vector"]
    expanded = (third - u * scalar - 2 * group["tensor"] @ u + 2 * u * (u @ filtered_u)
                + (u @ u) * filtered_u - group["kernel_mass"] * (u @ u) * u)
    np.testing.assert_allclose(expanded, cubic, rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(
        sum(actual[k] for k in ("horizontal_isotropic", "horizontal_deviatoric", "horizontal_mixed")),
        actual["horizontal"], atol=2e-12,
    )
    rotation, _ = np.linalg.qr(np.random.default_rng(42).normal(size=(3, 3)))
    rotated = group_increment_shell(
        rotation @ x, rotation @ u, y @ rotation.T, uy @ rotation.T,
        rotation @ grad @ rotation.T, gradw @ rotation.T, weights,
        radius=radius, heat_time=time, decomposition=True,
    )
    for key in expected:
        target = rotation @ actual[key] if key == "mixed_moment" else actual[key]
        np.testing.assert_allclose(rotated[key], target, atol=2e-12)


def test_vertical_decomposition_against_independent_target_derivatives():
    x = np.array([0., 0., 1.])
    y = np.array([[0.6, 0., 0.8], [-0.8, 0., 0.6]])
    weights = np.array([2 * np.pi, 2 * np.pi])
    grad = np.zeros((2, 3, 3))
    gradw = np.zeros((2, 3))
    radius = 3.
    h_rho = 0.12

    def origin(r):
        return np.array([0.3 + 0.2*r, -0.5 + 0.1*r, 0.4 - 0.15*r])

    def targets(r):
        return np.array([[0.1 + 0.1*r, 0.7 - 0.2*r, -0.3 + 0.3*r],
                         [0.5 - 0.2*r, -0.4 + 0.15*r, 0.9 + 0.1*r]])

    def sample(r, fixed_origin=None):
        return group_increment_shell(
            x, origin(r) if fixed_origin is None else fixed_origin, y, targets(r), grad, gradw, weights,
            radius=r, heat_time=0.2, decomposition=True,
        )

    def direct(step):
        u = origin(radius)
        center = sample(radius, u)
        # Density derivatives act on the target radial mass flux, not on dw alone.
        def weighted_flux(r, key):
            wy = targets(r) @ y.T
            wy = np.diag(wy)
            # Compute the target-mass correction separately for each endpoint.
            total = 0.
            for j in range(len(y)):
                moment = group_increment_shell(
                    x, u, y, targets(r), grad, gradw,
                    np.where(np.arange(len(y)) == j, 4 * np.pi, 0.),
                    radius=r, heat_time=0.2, decomposition=True,
                )
                mass_delta = np.exp(h_rho * (r - radius)) * wy[j] - u @ x
                total += 0.5 * mass_delta * moment[key]
            return total

        return {
            "vertical_normal": -0.25 * (
                (weighted_flux(radius + step, "structure_vertical")
                 - weighted_flux(radius - step, "structure_vertical")) / (2 * step)
                + 2 * center["vertical_flux_normal"] / radius
            ),
            "vertical_mixed": -0.25 * (
                (weighted_flux(radius + step, "structure_horizontal")
                 - weighted_flux(radius - step, "structure_horizontal")) / (2 * step)
                + 2 * center["vertical_flux_mixed"] / radius
            ),
        }

    target = direct(1e-5)
    errors = []
    for step in (0.04, 0.02, 0.01):
        levels = radius + step * np.arange(-2, 3)
        results = [sample(r) for r in levels]
        parts = reconstruct_group_vertical_decomposition(
            levels, levels, x, np.array([origin(r) for r in levels]),
            np.array([s["structure_horizontal"] for s in results]),
            np.array([s["structure_vertical"] for s in results]),
            np.array([s["vertical_flux_normal"] for s in results]),
            np.array([s["vertical_flux_mixed"] for s in results]),
            np.array([s["mixed_moment"] for s in results]),
            fluid="anelastic", reference_density=np.exp(h_rho * levels),
        )
        total = reconstruct_group_vertical(
            levels, levels, x, np.array([origin(r) for r in levels]),
            np.array([s["structure"] for s in results]),
            np.array([s["vertical_flux"] for s in results]),
            np.array([s["mixed_moment"] for s in results]),
            fluid="anelastic", reference_density=np.exp(h_rho * levels),
        )
        np.testing.assert_allclose(parts["vertical_normal"] + parts["vertical_mixed"], total, atol=1e-13)
        errors.append(max(abs(parts[key][2] - target[key]) for key in target))
    assert errors[1] < errors[0] / 3.9
    assert errors[2] < errors[1] / 3.9


def test_spherical_increment_flat_projector_limit(monkeypatch):
    from lossett.calc.cartesian_filter import increment_moments

    rng = np.random.default_rng(814)
    x = np.array([0., 0., 1.])
    y = np.broadcast_to(x, (9, 3)).copy()
    velocity = rng.normal(size=(3, 3, 3))
    gradient = rng.normal(size=(3, 3, 3, 3))
    gradient[..., :, 2] = 0.
    tangential_gradient = gradient.copy()
    tangential_gradient[..., 2, :] = 0.
    gradw = gradient[..., 2, :]
    weights = np.full(9, 4 * np.pi / 9)
    monkeypatch.setattr(
        group_increments, "heat_fiber_moments",
        lambda mu, *_args, **_kwargs: (np.ones_like(mu) / (4 * np.pi),) * 3,
    )
    spherical = group_increment_shell(
        x, velocity[0, 0], y, velocity.reshape(9, 3), tangential_gradient.reshape(9, 3, 3),
        gradw.reshape(9, 3), weights, radius=1., heat_time=0.2, atmosphere="shallow",
        decomposition=True,
    )
    cartesian = increment_moments(
        velocity, gradient, (0, 0), np.full((3, 3), 1 / 9),
        density_log_gradient=0., decomposition=True,
    )
    for key in ("horizontal_isotropic", "horizontal_deviatoric"):
        np.testing.assert_allclose(spherical[key], cartesian["decomposition"][key], atol=1e-14)
    np.testing.assert_allclose(spherical["horizontal_mixed"], cartesian["decomposition"]["mixed"], atol=1e-14)


def test_group_decomposition_converges_to_cartesian_gaussian_limit():
    from numpy.polynomial.hermite import hermgauss
    from lossett.calc.cartesian_filter import increment_moments

    jac = np.array([[0.2, 0.1, 0.3], [-0.1, 0.15, -0.2], [0.4, 0.15, 0.25]])
    u0 = np.array([0.7, -0.4, 0.3])
    origin = np.array([0., 0., 1.])
    h_rho = -0.07
    nodes, weights = hermgauss(15)
    positions = np.sqrt(2) * nodes
    weights = weights / np.sqrt(np.pi)
    xx, yy = np.meshgrid(positions, positions, indexing="ij")
    displacement = np.stack((xx, yy, np.zeros_like(xx)), axis=-1)
    velocity = u0 + np.einsum("ij,...j->...i", jac, displacement)
    gradient = np.broadcast_to(jac, (15, 15, 3, 3))
    kernel = np.roll(np.outer(weights, weights), (-7, -7), axis=(0, 1))
    expected = increment_moments(
        velocity, gradient, (7, 7), kernel, density_log_gradient=h_rho, decomposition=True,
    )["decomposition"]
    errors = []
    for radius in (6., 12., 24.):
        roots, quadrature = leggauss(28)
        cut = 8 / radius
        theta = (roots + 1) * cut / 2
        theta_weights = quadrature * cut / 2
        roots, quadrature = leggauss(24)
        theta = np.r_[theta, cut + (roots + 1) * (np.pi - cut) / 2]
        theta_weights = np.r_[theta_weights, quadrature * (np.pi - cut) / 2]
        phi = 2 * np.pi * np.arange(32) / 32
        th, ph = np.meshgrid(theta, phi, indexing="ij")
        directions = np.stack((np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)), axis=-1)
        directions = directions.reshape(-1, 3)
        solid_angles = np.broadcast_to((theta_weights * np.sin(theta) * 2 * np.pi / 32)[:, None], th.shape).ravel()
        projector = np.eye(3) - directions[:, :, None] * directions[:, None, :]
        levels = radius + np.array([-0.003, 0., 0.003])
        samples, origins = [], []
        for r in levels:
            target = u0 + np.einsum("ij,nj->ni", jac, r * directions - radius * origin)
            origin_velocity = u0 + jac @ ((r - radius) * origin)
            w = np.sum(target * directions, axis=1)
            v = target - w[:, None] * directions
            grad = np.einsum("nij,jk,nkl->nil", projector, jac, projector) - w[:, None, None] * projector / r
            gradw = np.einsum("nij,jk,nk->ni", projector, jac.T, directions) + v / r
            samples.append(group_increment_shell(
                origin, origin_velocity, directions, target, grad, gradw, solid_angles,
                radius=r, heat_time=1 / (4 * radius**2), decomposition=True,
            ))
            origins.append(origin_velocity)
        np.testing.assert_allclose(samples[1]["kernel_mass"], 1., atol=1e-9)
        moments = [
            np.array([sample[key] for sample in samples])
            for key in ("structure_horizontal", "structure_vertical", "vertical_flux_normal",
                        "vertical_flux_mixed", "mixed_moment")
        ]
        vertical = reconstruct_group_vertical_decomposition(
            levels, levels, origin, np.array(origins), *moments, fluid="anelastic",
            reference_density=np.exp(h_rho * (levels - radius)),
        )
        actual = {
            "horizontal_isotropic": samples[1]["horizontal_isotropic"],
            "horizontal_deviatoric": samples[1]["horizontal_deviatoric"],
            "vertical_normal": vertical["vertical_normal"][1],
            "mixed": samples[1]["horizontal_mixed"] + vertical["vertical_mixed"][1],
        }
        errors.append({key: abs(actual[key] - expected[key]) for key in expected})
    for key in expected:
        assert errors[1][key] < errors[0][key]
        assert errors[2][key] < 0.6 * errors[1][key]


def test_grid_decomposition_respects_normalization_and_backend():
    lat, lon = np.linspace(-np.pi/2, np.pi/2, 5), np.arange(8) * 2*np.pi/8
    lat, lon = np.meshgrid(lat, lon, indexing="ij")
    points = np.stack((np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)), axis=-1)
    velocity = np.broadcast_to(np.array([0.3, -0.5, 0.4]), points.shape)
    grad = np.zeros(points.shape[:-1] + (3, 3))
    gradw = np.zeros_like(points)
    weights = np.full(points.shape[:-1], 4*np.pi / points[..., 0].size)
    args = (points, velocity, grad, gradw, weights)
    options = dict(radius=2., heat_time=0.3, quadrature_tolerance=1., decomposition=True)
    raw = group_increment_grid(*args, **options)
    row = group_increment_grid(*args, **options, normalization="row", cache_longitude_moments=True)
    for key in ("horizontal_isotropic", "horizontal_deviatoric", "horizontal_mixed",
                "structure_horizontal", "structure_vertical", "vertical_flux_normal", "vertical_flux_mixed"):
        np.testing.assert_allclose(row[key] * raw["kernel_mass"], raw[key], atol=2e-14)
    np.testing.assert_allclose(
        raw["horizontal_isotropic"] + raw["horizontal_deviatoric"] + raw["horizontal_mixed"],
        raw["horizontal"], atol=1e-14,
    )
    pytest.importorskip("numba")
    compiled = group_increment_grid(*args, **options, pair_backend="numba")
    for key in raw:
        np.testing.assert_allclose(compiled[key], raw[key], rtol=2e-11, atol=2e-11)


def test_vertical_height_pressure_and_options():
    height = np.linspace(0, 4, 81)
    radius = 100 + height
    rho = np.exp(-height / 10)
    gravity = 2.
    # p'(z)=-rho*g exactly; derivatives converge under refinement.
    pressure = 20 * np.exp(-height / 10)
    velocity = np.stack([height, height**2, 1 + height], axis=1)
    structure = 2 + height
    flux = height**2
    moment = np.stack([height, 2 * height, height**2], axis=1)
    args = (radius, [0, 0, 1], velocity, structure, flux, moment)
    deep = reconstruct_group_vertical(height, *args, fluid="anelastic", reference_density=rho)
    shallow = reconstruct_group_vertical(height, *args, fluid="anelastic", reference_density=rho, atmosphere="shallow")
    np.testing.assert_allclose(deep - shallow, -flux / (2 * radius))
    boussinesq = reconstruct_group_vertical(height, *args)
    np.testing.assert_allclose(deep - boussinesq, (flux + velocity[:, 2] * structure) / 40, atol=2e-14)
    from_pressure = reconstruct_group_vertical(pressure, *args, coordinate_type="pressure", fluid="anelastic", reference_density=rho, gravity=gravity)
    np.testing.assert_allclose(from_pressure[1:-1], deep[1:-1], rtol=0.0002, atol=0.0002)
    structure_h = structure * 0.6
    structure_v = structure - structure_h
    flux_normal = flux * 0.3
    for coord, kwargs, expected in (
        (height, {"fluid": "anelastic", "reference_density": rho}, deep),
        (height, {"fluid": "anelastic", "reference_density": rho, "atmosphere": "shallow"}, shallow),
        (pressure, {"coordinate_type": "pressure", "fluid": "anelastic",
                    "reference_density": rho, "gravity": gravity}, from_pressure),
    ):
        parts = reconstruct_group_vertical_decomposition(
            coord, radius, [0, 0, 1], velocity, structure_h, structure_v,
            flux_normal, flux - flux_normal, moment, **kwargs,
        )
        np.testing.assert_allclose(parts["vertical_normal"] + parts["vertical_mixed"], expected, atol=1e-14)
    with pytest.raises(ValueError, match="reference_density"):
        reconstruct_group_vertical(pressure, *args, coordinate_type="pressure", gravity=gravity)


def test_constant_cartesian_flow_horizontal_and_vertical_cancel():
    r"""For constant Cartesian velocity, check \(D_{G,h}+D_{G,v}=0\)."""
    mu, lat_weights = leggauss(8)
    phi = np.arange(16) * 2 * np.pi / 16
    z, az = np.meshgrid(mu, phi, indexing="ij")
    points = np.stack([np.sqrt(1-z*z)*np.cos(az), np.sqrt(1-z*z)*np.sin(az), z], axis=-1)
    weights = np.broadcast_to(lat_weights[:, None] * 2 * np.pi / 16, z.shape)
    u = np.broadcast_to([0.3, -0.5, 0.4], points.shape)
    radius = 3.
    w = np.sum(u * points, axis=-1)
    v = u - w[..., None] * points
    projector = np.eye(3) - points[..., :, None] * points[..., None, :]
    grad = -w[..., None, None] * projector / radius
    gradw = v / radius
    result = group_increment_grid(points, u, grad, gradw, weights, radius=radius, heat_time=0.2)
    np.testing.assert_allclose(result["horizontal"], result["vertical_flux"] / (2 * radius), atol=1e-14)
    origin = (3, 5)
    levels = np.array([2.9, 3., 3.1])
    vertical = reconstruct_group_vertical(
        levels, levels, points[origin], np.tile(u[origin], (3, 1)),
        np.full(3, result["structure"][origin]),
        np.full(3, result["vertical_flux"][origin]),
        np.tile(result["mixed_moment"][origin], (3, 1)),
    )
    np.testing.assert_allclose(result["horizontal"][origin] + vertical[1], 0, atol=1e-14)


def test_anelastic_group_separation_identity():
    r"""Check \(D_G=X_G+\tfrac14 u\cdot\nabla S_G\) for an anelastic field.

    Here \(S_G=\langle|\delta_Ru|^2\rangle_G\) and
    \(X_G=-\tfrac12\langle\delta_Ru\cdot\delta_Rn\rangle_G\), with
    \(n=(u\cdot\nabla)u\). The test reconstructs the radial contribution and
    evaluates \(X_G\) independently by explicit fiber quadrature.
    """
    mu, wm = leggauss(18)
    phi = 2 * np.pi * np.arange(36) / 36
    z, az = np.meshgrid(mu, phi, indexing="ij")
    y = np.stack([np.sqrt(1-z*z)*np.cos(az), np.sqrt(1-z*z)*np.sin(az), z], axis=-1).reshape(-1, 3)
    weights = np.broadcast_to(wm[:, None] * 2 * np.pi / len(phi), z.shape).ravel()

    def field(position):
        x, yy, z = np.moveaxis(position, -1, 0)
        mass = np.stack([x + yy**2, -yy + z**2, np.zeros_like(x)], axis=-1)
        rho = 1 + np.sum(position**2, axis=-1)
        j = np.zeros(position.shape[:-1] + (3, 3))
        j[..., 0, 0] = 1
        j[..., 0, 1] = 2 * yy
        j[..., 1, 1] = -1
        j[..., 1, 2] = 2 * z
        jacobian = j / rho[..., None, None] - mass[..., :, None] * (2 * position)[..., None, :] / rho[..., None, None]**2
        return mass / rho[..., None], jacobian

    def evaluate(x):
        radius = np.linalg.norm(x)
        origin = x / radius
        ux, jx = field(x)
        uy, jy = field(radius * y)
        wy = np.sum(uy * y, axis=1)
        vy = uy - wy[:, None] * y
        projection = np.eye(3) - y[:, :, None] * y[:, None, :]
        grad = np.einsum("nik,nkl,nlj->nij", projection, jy, projection) - wy[:, None, None] * projection / radius
        gradw = np.einsum("nji,nj->ni", jy, y)
        gradw -= np.sum(gradw * y, axis=1)[:, None] * y
        gradw += vy / radius
        result = group_increment_shell(origin, ux, y, uy, grad, gradw, weights, radius=radius, heat_time=0.2)
        return result, ux, jx, uy, jy

    x = np.array([0.6, -0.4, 0.8])
    radius = np.linalg.norm(x)
    origin = x / radius
    eps = 2e-5
    shells = [evaluate((radius + shift) * origin) for shift in (-eps, 0, eps)]
    results = [item[0] for item in shells]
    ux, jx, uy, jy = shells[1][1:]
    vertical = reconstruct_group_vertical(
        radius + np.array([-eps, 0, eps]), radius + np.array([-eps, 0, eps]), origin,
        np.array([item[1] for item in shells]),
        np.array([r["structure"] for r in results]),
        np.array([r["vertical_flux"] for r in results]),
        np.array([r["mixed_moment"] for r in results]),
        fluid="anelastic", reference_density=1 + (radius + np.array([-eps, 0, eps]))**2,
    )[1]
    grad_s = np.array([
        (evaluate(x + eps * axis)[0]["structure"] - evaluate(x - eps * axis)[0]["structure"]) / (2 * eps)
        for axis in np.eye(3)
    ])
    nx = jx @ ux
    ny = np.einsum("nij,nj->ni", jy, uy)
    cross = np.cross(origin, y)
    cosine = y @ origin

    def minimum_rotation(v):
        first = np.cross(cross, v)
        return v + first + np.cross(cross, first) / (1 + cosine)[:, None]

    ru, rn = minimum_rotation(ux), minimum_rotation(nx)
    psi = 2 * np.pi * np.arange(128) / 128
    c, s = np.cos(psi), np.sin(psi)

    def fiber_rotate(v):
        return (c[None, :, None] * v[:, None, :]
                + s[None, :, None] * np.cross(y, v)[:, None, :]
                + (1-c)[None, :, None] * np.sum(y * v, axis=1)[:, None, None] * y[:, None, :])

    du = uy[:, None, :] - fiber_rotate(ru)
    dn = ny[:, None, :] - fiber_rotate(rn)
    cos_angle = (1 + cosine[:, None]) * (1 + c[None, :]) / 2 - 1
    W = _heat_weight(cos_angle, 0.4) / (4 * np.pi)
    X = -0.5 * np.dot(weights, np.mean(W * np.sum(du * dn, axis=2), axis=1))
    np.testing.assert_allclose(results[1]["horizontal"] + vertical, X + ux @ grad_s / 4, atol=3e-8)


def test_recurrence_spectral_coefficients_match_dense_legendre_matrix():
    scale, degree = 0.3, 200
    nodes, weights = leggauss(2 * degree + 2)
    lower = np.cos(2 * scale)
    x = lower + (1 - lower) * (nodes + 1) / 2
    profile = np.exp(-1 / (1 - (np.arccos(x) / (2 * scale))**2))
    multiplier = (weights * profile) @ np.polynomial.legendre.legvander(x, degree) / np.sum(weights * profile)
    expected = (2 * np.arange(degree + 1) + 1) * multiplier**2
    np.testing.assert_allclose(_mollifier_spectral_coefficients(scale, degree), expected, rtol=1e-9, atol=1e-14)


@pytest.mark.parametrize("radius_km", [4000., 1000., 250.])
def test_quadrature_moments_match_spectral_builder(radius_km):
    scale = radius_km * 1e3 / (4 * 6382758.772639869)
    mu = np.cos(np.linspace(0, 4 * scale * 1.02, 60))
    spectral = np.array(mollifier_fiber_moments(mu, scale))
    quadrature = np.array(mollifier_fiber_moments_quadrature(mu, scale))
    np.testing.assert_allclose(quadrature, spectral, rtol=0, atol=1e-9 * spectral[0, 0])


def test_spectral_moment_convergence_is_independent_of_sample_chunk():
    scale = 250e3 / (4 * 6382758.772639869)
    edge = np.cos(4 * scale * np.linspace(0.62, 1.02, 40))
    isolated = np.asarray(mollifier_fiber_moments(edge, scale))
    with_center = np.asarray(mollifier_fiber_moments(np.r_[1., edge], scale))
    np.testing.assert_array_equal(isolated, with_center[:, 1:])
    quadrature = np.asarray(mollifier_fiber_moments_quadrature(edge, scale))
    np.testing.assert_allclose(isolated, quadrature, rtol=0, atol=1e-9 * with_center[0, 0])
    assert np.all(isolated[:, edge < np.cos(4 * scale)] == 0)
    with pytest.raises(ValueError, match="did not converge"):
        mollifier_fiber_moments(edge, scale, max_degree=1024)
    with pytest.raises(ValueError, match="at least one endpoint"):
        mollifier_fiber_moments([], scale)


def test_quadrature_moments_reach_supports_beyond_the_spectral_default():
    scale = 25e3 / (4 * 6382758.772639869)
    distance, weights = leggauss(300)
    angle = 2 * scale * (distance + 1)
    g, h, k = mollifier_fiber_moments_quadrature(np.cos(angle), scale)
    np.testing.assert_allclose(2 * np.pi * np.sum(g * np.sin(angle) * 2 * scale * weights), 1, atol=1e-9)
    assert np.all(np.abs(h) <= g + 1e-9 * g[0])
    assert np.all(np.abs(k) <= g + 1e-9 * g[0])
    with pytest.raises(ValueError, match="mollifier_fiber_moments_quadrature"):
        mollifier_fiber_moments(np.cos(angle), scale, max_degree=1024)

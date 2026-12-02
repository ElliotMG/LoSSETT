import numpy as np

from real_field_identities import (
    explicit_increment_tendency, filter_vector_grid, filter_vectors_with_moments, full_velocity_gradient,
)
from lossett.calc.group_filter import group_filter_shell
from lossett.filtering.group_kernels import heat_fiber_moments


def test_full_velocity_gradient_includes_spherical_connection():
    r"""Recover \(J=\nabla u\) from tangential and radial derivatives."""
    normal = np.array([0.6, 0., 0.8])
    velocity = np.array([2., -1., 3.])
    jacobian = np.array([[0.2, 0.3, -0.5], [0.4, -0.1, 0.8], [-0.2, 0.7, 0.9]])
    radius = 4.
    projector = np.eye(3) - np.outer(normal, normal)
    radial = velocity @ normal
    tangential = velocity - radial * normal
    horizontal_gradient = projector @ jacobian @ projector - radial * projector / radius
    radial_scalar_gradient = projector @ jacobian.T @ normal + tangential / radius
    actual = full_velocity_gradient(
        normal, velocity, horizontal_gradient, radial_scalar_gradient, jacobian @ normal, radius
    )
    np.testing.assert_allclose(actual, jacobian, atol=1e-14)


def test_explicit_increment_tendency_matches_independent_filtered_expansion():
    r"""Verify \(-\frac12\langle\delta_Ru\cdot\delta_Rn\rangle
    =\frac12[(Fu)\cdot n+u\cdot Fn-F(u\cdot n)-Z\,u\cdot n]\), with \(Z=F1\)."""
    origin = np.array([0., 0., 1.])
    targets = np.array([[0.6, 0., 0.8], [-0.8, 0., 0.6], [0., 1., 0.]])
    weights = np.array([1., 2., 4 * np.pi - 3.])
    velocity = np.array([[1., 2., 3.], [2., -1., 1.], [-1., 0.3, 0.5]])
    nonlinear = np.array([[0.2, 1., -2.], [0.3, -0.7, 0.2], [1., 0.4, -0.6]])
    ux = np.array([0.3, -0.2, 0.8])
    nx = np.array([-0.5, 0.2, 1.])
    time = 0.3
    tensors = np.zeros((len(targets), 3, 3))
    fu = group_filter_shell(origin, targets, velocity, tensors, weights,
                            heat_time=time, quadrature_tolerance=10)
    fn = group_filter_shell(origin, targets, nonlinear, tensors, weights,
                            heat_time=time, quadrature_tolerance=10)
    g, _, _ = heat_fiber_moments(targets @ origin, time)
    scalar = np.dot(weights * g, np.sum(velocity * nonlinear, axis=1))
    expansion = (fu["vector"] @ nx + ux @ fn["vector"] - scalar
                 - fu["kernel_mass"] * (ux @ nx)) / 2
    direct = explicit_increment_tendency(origin, targets, velocity, nonlinear, weights, ux, nx, time)
    assert abs(expansion) > 0.01
    np.testing.assert_allclose(direct, expansion, rtol=0, atol=1e-12)


def test_cached_grid_vector_filter_matches_single_origin():
    r"""Verify the cached operation \(\mathcal F_Hv=\int H(R)R^*v\,dR\)."""
    latitude = np.linspace(-np.pi / 2, np.pi / 2, 5)
    longitude = np.arange(8) * 2 * np.pi / 8
    lat, lon = np.meshgrid(latitude, longitude, indexing="ij")
    points = np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)
    weights = np.full((5, 8), 4 * np.pi / 40)
    vectors = np.stack((points, np.broadcast_to([0.3, -0.5, 1.], points.shape)), axis=-2)
    filtered, mass = filter_vector_grid(points, weights, vectors, 0.3)
    row, col = 2, 3
    for channel in range(2):
        result = group_filter_shell(
            points[row, col], points.reshape(-1, 3), vectors[..., channel, :].reshape(-1, 3),
            np.zeros((40, 3, 3)), weights.ravel(), heat_time=0.3, quadrature_tolerance=10,
        )
        np.testing.assert_allclose(filtered[row, col, channel], result["vector"], atol=1e-12)
        np.testing.assert_allclose(mass[row, col], result["kernel_mass"], atol=1e-12)


def test_shared_vector_moments_match_mollifier_shell_filter():
    r"""Verify \(\mathcal F_Hv=\int H(R)R^*v\,dR\) for the compact mollifier."""
    from lossett.filtering.group_kernels import mollifier_les_fiber_moments

    points = np.concatenate((np.eye(3), -np.eye(3)))
    weights = np.full(6, 2 * np.pi / 3)
    values = np.stack((points, np.broadcast_to([0.3, -0.5, 1.], points.shape)), axis=1)
    origin = points[0]
    scale = 0.7
    g, h, _ = mollifier_les_fiber_moments(points @ origin, scale)
    actual = filter_vectors_with_moments(origin, points, weights, values, g, h)
    for channel in range(2):
        expected = group_filter_shell(
            origin, points, values[:, channel], np.zeros((6, 3, 3)), weights,
            mollifier_scale=scale, quadrature_tolerance=10,
        )["vector"]
        np.testing.assert_allclose(actual[channel], expected, atol=1e-12)

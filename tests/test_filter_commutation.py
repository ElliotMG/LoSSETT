import numpy as np
import pytest

from experiments.group_filter.disk_group_fft import build_kernels
from experiments.group_filter.fft_commutator_refinement import components, div_curl, fft_commutator_errors, grid
from experiments.group_filter.fft_les_filter import evaluate_les_row, prepare_les_fields
from experiments.group_filter.fft_projection_study import study as projection_study
from experiments.group_filter.harmonic_derivatives import spectral_scalar_gradient, spectral_shell_fields
from experiments.group_filter.harmonic_error_refinement import study
from experiments.group_filter.harmonic_vector_filter import filter_tensor, filter_velocity
from experiments.group_filter.real_derivative_refinement import study as derivative_study
from lossett.calc.compute_group_increments import _solid_angles
from lossett.calc.group_increments import full_velocity_gradient, latlon_shell_fields


def test_spectral_shell_derivatives_include_curvature_and_poles():
    lat, lon, normal, east, north = grid(25, 48)
    angular_velocity = np.array([0.2, -0.3, 0.4])
    velocity = np.array([0.6, -0.1, 0.3]) + np.cross(angular_velocity, normal) + 1.2 * normal
    u, v = components(velocity, east, north)
    w = np.sum(velocity * normal, axis=-1)
    radius = 2.
    direction, reconstructed, horizontal, gradw = spectral_shell_fields(
        lat, lon, u, v, w, radius=radius, lmax=12)
    jacobian = full_velocity_gradient(direction, reconstructed, horizontal, gradw,
                                      np.zeros_like(velocity), radius)
    projection = np.eye(3) - normal[..., :, None] * normal[..., None, :]
    cross = np.array([[0., -angular_velocity[2], angular_velocity[1]],
                      [angular_velocity[2], 0., -angular_velocity[0]],
                      [-angular_velocity[1], angular_velocity[0], 0.]])
    expected = np.einsum("ij,...jk->...ik", cross + 1.2 * np.eye(3), projection) / radius
    np.testing.assert_allclose(reconstructed, velocity, rtol=0, atol=2e-13)
    np.testing.assert_allclose(jacobian, expected, rtol=0, atol=2e-12)


def test_spectral_shell_derivative_preserves_highest_resolved_velocity_mode():
    degree = 8
    lat, lon, normal, _, north = grid(degree + 2, 2 * degree + 1)
    coefficient = np.zeros(degree + 1)
    coefficient[-1] = 1
    value = np.polynomial.legendre.legval(np.sin(lat[:, None]), coefficient)
    derivative = np.polynomial.legendre.legval(np.sin(lat[:, None]),
                                              np.polynomial.legendre.legder(coefficient))
    radial = np.broadcast_to(value, normal.shape[:-1])
    zero = np.zeros_like(radial)
    direction, velocity, horizontal, gradw = spectral_shell_fields(
        lat, lon, zero, zero, radial, radius=2., lmax=degree)
    jacobian = full_velocity_gradient(direction, velocity, horizontal, gradw, np.zeros_like(velocity), 2.)
    projection = np.eye(3) - normal[..., :, None] * normal[..., None, :]
    gradient = derivative[..., None] * np.cos(lat[:, None, None]) * north
    expected = (radial[..., None, None] * projection + normal[..., :, None] * gradient[..., None, :]) / 2
    np.testing.assert_allclose(jacobian, expected, rtol=0, atol=2e-12)


@pytest.mark.parametrize("kind", ["les", "increment"])
@pytest.mark.parametrize("nlat,nlon,lmax,scale", [(33, 64, 20, 0.7),
                                                 (121, 160, 79, 1000000 / (4 * 6371000))])
def test_harmonic_spectral_gradient_divergence_and_curl_commute(kind, nlat, nlon, lmax, scale):
    lat, lon, normal, east, north = grid(nlat, nlon)
    scalar = normal[..., 0] * normal[..., 2]
    gradient = np.stack((normal[..., 2], np.zeros_like(scalar), normal[..., 0]), axis=-1)
    gradient -= 2 * scalar[..., None] * normal
    rotation = np.cross(normal, gradient)
    zero = np.zeros_like(scalar)
    scalar_filtered = filter_velocity(lat, lon, zero, zero, scalar, scale, lmax=lmax, kind=kind)[2]
    gradient_filtered = filter_velocity(lat, lon, *components(gradient, east, north), zero,
                                        scale, lmax=lmax, kind=kind)
    curl_filtered = filter_velocity(lat, lon, zero, zero, -6 * scalar, scale, lmax=lmax, kind=kind)[2]
    rotation_filtered = filter_velocity(lat, lon, *components(rotation, east, north), zero,
                                        scale, lmax=lmax, kind=kind)
    filtered_grad = gradient_filtered[0][..., None] * east + gradient_filtered[1][..., None] * north
    gradient_of_filtered = spectral_scalar_gradient(lat, lon, scalar_filtered, lmax=lmax)
    _, _, derivative, _ = spectral_shell_fields(lat, lon, *gradient_filtered, radius=1., lmax=lmax)
    divergence, _ = div_curl(derivative, normal)
    _, _, derivative, _ = spectral_shell_fields(lat, lon, *rotation_filtered, radius=1., lmax=lmax)
    _, curl = div_curl(derivative, normal)
    np.testing.assert_allclose(filtered_grad, gradient_of_filtered, rtol=0, atol=2e-12)
    tolerance = 8e-12 if lmax == 79 else 3e-12
    np.testing.assert_allclose(divergence, curl_filtered, rtol=0, atol=tolerance)
    np.testing.assert_allclose(curl, curl_filtered, rtol=0, atol=tolerance)


@pytest.mark.parametrize("kind", ["les", "increment"])
def test_harmonic_symmetric_vector_gradient_commutes(kind):
    lat, lon, normal, east, north = grid(33, 64)
    scalar = normal[..., 0] * normal[..., 2]
    gradient = np.stack((normal[..., 2], np.zeros_like(scalar), normal[..., 0]), axis=-1)
    gradient -= 2 * scalar[..., None] * normal
    projector = np.eye(3) - normal[..., :, None] * normal[..., None, :]
    matrix = np.array([[0., 0., 1.], [0., 0., 0.], [1., 0., 0.]])
    hessian = projector @ matrix @ projector - 2 * scalar[..., None, None] * projector
    filtered_hessian = filter_tensor(lat, lon, hessian, 0.7, lmax=20, kind=kind)
    zero = np.zeros_like(scalar)
    filtered_velocity = filter_velocity(lat, lon, *components(gradient, east, north), zero,
                                        0.7, lmax=20, kind=kind)
    derivative = spectral_shell_fields(lat, lon, *filtered_velocity, radius=1., lmax=20)[2]
    symmetric_derivative = (derivative + np.swapaxes(derivative, -1, -2)) / 2
    np.testing.assert_allclose(filtered_hessian, symmetric_derivative, rtol=0, atol=3e-12)


@pytest.mark.parametrize("kind", ["les", "increment"])
def test_harmonic_finite_difference_commutators_refine(kind):
    results = []
    for nlat in (17, 33):
        lat, lon, normal, east, north = grid(nlat, 2 * (nlat - 1))
        scalar = normal[..., 0] * normal[..., 2]
        gradient = np.stack((normal[..., 2], np.zeros_like(scalar), normal[..., 0]), axis=-1)
        gradient -= 2 * scalar[..., None] * normal
        rotation = np.cross(normal, gradient)
        zero = np.zeros_like(scalar)
        opts = dict(lmax=min(12, nlat - 2), kind=kind)
        filter_scalar = lambda x: filter_velocity(lat, lon, zero, zero, x, 0.45, **opts)[2]
        filtered_scalar = filter_scalar(scalar)
        grad_before = latlon_shell_fields(lat, lon, zero, zero, scalar, radius=1.)[3]
        grad_after = latlon_shell_fields(lat, lon, zero, zero, filtered_scalar, radius=1.)[3]
        filtered_grad = filter_velocity(lat, lon, *components(grad_before, east, north), zero, 0.45, **opts)
        filtered_grad = filtered_grad[0][..., None] * east + filtered_grad[1][..., None] * north
        errors = [np.max(np.linalg.norm(filtered_grad - grad_after, axis=-1))]
        for vector, index in ((gradient, 0), (rotation, 1)):
            u, v = components(vector, east, north)
            derivative = latlon_shell_fields(lat, lon, u, v, zero, radius=1.)[2]
            before = div_curl(derivative, normal)[index]
            filtered = filter_velocity(lat, lon, u, v, zero, 0.45, **opts)
            derivative = latlon_shell_fields(lat, lon, *filtered, radius=1.)[2]
            after = div_curl(derivative, normal)[index]
            errors.append(np.max(np.abs(filter_scalar(before) - after)))
        results.append(np.array(errors))
    assert np.all(results[1] < results[0])
    assert np.all(results[1] < 0.012)


@pytest.mark.parametrize("kind", ["les", "increment"])
@pytest.mark.parametrize("quadrature", ["cell", "clenshaw_curtis"])
def test_fft_gradient_divergence_and_curl_commutators_refine(kind, quadrature):
    coarse = fft_commutator_errors(17, 32, kind, quadrature)
    fine = fft_commutator_errors(33, 64, kind, quadrature)
    limit = {"les": np.array([0.0072, 0.013, 0.013]),
             "increment": np.array([0.0049, 0.0092, 0.0092])}[kind]
    for derivative in ("spectral", "finite_difference"):
        assert np.all(fine[derivative] < coarse[derivative])
        assert np.all(fine[derivative] < limit)
    assert np.all(fine["spectral"] < fine["finite_difference"])


@pytest.mark.parametrize("kind", ["les", "increment"])
def test_fft_symmetric_vector_gradient_commutator_refines(kind):
    errors = []
    for nlat in (17, 33):
        lat, lon, normal, east, north = grid(nlat, 2 * (nlat - 1))
        scalar = normal[..., 0] * normal[..., 2]
        gradient = np.stack((normal[..., 2], np.zeros_like(scalar), normal[..., 0]), axis=-1)
        gradient -= 2 * scalar[..., None] * normal
        projection = np.eye(3) - normal[..., :, None] * normal[..., None, :]
        matrix = np.array([[0., 0., 1.], [0., 0., 0.], [1., 0., 0.]])
        hessian = projection @ matrix @ projection - 2 * scalar[..., None, None] * projection
        eigenvalues, eigenvectors = np.linalg.eigh(hessian)
        vectors = [gradient]
        for index in range(3):
            for sign in (1, -1):
                vectors.append(np.sqrt(np.maximum(sign * eigenvalues[..., index], 0))[..., None]
                               * eigenvectors[..., :, index])
        fields = [prepare_les_fields(lat, lon, value, _solid_angles(lat, lon)) for value in vectors]
        filtered_gradient = np.empty_like(gradient)
        filtered_hessian = np.zeros_like(hessian)
        for row in range(nlat):
            targets, kernels = build_kernels(lat, len(lon), row, 0.45, filter_kind=kind)
            filtered_gradient[row] = evaluate_les_row(fields[0], row, targets, kernels)[0]
            for index in range(1, len(fields)):
                filtered_hessian[row] += (1 if index % 2 else -1) * evaluate_les_row(
                    fields[index], row, targets, kernels)[1]
        zero = np.zeros_like(scalar)
        derivative = spectral_shell_fields(lat, lon, *components(filtered_gradient, east, north),
                                            zero, radius=1., lmax=min(16, nlat - 2))[2]
        symmetric_derivative = (derivative + np.swapaxes(derivative, -1, -2)) / 2
        errors.append(np.max(np.abs(filtered_hessian - symmetric_derivative)))
    assert errors[1] < errors[0]
    assert errors[1] < 0.01


def test_fft_projection_study_matches_prior_unprojected_commutator():
    prior = fft_commutator_errors(25, 32, "les", "cell", scale=0.45)["spectral"]
    result = projection_study(16, "les", 0.45, [2, 8, 15])["cell"]
    np.testing.assert_allclose(result["15"]["unmatched_max_abs"], prior, rtol=0, atol=1e-12)
    assert result["2"]["filtered_derivative_projection_max_abs"] > 0
    assert result["2"]["matched_max_abs"][1] < result["2"]["unmatched_max_abs"][1]


@pytest.mark.parametrize("kind", ["les", "increment"])
def test_three_level_radial_stencil_commutes_with_fixed_filter(kind):
    lat, lon, normal, east, north = grid(17, 32)
    fields = np.stack([a * normal[..., 0] + b * (normal[..., 2]**2 - 1 / 3)
                       for a, b in ((0.2, 0.1), (0.7, -0.3), (0.4, 0.9))])
    axis = np.array([0.3, -0.2, 0.5])
    tangent = axis - np.sum(axis * normal, axis=-1)[..., None] * normal
    vectors = fields[..., None] * normal + np.array([0.2, -0.4, 0.8])[:, None, None, None] * tangent
    pressure = np.array([150., 200., 250.])
    derivative = np.gradient(vectors, pressure, axis=0, edge_order=2)[1]
    samples = np.concatenate((vectors, derivative[None]))
    harmonic = []
    for vector in samples:
        u, v = components(vector, east, north)
        w = np.sum(vector * normal, axis=-1)
        filtered = filter_velocity(lat, lon, u, v, w, 0.45, lmax=12, kind=kind)
        harmonic.append(filtered[0][..., None] * east + filtered[1][..., None] * north
                        + filtered[2][..., None] * normal)
    harmonic = np.stack(harmonic)
    np.testing.assert_allclose(np.gradient(harmonic[:3], pressure, axis=0, edge_order=2)[1],
                               harmonic[3], rtol=0, atol=1e-14)
    weights = _solid_angles(lat, lon)
    fft_fields = [prepare_les_fields(lat, lon, vector, weights) for vector in samples]
    filtered = np.empty((4, len(lat), len(lon), 3))
    for row in range(len(lat)):
        targets, kernels = build_kernels(lat, len(lon), row, 0.45, filter_kind=kind)
        for index, field in enumerate(fft_fields):
            filtered[index, row] = evaluate_les_row(field, row, targets, kernels)[0]
    np.testing.assert_allclose(np.gradient(filtered[:3], pressure, axis=0, edge_order=2)[1],
                               filtered[3], rtol=0, atol=1e-14)


@pytest.mark.parametrize("kind", ["les", "increment"])
def test_refinement_study_separates_error_sources(kind):
    coarse, fine = study(16, 0.45, kind), study(32, 0.45, kind)
    for quadrature in ("cell", "clenshaw_curtis"):
        error = lambda result: max(row["tensor_max_abs"] for row in result["quadrature_vs_harmonic"][quadrature])
        assert error(fine) < error(coarse)
    assert (fine["horizontal_gradient_fd_minus_spectral"]["global_rms"]
            < coarse["horizontal_gradient_fd_minus_spectral"]["global_rms"])
    assert fine["tensor_max_abs_difference_vs_lmax_8"]["2"] > 0.01
    assert fine["tensor_max_abs_difference_vs_lmax_8"]["4"] < 1e-8


def test_real_derivative_refinement_keeps_original_grid_nodes():
    lat, lon, normal, _, _ = grid(17, 32)
    vector = np.array([0.3, -0.5, 0.4]) + np.cross(np.array([0.2, 0.1, -0.3]), normal) + 1.2 * normal
    coarse = derivative_study(lat, lon, vector, 8, 1)
    fine = derivative_study(lat, lon, vector, 8, 2)
    assert fine["grid_shape"] == [33, 64]
    assert fine["nested_max_abs"] < coarse["nested_max_abs"]
    assert fine["nested_rms"] < coarse["nested_rms"]

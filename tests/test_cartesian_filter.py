import numpy as np
import pytest

from lossett.calc.cartesian_filter import (
    filter_horizontal, increment_moments, increment_transfer_decomposition, les_transfer_decomposition,
    matched_kernel, mollifier_kernel, noncompact_kernel, velocity_increments,
)


@pytest.mark.parametrize("kernel", ["gaussian", "heat"])
@pytest.mark.parametrize("cutoff", [None, 0.5, 1.5])
def test_noncompact_cartesian_kernels_match_periodic_image_sums(kernel, cutoff):
    shape, spacing, radius = (7, 9), (0.7, 1.1), 4.
    x = np.fft.fftfreq(shape[0]) * shape[0] * spacing[0]
    y = np.fft.fftfreq(shape[1]) * shape[1] * spacing[1]
    expected = np.zeros(shape)
    for i in range(-8, 9):
        for j in range(-8, 9):
            distance = np.hypot(x[:, None] + i * shape[0] * spacing[0],
                                y[None, :] + j * shape[1] * spacing[1]) / radius
            expected += np.where((distance <= cutoff) if cutoff is not None else True,
                                 np.exp(-distance**2), 0.)
    expected /= expected.sum()
    actual = noncompact_kernel(shape, spacing, radius, kernel=kernel, cutoff_multiplier=cutoff)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=3e-16)
    field = np.arange(np.prod(shape), dtype=float).reshape(shape)
    np.testing.assert_allclose(filter_horizontal(field, matched_kernel(actual)),
                               filter_horizontal(filter_horizontal(field, actual), actual), atol=3e-14)


@pytest.mark.parametrize("cutoff", [0., -1., np.nan, np.inf])
def test_noncompact_cartesian_kernel_rejects_invalid_cutoff(cutoff):
    with pytest.raises(ValueError, match="cutoff"):
        noncompact_kernel((7, 9), (1., 1.), 3., kernel="heat", cutoff_multiplier=cutoff)


def test_noncompact_cartesian_kernel_resolves_narrow_and_broad_limits():
    narrow = noncompact_kernel((7, 9), (1., 1.), 0.05, kernel="gaussian")
    assert narrow[0, 0] == pytest.approx(1.)
    assert narrow[1, 0] == pytest.approx(np.exp(-400), rel=1e-12)
    broad = noncompact_kernel((7, 9), (1., 1.), 100., kernel="heat")
    np.testing.assert_allclose(broad, np.full((7, 9), 1 / 63), atol=1e-15)


def test_periodic_filter_and_matched_kernel_match_direct_sums():
    rng = np.random.default_rng(42)
    values = rng.normal(size=(8, 10, 3, 3))
    kernel = rng.random((8, 10))
    kernel /= kernel.sum()
    direct = sum(kernel[i, j] * np.roll(values, (-i, -j), axis=(0, 1))
                 for i in range(8) for j in range(10))
    np.testing.assert_allclose(filter_horizontal(values, kernel), direct, atol=1e-14)
    np.testing.assert_allclose(filter_horizontal(values, matched_kernel(kernel)),
                               filter_horizontal(filter_horizontal(values, kernel), kernel), atol=1e-14)


def test_mollifier_and_increment_covariance():
    rng = np.random.default_rng(3)
    velocity = rng.normal(size=(12, 14, 3))
    kernel = mollifier_kernel((12, 14), (1., 1.), 3.5)
    origin = (11, 0)
    delta = velocity_increments(velocity, origin)
    filtered_u = filter_horizontal(velocity, kernel)[origin]
    filtered_uu = filter_horizontal(velocity[..., :, None] * velocity[..., None, :], kernel)[origin]
    moment = np.einsum("xy,xyi,xyj->ij", kernel, delta, delta)
    mean_delta = np.einsum("xy,xyi->i", kernel, delta)
    np.testing.assert_allclose(moment - np.outer(mean_delta, mean_delta),
                               filtered_uu - np.outer(filtered_u, filtered_u), atol=2e-15)
    assert kernel[0, 4] == 0
    np.testing.assert_allclose(kernel, np.roll(np.roll(kernel[::-1, ::-1], 1, axis=0), 1, axis=1))
    assert matched_kernel(kernel).sum() == pytest.approx(1.)


def test_vertical_transfer_includes_target_density_and_shear():
    rng = np.random.default_rng(10)
    velocity = rng.normal(size=(6, 8, 3))
    gradient = rng.normal(size=(6, 8, 3, 3))
    kernel = mollifier_kernel((6, 8), (1., 1.), 2.5)
    origin, h = (1, 6), -0.2
    delta = velocity_increments(velocity, origin)
    target_u = np.roll(velocity, (-origin[0], -origin[1]), axis=(0, 1))
    target_grad = np.roll(gradient, (-origin[0], -origin[1]), axis=(0, 1))
    q = np.sum(delta**2, axis=-1)
    expected = -np.sum(kernel * (
        (target_grad[..., 2, 2] + h * target_u[..., 2]) * q
        + 2 * delta[..., 2] * np.sum(delta * target_grad[..., :, 2], axis=-1)
    )) / 4
    result = increment_moments(velocity, gradient, origin, kernel, density_log_gradient=h)
    assert result["vertical"] == pytest.approx(expected, abs=1e-14)
    assert result["transfer"] == pytest.approx(result["horizontal"] + result["vertical"])


def test_increment_four_parts_match_independent_flux_differences():
    rng = np.random.default_rng(411)
    velocity = rng.normal(size=(8, 8, 3))
    gradient = rng.normal(size=(8, 8, 3, 3))
    kernel = mollifier_kernel((8, 8), (1., 1.), 2.5)
    origin, h, step = (2, 5), -0.3, 1e-5
    delta = velocity_increments(velocity, origin)
    target_u = np.roll(velocity, (-origin[0], -origin[1]), axis=(0, 1))
    target_grad = np.roll(gradient, (-origin[0], -origin[1]), axis=(0, 1))

    def flux_parts(d, j):
        qh = np.sum(d[..., :2]**2, axis=-1)
        if j < 2:
            return (qh * d[..., j] / 2, np.zeros_like(qh),
                    qh * d[..., j] / 2, d[..., 2]**2 * d[..., j])
        return (np.zeros_like(qh), d[..., 2]**3, np.zeros_like(qh), d[..., 2] * qh)

    expected = np.zeros(4)
    for j in range(3):
        plus = flux_parts(delta + step * target_grad[..., :, j], j)
        minus = flux_parts(delta - step * target_grad[..., :, j], j)
        for i in range(4):
            derivative = (plus[i] - minus[i]) / (2 * step)
            if j == 2:
                density_parts = (np.zeros_like(delta[..., 2]), delta[..., 2]**2,
                                 np.zeros_like(delta[..., 2]), np.sum(delta[..., :2]**2, axis=-1))
                derivative += h * target_u[..., 2] * density_parts[i]
            expected[i] -= np.sum(kernel * derivative) / 4
    result = increment_moments(
        velocity, gradient, origin, kernel, density_log_gradient=h, decomposition=True
    )
    parts = result["decomposition"]
    actual = [parts[name] for name in (
        "horizontal_isotropic", "vertical_normal", "horizontal_deviatoric", "mixed"
    )]
    np.testing.assert_allclose(actual, expected, atol=1e-10)
    assert sum(actual) == pytest.approx(result["transfer"], abs=1e-14)
    all_origins = increment_transfer_decomposition(velocity, gradient, kernel, density_log_gradient=h)
    for name in parts:
        assert all_origins[name][origin] == pytest.approx(parts[name], abs=1e-14)
    other = increment_moments(velocity, gradient, (5, 1), kernel, density_log_gradient=h, decomposition=True)
    for name in parts:
        assert all_origins[name][5, 1] == pytest.approx(other["decomposition"][name], abs=1e-14)


def test_les_four_parts_isolate_strain_and_sum_to_transfer():
    rng = np.random.default_rng(14)
    raw = rng.normal(size=(5, 3, 3))
    stress = (raw + raw.swapaxes(-1, -2)) / 2
    gradient = rng.normal(size=stress.shape)
    parts = les_transfer_decomposition(stress, gradient)
    np.testing.assert_allclose(sum(parts.values()), -np.einsum("...ij,...ij->...", stress, gradient))
    stress = np.zeros((3, 3))
    gradient = np.zeros((3, 3))
    stress[0, 2] = stress[2, 0] = 2.
    gradient[0, 2] = 3.
    parts = les_transfer_decomposition(stress, gradient)
    assert parts["mixed"] == -6.
    assert sum(parts.values()) == -6.
    with pytest.raises(ValueError, match="symmetric"):
        les_transfer_decomposition(np.triu(np.ones((3, 3))), gradient)


@pytest.mark.parametrize("kind", ["strain", "divergence", "rotation"])
def test_affine_horizontal_increment_fields(kind):
    matrices = {
        "strain": np.array([[1., 0.], [0., -1.]]),
        "divergence": np.eye(2),
        "rotation": np.array([[0., -1.], [1., 0.]]),
    }
    matrix = matrices[kind]
    x, y = np.meshgrid(np.arange(16) - 8, np.arange(16) - 8, indexing="ij")
    velocity = np.zeros((16, 16, 3))
    velocity[..., :2] = np.einsum("ij,...j->...i", matrix, np.stack((x, y), axis=-1))
    gradient = np.zeros((16, 16, 3, 3))
    gradient[..., :2, :2] = matrix
    kernel = mollifier_kernel((16, 16), (1., 1.), 3.5)
    result = increment_moments(velocity, gradient, (8, 8), kernel, density_log_gradient=0.)
    if kind == "divergence":
        rx = np.fft.fftfreq(16) * 16
        moment = np.sum(kernel * (rx[:, None] ** 2 + rx[None, :] ** 2))
        assert result["horizontal"] == pytest.approx(-moment, abs=1e-14)
    else:
        assert result["horizontal"] == pytest.approx(0., abs=1e-14)
    assert result["vertical"] == 0.


def test_filter_commutes_with_horizontal_gradient_divergence_and_curl():
    n = 32
    x, y = np.meshgrid(2 * np.pi * np.arange(n) / n, 2 * np.pi * np.arange(n) / n, indexing="ij")
    velocity = np.stack((np.sin(x) * np.cos(2 * y), np.cos(2 * x) * np.sin(y)), axis=-1)
    dx = np.stack((np.cos(x) * np.cos(2 * y), -2 * np.sin(2 * x) * np.sin(y)), axis=-1)
    dy = np.stack((-2 * np.sin(x) * np.sin(2 * y), np.cos(2 * x) * np.cos(y)), axis=-1)
    kernel = matched_kernel(mollifier_kernel((n, n), (2 * np.pi / n,) * 2, 1.))
    filtered = filter_horizontal(velocity, kernel)
    wave = np.fft.fftfreq(n, d=1 / n)
    transformed = np.fft.fft2(filtered, axes=(0, 1))
    dx_filtered = np.fft.ifft2(1j * wave[:, None, None] * transformed, axes=(0, 1)).real
    dy_filtered = np.fft.ifft2(1j * wave[None, :, None] * transformed, axes=(0, 1)).real
    np.testing.assert_allclose(dx_filtered, filter_horizontal(dx, kernel), atol=4e-15)
    np.testing.assert_allclose(dy_filtered, filter_horizontal(dy, kernel), atol=4e-15)
    np.testing.assert_allclose(dx_filtered[..., 0] + dy_filtered[..., 1],
                               filter_horizontal(dx[..., 0] + dy[..., 1], kernel), atol=5e-15)
    np.testing.assert_allclose(dx_filtered[..., 1] - dy_filtered[..., 0],
                               filter_horizontal(dx[..., 1] - dy[..., 0], kernel), atol=5e-15)


@pytest.mark.parametrize("dilation", [0., 0.13])
@pytest.mark.parametrize("which", ["same", "matched"])
@pytest.mark.parametrize("vertical_shear", [0., 0.3])
def test_anelastic_full_transfer_identity(which, dilation, vertical_shear):
    r"""Verify D_K^rho-Pi_H=div_rho B_K+endpoint+R_chi on a periodic field."""
    n = 32
    x, y = np.meshgrid(2 * np.pi * np.arange(n) / n, 2 * np.pi * np.arange(n) / n, indexing="ij")
    beta = 0.4
    h = -beta
    H = mollifier_kernel((n, n), (2 * np.pi / n,) * 2, 1.)
    K = H if which == "same" else matched_kernel(H)
    F = lambda value, kernel: filter_horizontal(value, kernel)

    def fields(z):
        f = 1 + vertical_shear * z
        velocity = np.stack((-(beta * f - vertical_shear) * np.cos(x)
                             + np.sin(x) * np.cos(y) + dilation * np.sin(x),
                             -np.cos(x) * np.sin(y), f * np.sin(x)), axis=-1)
        grad = np.zeros((n, n, 3, 3))
        grad[..., 0, 0] = (beta * f - vertical_shear) * np.sin(x) + np.cos(x) * np.cos(y) + dilation * np.cos(x)
        grad[..., 0, 1] = -np.sin(x) * np.sin(y)
        grad[..., 0, 2] = -beta * vertical_shear * np.cos(x)
        grad[..., 1, 0] = np.sin(x) * np.sin(y)
        grad[..., 1, 1] = -np.cos(x) * np.cos(y)
        grad[..., 2, 0] = f * np.cos(x)
        grad[..., 2, 2] = vertical_shear * np.sin(x)
        U = F(velocity, H)
        tau = F(velocity[..., :, None] * velocity[..., None, :], H) - U[..., :, None] * U[..., None, :]
        nonlinear = np.einsum("...ij,...j->...i", grad, velocity)
        n_H, n_K, u_K = F(nonlinear, H), F(nonlinear, K), F(velocity, K)
        energy = np.sum(velocity**2, axis=-1) / 2
        structure = F(2 * energy, K) - 2 * np.sum(velocity * u_K, axis=-1) + 2 * energy
        A = np.sum(U**2, axis=-1)[..., None] * U / 2 + np.einsum("...ij,...j->...i", tau, U)
        B = A - (F(energy[..., None] * velocity, K) + energy[..., None] * velocity) / 2
        B += velocity * structure[..., None] / 4
        return velocity, grad, U, tau, nonlinear, n_H, n_K, u_K, energy, structure, B

    velocity, grad, U, tau, nonlinear, n_H, n_K, u_K, energy, structure, B = fields(0.)
    chi = np.trace(grad, axis1=-2, axis2=-1) + h * velocity[..., 2]
    pi = -np.einsum("...ij,...ij->...", tau, F(grad, H))
    wave = np.fft.fftfreq(n, d=1 / n)
    dx_Bx = np.fft.ifft2(1j * wave[:, None] * np.fft.fft2(B[..., 0])).real
    dy_By = np.fft.ifft2(1j * wave[None, :] * np.fft.fft2(B[..., 1])).real
    step = 0.2
    z_B = [fields(z)[-1][..., 2] for z in (-2 * step, -step, step, 2 * step)]
    dz_Bz = (z_B[0] - 8 * z_B[1] + 8 * z_B[2] - z_B[3]) / (12 * step)
    div_B = dx_Bx + dy_By + dz_Bz + h * B[..., 2]
    endpoint = (np.sum(velocity * n_K, axis=-1) + np.sum(u_K * nonlinear, axis=-1)
                - 2 * np.sum(U * n_H, axis=-1)) / 2

    for origin in ((0, 0), (3, 7), (15, 21)):
        delta = velocity_increments(velocity, origin)
        q = np.sum(delta**2, axis=-1)
        target_chi = np.roll(chi, (-origin[0], -origin[1]), axis=(0, 1))
        correction = -(np.sum(K * target_chi * q) + chi[origin] * structure[origin]) / 4
        correction += (F(energy * chi, K)[origin] + energy[origin] * chi[origin]) / 2
        correction += np.sum(U[origin]**2) / 2 * F(chi, H)[origin]
        correction -= np.dot(U[origin], F(velocity * chi[..., None], H)[origin])
        result = increment_moments(velocity, grad, origin, K, density_log_gradient=h)
        residual = result["transfer"] - pi[origin] - div_B[origin] - endpoint[origin]
        np.testing.assert_allclose(residual, correction, atol=2e-14)
        if dilation == 0:
            assert abs(correction) < 1e-14


def test_rejects_bad_kernel_and_out_of_bounds_origin():
    with pytest.raises(ValueError, match="unit discrete mass"):
        filter_horizontal(np.ones((4, 4)), np.ones((4, 4)))
    with pytest.raises(ValueError, match="origin"):
        velocity_increments(np.zeros((4, 4, 3)), (-1, 0))


def test_matched_filter_is_separation_marginal_of_pairwise_stress():
    rng = np.random.default_rng(814)
    shape = (8, 8)
    u = rng.normal(size=shape + (3,))
    H = mollifier_kernel(shape, (1., 1.), 2.5)
    G = matched_kernel(H)
    separation_weight = np.empty(shape)
    for r in np.ndindex(shape):
        separation_weight[r] = np.sum(H * np.roll(H, tuple(-i for i in r), axis=(0, 1)))
    np.testing.assert_allclose(separation_weight, G, atol=1e-16)

    origin = (2, 1)
    samples = np.roll(u, tuple(-i for i in origin), axis=(0, 1)).reshape(-1, 3)
    delta = samples[:, None, :] - samples[None, :, :]
    weights = H.ravel()
    pair_stress = np.einsum("a,b,abi,abj->ij", weights, weights, delta, delta) / 2
    U_H = filter_horizontal(u, H)
    stress_H = filter_horizontal(u[..., :, None] * u[..., None, :], H) - U_H[..., :, None] * U_H[..., None, :]
    np.testing.assert_allclose(pair_stress, stress_H[origin], atol=1e-14)
    U_G = filter_horizontal(u, G)
    stress_G = filter_horizontal(u[..., :, None] * u[..., None, :], G) - U_G[..., :, None] * U_G[..., None, :]
    assert np.max(np.abs(pair_stress - stress_G[origin])) > 1e-3

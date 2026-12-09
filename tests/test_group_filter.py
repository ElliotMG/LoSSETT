import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss, legval

from lossett.calc.group_filter import _group_filter_samples, group_filter_shell, les_transfer_decomposition
from lossett.calc.cartesian_filter import les_transfer_decomposition as cartesian_les_parts
from lossett.calc.group_increments import group_increment_shell, reconstruct_group_vertical
from lossett.calc.transfer_orientation import les_transfer_orientation
from lossett.filtering.group_kernels import _heat_weight, mollifier_les_fiber_moments


def spherical_quadrature(nlat=16):
    mu, weights = leggauss(nlat)
    phi = 2 * np.pi * np.arange(2 * nlat) / (2 * nlat)
    z, az = np.meshgrid(mu, phi, indexing="ij")
    points = np.stack((np.sqrt(1-z*z)*np.cos(az), np.sqrt(1-z*z)*np.sin(az), z), axis=-1)
    area = np.broadcast_to(weights[:, None] * 2 * np.pi / len(phi), z.shape)
    return points.reshape(-1, 3), area.ravel()


def test_chunked_group_filter_samples_match_full_filter():
    points, weights = spherical_quadrature()
    rng = np.random.default_rng(42)
    vector = rng.normal(size=points.shape)
    tensor = np.einsum("ni,nj->nij", vector, vector)
    origin, scale = np.array([0., 0., 1.]), 0.7
    expected = group_filter_shell(origin, points, vector, tensor, weights, mollifier_scale=scale)
    moments = mollifier_les_fiber_moments(points @ origin, scale)
    chunks = [_group_filter_samples(origin, points[start:start + 37], vector[start:start + 37],
                                    tensor[start:start + 37], weights[start:start + 37],
                                    *(moment[start:start + 37] for moment in moments))
              for start in range(0, len(points), 37)]
    for key in expected:
        np.testing.assert_allclose(sum(chunk[key] for chunk in chunks), expected[key], rtol=0, atol=1e-14)


@pytest.mark.parametrize("origin", [[0., 0., 1.], [1., 0., 0.]])
def test_numba_pairwise_les_filters_match_reference(origin):
    pytest.importorskip("numba")
    from lossett.calc._group_numba import filter_velocity_only, filter_velocity_tensor

    points, weights = spherical_quadrature(8)
    rng = np.random.default_rng(42)
    vector = rng.normal(size=points.shape)
    origin = np.asarray(origin)
    indices = np.flatnonzero(points @ origin > 0.1)
    moments = mollifier_les_fiber_moments(points[indices] @ origin, 0.7)
    tensor = np.einsum("ni,nj->nij", vector[indices], vector[indices])
    expected = _group_filter_samples(origin, points[indices], vector[indices], tensor, weights[indices], *moments)
    filtered, product, mass = filter_velocity_tensor(origin, points, vector, weights, *moments, indices)
    vector_only, vector_mass = filter_velocity_only(origin, points, vector, weights, *moments[:2], indices)
    np.testing.assert_allclose(filtered, expected["vector"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(product, expected["tensor"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mass, expected["kernel_mass"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vector_only, filtered, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vector_mass, mass, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("angle", [
    0., 1e-8, np.arccos(-0.499), np.arccos(-0.501), np.pi - 0.1,
    np.pi - 1.5e-3, np.pi - 1e-3, np.pi - 1e-8, np.pi,
])
def test_numba_les_filters_match_reference_at_transport_endpoints(angle):
    pytest.importorskip("numba")
    from lossett.calc._group_numba import filter_velocity_only, filter_velocity_tensor

    origin = np.array([0., 0., 1.])
    points = np.array([[np.sin(angle), 0., np.cos(angle)]])
    velocity = np.array([[2., -3., 4.]])
    weights = np.array([0.7])
    moments = tuple(np.array([value]) for value in (0.8, 0.6, 0.3))
    tensor = np.einsum("ni,nj->nij", velocity, velocity)
    expected = _group_filter_samples(origin, points, velocity, tensor, weights, *moments)
    indices = np.array([0])
    filtered, product, mass = filter_velocity_tensor(origin, points, velocity, weights, *moments, indices)
    vector_only, vector_mass = filter_velocity_only(origin, points, velocity, weights, *moments[:2], indices)
    np.testing.assert_allclose(filtered, expected["vector"], rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(product, expected["tensor"], rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(mass, expected["kernel_mass"], rtol=0, atol=1e-15)
    np.testing.assert_allclose(vector_only, filtered, rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(vector_mass, mass, rtol=0, atol=1e-15)


def test_spherical_les_parts_are_rotationally_invariant_and_sum_to_transfer():
    rng = np.random.default_rng(814)
    raw = rng.normal(size=(6, 3, 3))
    stress = (raw + raw.swapaxes(-1, -2)) / 2
    gradient = rng.normal(size=stress.shape)
    normal = np.broadcast_to(np.array([0., 0., 1.]), (6, 3))
    parts = les_transfer_decomposition(stress, gradient, normal)
    reference = cartesian_les_parts(stress, gradient)
    for key in parts:
        np.testing.assert_allclose(parts[key], reference[key], atol=2e-15)
    np.testing.assert_allclose(sum(parts.values()), -np.einsum("...ij,...ij->...", stress, gradient))
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rotated = les_transfer_decomposition(
        rotation @ stress @ rotation.T, rotation @ gradient @ rotation.T, normal @ rotation.T
    )
    for key in parts:
        np.testing.assert_allclose(rotated[key], parts[key], atol=3e-15)
    with pytest.raises(ValueError, match="unit"):
        les_transfer_decomposition(stress, gradient, normal * 2)


@pytest.mark.parametrize("phi,psi", [(0., 0.), (np.pi / 4, np.pi / 2), (np.pi / 2, np.pi)])
def test_les_orientation_factors_recover_transfer_and_rotate(phi, psi):
    stress = np.array([[3., 0., 2.], [0., 1., 0.], [2., 0., 1.]])
    strain = np.array([[np.cos(2 * phi), np.sin(2 * phi), np.cos(psi)],
                       [np.sin(2 * phi), -np.cos(2 * phi), np.sin(psi)],
                       [np.cos(psi), np.sin(psi), 0.]])
    normal = np.array([0., 0., 1.])
    factors = les_transfer_orientation(stress, strain, normal)
    parts = les_transfer_decomposition(stress, strain, normal)
    assert factors["horizontal_energy"] == pytest.approx(2.)
    assert factors["horizontal_anisotropy"] == pytest.approx(0.5)
    assert factors["deviatoric_strain_magnitude"] == pytest.approx(1.)
    assert factors["cos_twice_principal_angle"] == pytest.approx(np.cos(2 * phi))
    assert factors["cos_principal_angle"] == pytest.approx(np.cos(phi), abs=1e-8)
    assert factors["cos_mixed_angle"] == pytest.approx(np.cos(psi))
    assert (-2 * factors["horizontal_energy"] * factors["horizontal_anisotropy"]
            * factors["deviatoric_strain_magnitude"] * factors["cos_twice_principal_angle"]
            == pytest.approx(parts["horizontal_deviatoric"]))
    assert (-2 * factors["mixed_stress_magnitude"] * factors["mixed_strain_magnitude"]
            * factors["cos_mixed_angle"] == pytest.approx(parts["mixed"]))

    rotation, _ = np.linalg.qr(np.random.default_rng(42).normal(size=(3, 3)))
    rotated = les_transfer_orientation(rotation @ stress @ rotation.T,
                                       rotation @ strain @ rotation.T, rotation @ normal)
    for key in factors:
        assert rotated[key] == pytest.approx(factors[key], abs=1e-8)


def test_les_orientation_undefined_factors_are_nan():
    normal = np.array([0., 0., 1.])
    factors = les_transfer_orientation(np.zeros((3, 3)), np.eye(3), normal)
    for key in ("horizontal_anisotropy", "cos_twice_principal_angle", "cos_principal_angle",
                "cos_mixed_angle"):
        assert np.isnan(factors[key])
    assert factors["deviatoric_stress_magnitude"] == 0
    assert factors["mixed_stress_magnitude"] == 0
    indefinite = les_transfer_orientation(np.diag([1., -1., 0.]), np.diag([1., -1., 0.]), normal)
    assert np.isnan(indefinite["horizontal_anisotropy"])
    assert indefinite["cos_twice_principal_angle"] == pytest.approx(1.)
    with pytest.raises(ValueError, match="unit"):
        les_transfer_orientation(np.eye(3), np.eye(3), normal * 2)


def test_row_normalized_filter_preserves_constants_but_not_global_mean():
    r"""Check \(\mathcal F_{\rm row}1=1\), but not necessarily
    \(\sum_iw_i\mathcal F_{\rm row}f_i=\sum_iw_if_i\)."""
    points = np.concatenate((np.eye(3), -np.eye(3)))
    weights = np.pi * np.array([.2, .3, .8, .2, .3, 2.2])
    tensors = points[:, :, None] * points[:, None, :]
    f = points[:, 2]**2

    def filter_radial(values, normalization):
        return [
            group_filter_shell(
                x, points, values[:, None] * points, tensors, weights,
                heat_time=0.3, quadrature_tolerance=10, normalization=normalization,
            )
            for x in points
        ]

    constants = filter_radial(np.ones(6), "row")
    np.testing.assert_allclose([r["vector"] @ x for r, x in zip(constants, points)], 1, atol=1e-14)
    raw = filter_radial(f, "none")
    row = filter_radial(f, "row")
    np.testing.assert_allclose([r["kernel_mass"] for r in row], [r["kernel_mass"] for r in raw])
    for unnormalized, normalized in zip(raw, row):
        np.testing.assert_allclose(normalized["vector"], unnormalized["vector"] / unnormalized["kernel_mass"])
        np.testing.assert_allclose(normalized["tensor"], unnormalized["tensor"] / unnormalized["kernel_mass"])
    filtered_mean = weights @ np.array([r["vector"] @ x for r, x in zip(row, points)]) / (4 * np.pi)
    input_mean = weights @ f / (4 * np.pi)
    assert abs(filtered_mean - input_mean) > 0.01


def test_filter_rejects_unknown_normalization():
    points, weights = spherical_quadrature(4)
    with pytest.raises(ValueError, match="normalization"):
        group_filter_shell(
            points[0], points, points, np.zeros((len(points), 3, 3)), weights,
            heat_time=0.3, normalization="sinkhorn",
        )


def test_row_normalization_changes_filter_gradient_commutator():
    r"""Check \(C_{\rm row}=C_{\rm raw}/Z+(\mathcal F f)\nabla Z/Z^2\),
    where \(C=\mathcal F\nabla f-\nabla\mathcal F f\) and \(Z=\mathcal F1\)."""
    points = np.concatenate((np.eye(3), -np.eye(3)))
    weights = np.pi * np.array([.2, .3, .8, .2, .3, 2.2])
    tensors = np.zeros((6, 3, 3))
    a = np.array([.3, .5, .8])
    f = points @ a
    gradient = a - f[:, None] * points
    x = np.array([0., 0., 1.])
    tangent = np.array([1., 0., 0.])
    step = 1e-5

    def scalar_at(origin, normalization):
        result = group_filter_shell(
            origin, points, f[:, None] * points, tensors, weights,
            heat_time=0.3, quadrature_tolerance=10, normalization=normalization,
        )
        return result["vector"] @ origin, result["kernel_mass"]

    plus = x * np.cos(step) + tangent * np.sin(step)
    minus = x * np.cos(step) - tangent * np.sin(step)
    raw, mass = scalar_at(x, "none")
    raw_plus, mass_plus = scalar_at(plus, "none")
    raw_minus, mass_minus = scalar_at(minus, "none")
    row_plus, _ = scalar_at(plus, "row")
    row_minus, _ = scalar_at(minus, "row")
    filtered_gradient = group_filter_shell(
        x, points, gradient, tensors, weights, heat_time=0.3, quadrature_tolerance=10,
    )["vector"] @ tangent
    raw_commutator = filtered_gradient - (raw_plus - raw_minus) / (2 * step)
    row_commutator = filtered_gradient / mass - (row_plus - row_minus) / (2 * step)
    mass_gradient = (mass_plus - mass_minus) / (2 * step)
    assert abs(row_commutator - raw_commutator) > 1e-3
    np.testing.assert_allclose(row_commutator, raw_commutator / mass + raw * mass_gradient / mass**2, atol=1e-9)


def test_tensor_filter_matches_explicit_fiber_rotations():
    r"""Check \(\mathcal F_2 T=\int H(R)\,R^*T\,dR\) by explicit fiber rotations."""
    x = np.array([0., 0., 1.])
    y = np.array([[0.6, 0., 0.8], [-0.8, 0., 0.6]])
    rng = np.random.default_rng(42)
    vectors = rng.normal(size=(2, 3))
    tensors = rng.normal(size=(2, 3, 3))
    weights = np.array([2 * np.pi, 2 * np.pi])
    time = 0.3
    result = group_filter_shell(x, y, vectors, tensors, weights, heat_time=time, quadrature_tolerance=100)
    psi = 2 * np.pi * np.arange(2048) / 2048
    c, s = np.cos(psi), np.sin(psi)
    spin = np.zeros((len(psi), 3, 3))
    spin[:, 0, 0] = c
    spin[:, 0, 1] = s
    spin[:, 1, 0] = -s
    spin[:, 1, 1] = c
    spin[:, 2, 2] = 1
    expected_v = np.zeros(3)
    expected_t = np.zeros((3, 3))
    for i in range(len(y)):
        e1 = np.array([y[i, 2], 0., -y[i, 0]])
        frame = np.stack((e1, [0., 1., 0.], y[i]), axis=1)
        rotation = np.einsum("nij,jk->nik", spin, frame.T)
        W = _heat_weight((1 + y[i, 2]) * (1 + c) / 2 - 1, time) / (4 * np.pi)
        expected_v += weights[i] * np.mean(W[:, None] * np.einsum("nij,j->ni", rotation, vectors[i]), axis=0)
        expected_t += weights[i] * np.mean(
            W[:, None, None] * np.einsum("nik,kl,njl->nij", rotation, tensors[i], rotation), axis=0
        )
    np.testing.assert_allclose(result["vector"], expected_v, atol=1e-12)
    np.testing.assert_allclose(result["tensor"], expected_t, atol=1e-12)


@pytest.mark.parametrize("kernel", ["heat", "mollifier"])
def test_group_filter_full_vector_and_tensor_harmonics(kernel):
    r"""Check \(\mathcal F_1 v=m_1v\) and \(\mathcal F_2T=T_{\rm iso}+m_2(T-T_{\rm iso})\)."""
    points, weights = spherical_quadrature(80 if kernel == "mollifier" else 30)
    x = np.array([0.3, -0.4, np.sqrt(0.75)])
    vector = np.array([0.7, -0.2, 0.4])
    tensor = np.outer(vector, vector)
    if kernel == "heat":
        args = {"heat_time": 0.35}
        m1, m2 = np.exp(-0.35 * 2), np.exp(-0.35 * 6)
    else:
        scale = 0.6
        args = {"mollifier_scale": scale}
        mu, w = leggauss(300)
        lower = np.cos(2 * scale)
        m = lower + (1 - lower) * (mu + 1) / 2
        profile = np.exp(-1 / (1 - (np.arccos(m) / (2 * scale))**2))
        m1, m2 = [np.dot(w * profile, legval(m, [0] * n + [1])) / np.dot(w, profile) for n in (1, 2)]
    result = group_filter_shell(
        x, points, np.broadcast_to(vector, points.shape),
        np.broadcast_to(tensor, (len(points), 3, 3)), weights, **args
    )
    iso = np.trace(tensor) * np.eye(3) / 3
    np.testing.assert_allclose(result["vector"], m1 * vector, atol=3e-7)
    np.testing.assert_allclose(result["tensor"], iso + m2 * (tensor - iso), atol=3e-7)


def test_mollifier_les_moments_against_abel_fiber_integral():
    scale = 0.6
    lower = np.cos(2 * scale)
    roots, quadrature = leggauss(200)
    mu_nodes = lower + (1 - lower) * (roots + 1) / 2
    theta = np.arccos(mu_nodes)
    profile = np.exp(-1 / (1 - (theta / (2 * scale))**2))
    normalization = np.pi * (1 - lower) * (quadrature @ profile)
    psi = 2 * np.pi * np.arange(2048) / 2048
    c = np.cos(psi)
    for mu in (0.25, 0.85):
        z = (1 + mu) * (1 + c) / 4
        upper = np.sqrt(np.maximum(z - (1 + lower) / 2, 0))
        u = upper[:, None] * (roots[None, :] + 1) / 2
        x = z[:, None] - u**2
        angle = np.arccos(np.clip(2 * x - 1, -1, 1))
        r = angle / (2 * scale)
        derivative = np.zeros_like(angle)
        valid = (r < 1) & (angle > 0)
        derivative[valid] = (
            np.exp(-1 / (1 - r[valid]**2)) / normalization
            * angle[valid] / (scale**2 * np.sin(angle[valid]) * (1 - r[valid]**2)**2)
        )
        weight = 8 * np.pi * np.sqrt(z) * upper / 2 * (derivative @ quadrature)
        expected = np.array([np.mean(weight * factor) / (4 * np.pi)
                             for factor in (np.ones_like(c), c, 2*c*c - 1)])
        actual = np.array(mollifier_les_fiber_moments(mu, scale))
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-8)


@pytest.mark.parametrize(
    ("scale", "degree", "expected"),
    [(0.1, 29, -0.0117080023184), (0.6, 5, -0.0495582411597)],
)
def test_mollifier_cannot_be_a_real_matched_kernel_at_this_scale(scale, degree, expected):
    r"""A real matched convolution \(H*H\) has multipliers \(m_\ell^2\geq0\)."""
    mu, weights = leggauss(400)
    lower = np.cos(2 * scale)
    x = lower + (1 - lower) * (mu + 1) / 2
    profile = np.exp(-1 / (1 - (np.arccos(x) / (2 * scale))**2))
    response = weights @ (profile * legval(x, [0] * degree + [1])) / (weights @ profile)
    np.testing.assert_allclose(response, expected, atol=1e-10)
    assert response < 0


def test_matched_les_shell_identity_with_anelastic_flow():
    r"""Check the local and shell-averaged matched anelastic identities.

    With \(G=H*H\), \(S_G=\langle|\delta_Ru|^2\rangle_G\), and
    \(\nabla_\rho\cdot B=\rho^{-1}\nabla\cdot(\rho B)\), the tested local form is
    \[
    D_G-\Pi_H=\nabla_\rho\cdot B+
    \tfrac12[u\cdot\mathcal F_G n+(\mathcal F_Gu)\cdot n
             -2(\mathcal F_Hu)\cdot(\mathcal F_Hn)],
    \quad B=A_H-\tfrac12[\mathcal F_G(eu)+eu]+\tfrac14uS_G.
    \]
    The second term is the divergence of the commutator flux, not that flux
    itself. The test also checks the shell mean against the radial divergence
    \((\rho r^2)^{-1}\partial_r(\rho r^2\overline{B_r})\).
    """
    points, weights = spherical_quadrature(8)
    time = 0.4
    radius = 1.3
    step = 1e-4

    def field(position):
        x, y, z = np.moveaxis(position, -1, 0)
        r2 = np.sum(position**2, axis=-1)
        p = x + x*y + x*z + y*z + 0.3*z*z
        dp = np.stack((1+y+z, x+z, x+y+0.6*z), axis=-1)
        hess = np.array([[0., 1., 1.], [1., 0., 1.], [1., 1., 0.6]])
        mass = np.stack((2*y*p + r2*dp[..., 1], -2*x*p - r2*dp[..., 0], np.zeros_like(x)), axis=-1)
        dm = np.zeros(position.shape[:-1] + (3, 3))
        dm[..., 0, :] = (2*np.eye(3)[1]*p[..., None] + 2*y[..., None]*dp
                         + 2*position*dp[..., 1, None] + r2[..., None]*hess[1])
        dm[..., 1, :] = -(2*np.eye(3)[0]*p[..., None] + 2*x[..., None]*dp
                          + 2*position*dp[..., 0, None] + r2[..., None]*hess[0])
        rho = 1 + r2
        return mass / rho[..., None], dm / rho[..., None, None] - mass[..., :, None] * (2*position)[..., None, :] / rho[..., None, None]**2

    def samples(r):
        velocity, jac = field(r * points)
        w = np.sum(velocity * points, axis=1)
        v = velocity - w[:, None] * points
        projection = np.eye(3) - points[:, :, None] * points[:, None, :]
        grad = np.einsum("nik,nkl,nlj->nij", projection, jac, projection) - w[:, None, None] * projection / r
        gradw = np.einsum("nji,nj->ni", jac, points)
        gradw -= np.sum(gradw * points, axis=1)[:, None] * points
        gradw += v / r
        return velocity, grad, gradw

    def filtered(x, velocity):
        result = group_filter_shell(
            x / np.linalg.norm(x), points, velocity,
            velocity[:, :, None] * velocity[:, None, :], weights,
            heat_time=time, quadrature_tolerance=1e-4,
        )
        U = result["vector"]
        return U, result["tensor"] - np.outer(U, U)

    levels = radius + np.array([-step, 0., step])
    outputs = []
    for r in levels:
        velocity, grad, gradw = samples(r)
        shell = []
        for origin, u in zip(points, velocity):
            inc = group_increment_shell(origin, u, points, velocity, grad, gradw, weights, radius=r, heat_time=time)
            U, stress = filtered(r * origin, velocity)
            wr = u @ origin
            flux = ((U @ U / 2) * (U @ origin) + (U @ stress) @ origin
                    - (u @ u / 2) * wr + wr * inc["structure"] / 4)
            shell.append((inc, flux, U, stress))
        outputs.append((velocity, shell))

    differences = []
    local_index = 23
    for i, origin in enumerate(points):
        incs = [o[1][i][0] for o in outputs]
        vertical = reconstruct_group_vertical(
            levels, levels, origin, np.array([o[0][i] for o in outputs]),
            np.array([inc["structure"] for inc in incs]),
            np.array([inc["vertical_flux"] for inc in incs]),
            np.array([inc["mixed_moment"] for inc in incs]),
            fluid="anelastic", reference_density=1 + levels**2,
        )[1]
        gradient = np.empty((3, 3))
        x = radius * origin
        for j, axis in enumerate(np.eye(3)):
            xp, xm = x + step * axis, x - step * axis
            up = filtered(xp, samples(np.linalg.norm(xp))[0])[0]
            um = filtered(xm, samples(np.linalg.norm(xm))[0])[0]
            gradient[:, j] = (up - um) / (2 * step)
        stress = outputs[1][1][i][3]
        les = -np.sum(stress * gradient)
        differences.append((incs[1]["horizontal"] + vertical, les))
        if i == local_index:
            local_left = differences[-1][0] - les
    means = weights @ np.array(differences) / (4 * np.pi)
    mean_flux = np.array([weights @ np.array([sample[1] for sample in o[1]]) / (4 * np.pi) for o in outputs])
    rho = 1 + levels**2
    rhs = ((rho[2]*levels[2]**2*mean_flux[2] - rho[0]*levels[0]**2*mean_flux[0])
           / (2*step*rho[1]*radius**2))
    assert abs(means[1]) > 1e-4
    assert abs(rhs) > 1e-4
    np.testing.assert_allclose(means[0] - means[1], rhs, rtol=2e-7, atol=1e-7)

    def filter_vector(x, vector, filter_time):
        return group_filter_shell(
            x / np.linalg.norm(x), points, vector, np.zeros((len(points), 3, 3)),
            weights, heat_time=filter_time, quadrature_tolerance=1e-4,
        )["vector"]

    def base_flux(x):
        r = np.linalg.norm(x)
        normal = x / r
        velocity, grad, gradw = samples(r)
        u, _ = field(x)
        U, stress = filtered(x, velocity)
        inc = group_increment_shell(normal, u, points, velocity, grad, gradw, weights, radius=r, heat_time=time)
        energy_velocity = np.sum(velocity**2, axis=1)[:, None] * velocity / 2
        filtered_energy_velocity = filter_vector(x, energy_velocity, 2 * time)
        A = (U @ U / 2) * U + stress @ U
        return (1 + r*r) * (
            A - (filtered_energy_velocity + (u @ u / 2) * u) / 2 + u * inc["structure"] / 4
        )

    x = radius * points[local_index]
    divergence = sum(
        (base_flux(x + step * axis)[j] - base_flux(x - step * axis)[j]) / (2 * step)
        for j, axis in enumerate(np.eye(3))
    ) / (1 + radius**2)
    u, jac = field(x)
    n = jac @ u
    target_u, target_jac = field(radius * points)
    target_n = np.einsum("nij,nj->ni", target_jac, target_u)
    U = outputs[1][1][local_index][2]
    filtered_n = filter_vector(x, target_n, time)
    group_n = filter_vector(x, target_n, 2 * time)
    group_u = filter_vector(x, target_u, 2 * time)
    commutator_divergence = (u @ group_n + group_u @ n - 2 * U @ filtered_n) / 2
    local_right = divergence + commutator_divergence
    assert abs(local_left) > 1e-3
    np.testing.assert_allclose(local_left, local_right, rtol=2e-7, atol=1e-7)

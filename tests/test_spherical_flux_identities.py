import numpy as np
from numpy.polynomial.legendre import leggauss

from lossett.calc.group_filter import group_filter_shell
from lossett.filtering.group_kernels import _heat_weight


def test_group_increment_nonlinear_tendency_matches_filtered_expansion():
    r"""Compare explicit rotation-fiber integration with the filtered expansion.

    For isometric pullbacks and normalized weights,
    \[
    -\tfrac12\langle\delta_R u\cdot\delta_R n\rangle_R
    =\tfrac12\big[(\mathcal F u)\cdot n+u\cdot\mathcal F n
    -\mathcal F(u\cdot n)-u\cdot n\big].
    \]
    The discrete expansion uses the computed kernel mass in the final term.
    The manufactured n is independent of u; no momentum equation is tested.
    """
    nodes, gauss_weights = leggauss(24)
    longitude = 2 * np.pi * np.arange(48) / 48
    z, phi = np.meshgrid(nodes, longitude, indexing="ij")
    sin_theta = np.sqrt(1 - z * z)
    y = np.stack((sin_theta * np.cos(phi), sin_theta * np.sin(phi), z), axis=-1).reshape(-1, 3)
    weights = np.broadcast_to(gauss_weights[:, None] * 2 * np.pi / len(longitude), z.shape).ravel()
    x = np.array([0., 0., 1.])
    heat_time = 0.3

    def fields(p):
        a, b, c = np.moveaxis(p, -1, 0)
        velocity = np.stack((1 + a * b, b + c, a - 0.4 * c), axis=-1)
        nonlinear = np.stack((b * b - c, a * c + 0.5, a - b * c), axis=-1)
        return velocity, nonlinear

    u, nonlinear = fields(y)
    ux, nx = fields(x)
    empty_tensors = np.zeros((len(y), 3, 3))
    filtered_u = group_filter_shell(x, y, u, empty_tensors, weights, heat_time=heat_time)
    filtered_n = group_filter_shell(x, y, nonlinear, empty_tensors, weights, heat_time=heat_time)

    cos_phi, sin_phi = np.cos(phi).ravel(), np.sin(phi).ravel()
    sin_theta, z = sin_theta.ravel(), z.ravel()
    tangent_y = np.stack((z * cos_phi, z * sin_phi, -sin_theta), axis=-1)
    tangent_x = np.stack((cos_phi, sin_phi, np.zeros_like(cos_phi)), axis=-1)
    azimuth = np.stack((-sin_phi, cos_phi, np.zeros_like(cos_phi)), axis=-1)
    frame_y = np.stack((tangent_y, azimuth, y), axis=-1)
    frame_x = np.stack((tangent_x, azimuth, np.broadcast_to(x, y.shape)), axis=-1)
    transported_u = np.einsum("nij,nkj,nk->ni", frame_x, frame_y, u)
    transported_n = np.einsum("nij,nkj,nk->ni", frame_x, frame_y, nonlinear)
    psi = 2 * np.pi * np.arange(256) / 256
    cos_psi, sin_psi = np.cos(psi), np.sin(psi)

    def rotate(v):
        return (cos_psi[None, :, None] * v[:, None, :]
                + sin_psi[None, :, None] * np.cross(x, v)[:, None, :]
                + (1 - cos_psi)[None, :, None] * v[:, None, 2, None] * x)

    kernel = _heat_weight((1 + z[:, None]) * (1 + cos_psi[None, :]) / 2 - 1, heat_time) / (4 * np.pi)
    du, dn = rotate(transported_u) - ux, rotate(transported_n) - nx
    direct = -0.5 * weights @ np.mean(kernel * np.sum(du * dn, axis=-1), axis=1)
    scalar = weights @ (np.mean(kernel, axis=1) * np.sum(u * nonlinear, axis=1))
    mass = weights @ np.mean(kernel, axis=1)
    expansion = 0.5 * (filtered_u["vector"] @ nx + ux @ filtered_n["vector"]
                       - scalar - mass * (ux @ nx))

    np.testing.assert_allclose(mass, 1., atol=1e-12)
    assert abs(direct) > 1e-3
    np.testing.assert_allclose(direct, expansion, rtol=0, atol=1e-12)

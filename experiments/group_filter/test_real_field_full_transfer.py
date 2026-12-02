import numpy as np
import pytest

from lossett.calc.compute_group_increments import _solid_angles
from real_field_full_transfer import cartesian_jacobian_from_neighbors, compare_at


def test_cartesian_jacobian_from_spherical_neighbor_values():
    r"""Recover \(\nabla V\) for \(V(x)=Ax+b\) using spherical neighbor differences."""
    latitude, longitude, radius = 0.6, -1.2, 4.
    step = 1e-4
    matrix = np.array([[0.2, 0.3, -0.5], [0.4, -0.1, 0.8], [-0.2, 0.7, 0.9]])
    offset = np.array([3., 1., -2.])

    def direction(lat, lon):
        return np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])

    def value(lat, lon):
        return matrix @ (radius * direction(lat, lon)) + offset

    actual = cartesian_jacobian_from_neighbors(
        latitude, longitude, radius, step, step,
        value(latitude, longitude - step), value(latitude, longitude + step),
        value(latitude - step, longitude), value(latitude + step, longitude),
        matrix @ direction(latitude, longitude),
    )
    np.testing.assert_allclose(actual, matrix, rtol=0, atol=2e-9)


@pytest.mark.parametrize("normalization", ["none", "row"])
@pytest.mark.parametrize("dilation", [0., 0.13])
def test_full_transfer_identity_converges_with_continuity_correction(normalization, dilation):
    r"""Verify \(D_K-\Pi_H=\nabla\cdot B_K+C_K+R_\chi\) for \(K=H,G\)."""
    radii = 1.3 + np.array([-0.001, 0., 0.001])
    pressure = 10. - radii
    density = np.ones(3)

    def evaluate(nlat):
        latitude = np.linspace(-np.pi / 2, np.pi / 2, nlat)
        longitude = np.arange(2 * (nlat - 1)) * 2 * np.pi / (2 * (nlat - 1))
        lat, lon = np.meshgrid(latitude, longitude, indexing="ij")
        points = np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)
        projector = np.eye(3) - points[..., :, None] * points[..., None, :]
        velocity, gradients, gradw, nonlinear = [], [], [], []
        for radius in radii:
            x, y, z = np.moveaxis(radius * points, -1, 0)
            u = np.stack((y * z, x * z, -2 * x * y), axis=-1) + dilation * radius * points
            jac = np.zeros(points.shape[:-1] + (3, 3))
            jac[..., 0, 1], jac[..., 0, 2] = z, y
            jac[..., 1, 0], jac[..., 1, 2] = z, x
            jac[..., 2, 0], jac[..., 2, 1] = -2 * y, -2 * x
            jac += dilation * np.eye(3)
            w = np.sum(u * points, axis=-1)
            v = u - w[..., None] * points
            gradients.append(projector @ jac @ projector - w[..., None, None] * projector / radius)
            gradw.append(np.einsum("...ij,...kj,...k->...i", projector, jac, points) + v / radius)
            nonlinear.append(np.einsum("...ij,...j->...i", jac, u))
            velocity.append(u)
        row, col = 3 * (nlat - 1) // 4, (nlat - 1) // 4
        return compare_at(
            row, col, latitude, longitude, pressure, radii, density, 1., points,
            _solid_angles(latitude, longitude), np.stack(velocity), np.stack(gradients),
            np.stack(gradw), np.stack(nonlinear), np.full((3,) + points.shape[:2], 3 * dilation),
            0.4, normalization, 10.,
        )

    coarse, fine = evaluate(33), evaluate(129)
    for label in ("same", "matched"):
        assert abs(fine[label]["increment_transfer"]) + abs(fine[label]["les_transfer"]) > 1e-4
        assert abs(fine[label]["continuity_corrected_residual"]) < abs(coarse[label]["continuity_corrected_residual"])
        scale = max(abs(fine[label][name]) for name in
                    ("increment_transfer", "les_transfer", "flux_divergence", "endpoint_commutator"))
        assert abs(fine[label]["continuity_corrected_residual"]) < 0.02 * scale
        np.testing.assert_allclose(
            fine[label]["left_minus_right"],
            sum(fine[label][name] for name in
                ("transport_chain_residual", "energy_chain_residual", "les_chain_residual")),
            atol=1e-13,
        )
        if dilation:
            assert abs(fine[label]["continuity_correction"]) > 0.05 * scale
        else:
            assert fine[label]["continuity_correction"] == pytest.approx(0., abs=1e-14)
        np.testing.assert_allclose(fine[label]["increment_tendency_expansion"],
                                   fine[label]["increment_tendency_explicit"], atol=1e-12)

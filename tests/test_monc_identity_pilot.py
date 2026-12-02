import numpy as np

from experiments.cartesian.monc_identity_pilot import _collocate_horizontal, _native_continuity


def test_monc_c_grid_collocation_uses_left_and_lower_faces_periodically():
    u = np.broadcast_to(np.arange(4)[None, :, None], (2, 4, 6))
    v = np.broadcast_to(np.arange(6)[None, None, :], (2, 4, 6))
    w = np.zeros_like(u)
    collocated = _collocate_horizontal(u, v, w)
    assert collocated[0, 0, 0, 0] == 1.5
    assert collocated[0, 0, 0, 1] == 2.5
    assert collocated[0, 2, 3, 0] == 1.5
    assert collocated[0, 2, 3, 1] == 2.5


def test_native_continuity_uses_density_weighted_vertical_flux():
    u = np.ones((2, 4, 6))
    v = np.ones_like(u)
    w = np.broadcast_to(np.array([1., 2., 4.])[:, None, None], (3, 4, 6))
    rho_z = np.array([4., 3., 2.])
    rho_zn = np.array([3.5, 2.5])
    actual = _native_continuity(u, v, w, rho_z, rho_zn, (2., 3.), np.array([2., 2.]))
    np.testing.assert_allclose(actual[:, 0, 0], [1 / 3.5, 1 / 2.5])

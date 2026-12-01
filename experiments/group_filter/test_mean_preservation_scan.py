import numpy as np
import pytest

from lossett.calc.compute_group_increments import _solid_angles
from mean_preservation_scan import ring_average_filter, zonal_field_statistics


def test_ring_averages_match_explicit_full_grid_filter():
    r"""Check \(\overline{\mathcal F f}(\phi_i)=
    \sum_jw_j\sum_kG(\phi_i,\phi_j,\lambda_k)\overline f(\phi_j)\)."""
    latitude = np.linspace(-np.pi / 2, np.pi / 2, 7)
    longitude = 2 * np.pi * np.arange(12) / 12
    la, lo = np.meshgrid(latitude, longitude, indexing="ij")
    points = np.stack((np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)), axis=-1)
    field = np.sin(la)**2 + np.cos(la) * np.cos(lo) + .3 * np.sin(la) * np.sin(2 * lo)
    weights = _solid_angles(latitude, longitude)
    support = 1.1
    kernel = lambda distance: 1 + np.cos(distance)
    actual, mass = ring_average_filter(latitude, len(longitude), weights[:, 0], field.mean(axis=1)[:, None],
                                       support, kernel)
    reference = np.empty_like(field)
    reference_mass = np.empty_like(field)
    for i, j in np.ndindex(field.shape):
        distance = np.arccos(np.clip(points @ points[i, j], -1, 1))
        weighted_kernel = weights * np.where(distance < support, kernel(distance), 0.)
        reference[i, j] = np.sum(weighted_kernel * field)
        reference_mass[i, j] = np.sum(weighted_kernel)
    np.testing.assert_allclose(actual[:, 0], reference.mean(axis=1), rtol=0, atol=1e-14)
    np.testing.assert_allclose(mass, reference_mass.mean(axis=1), rtol=0, atol=1e-14)
    np.testing.assert_allclose(actual[:, 0] / mass, (reference / reference_mass).mean(axis=1), atol=1e-14)


def test_ring_average_filter_rejects_zero_mass():
    latitude = np.linspace(-np.pi / 2, np.pi / 2, 5)
    with pytest.raises(ValueError, match="kernel mass"):
        ring_average_filter(latitude, 8, np.ones(5), np.ones((5, 1)), 1., lambda d: np.zeros_like(d))


def test_zonal_statistics_use_float64_for_float32_input():
    u = np.array([[10000., 10001., 10002., 10003.]], dtype=np.float32)
    v = np.ones_like(u)
    w = np.array([[.1, .2, .3, .4]], dtype=np.float32)
    zonal, squares = zonal_field_statistics(u, v, w)
    energy = (u.astype(float)**2 + v.astype(float)**2 + w.astype(float)**2) / 2
    np.testing.assert_allclose(zonal[0, 2], np.mean(energy), rtol=0, atol=1e-8)
    np.testing.assert_allclose(squares[0, 2], np.mean(energy**2), rtol=0, atol=1)

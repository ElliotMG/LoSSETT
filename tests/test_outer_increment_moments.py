import numpy as np
import pytest

pytest.importorskip("numba")

from experiments.group_filter.outer_increment_moments import accumulate_outer_moments
from lossett.calc.compute_group_increments import _solid_angles
from lossett.calc.group_increments import group_increment_shell
from lossett.filtering.group_kernels import mollifier_fiber_moments


@pytest.mark.parametrize("scale", [0.35, 0.55])
def test_outer_moments_match_reference_shell(scale):
    latitude = np.linspace(-np.pi / 2, np.pi / 2, 7)
    longitude = np.arange(12) * 2 * np.pi / 12
    lat, lon = np.meshgrid(latitude, longitude, indexing="ij")
    points = np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)
    directions = points.reshape(-1, 3)
    weights = _solid_angles(latitude, longitude).ravel()
    rng = np.random.default_rng(42)
    velocity = rng.normal(size=directions.shape)
    zero_grad = np.zeros((len(directions), 3, 3))
    zero_gradw = np.zeros_like(velocity)
    for row, col in ((0, 0), (1, 3), (3, 7), (5, 11), (6, 0)):
        index = row * len(longitude) + col
        x, u = directions[index], velocity[index]
        mu = np.clip(directions @ x, -1, 1)
        g, h, _ = mollifier_fiber_moments(mu, scale)
        actual = accumulate_outer_moments(x, u, directions, velocity, weights, g, h,
                                          np.arange(len(directions)))
        reference = group_increment_shell(x, u, directions, velocity, zero_grad, zero_gradw,
                                          weights, radius=2., mollifier_scale=scale,
                                          decomposition=True)
        expected = [reference["structure"], reference["vertical_flux"], *reference["mixed_moment"],
                    reference["structure_horizontal"], reference["structure_vertical"],
                    reference["vertical_flux_normal"], reference["vertical_flux_mixed"]]
        np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)

import numpy as np
import pytest

from experiments.group_filter.disk_group_fft import build_kernels
from experiments.group_filter.fft_increment_split import (
    evaluate_row, prepare_split_fields, reconstruct_increment,
)
from lossett.calc.compute_group_increments import _solid_angles
from lossett.calc.group_increments import group_increment_shell


@pytest.mark.parametrize("scale", [0.35, 0.55])
def test_fft_split_and_radial_reconstruction_match_reference(scale):
    latitude = np.linspace(-np.pi / 2, np.pi / 2, 7)
    longitude = 0.37 + np.arange(12) * 2 * np.pi / 12
    lat, lon = np.meshgrid(latitude, longitude, indexing="ij")
    points = np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)
    rng = np.random.default_rng(42)
    projector = np.eye(3) - points[..., :, None] * points[..., None, :]
    weights = _solid_angles(latitude, longitude)
    radii = np.array([2., 2.2, 2.4])
    velocities = rng.normal(size=(3, *points.shape))
    gradients = np.stack([
        np.einsum("...ij,...jk,...kl->...il", projector, rng.normal(size=projector.shape), projector)
        for _ in radii])
    gradw = np.stack([
        np.einsum("...ij,...j->...i", projector, rng.normal(size=points.shape))
        for _ in radii])
    fields = [prepare_split_fields(latitude, longitude, velocities[i], gradients[i],
                                   gradw[i], weights, radius)
              for i, radius in enumerate(radii)]
    raw_names = ("horizontal", "structure", "vertical_flux")
    split_names = ("horizontal_isotropic", "horizontal_mixed", "structure_horizontal",
                   "structure_vertical", "vertical_flux_normal", "vertical_flux_mixed")
    for row in (0, 1, 3, 5, 6):
        target_rows, kernels = build_kernels(latitude, len(longitude), row, scale)
        fft = [evaluate_row(field, row, target_rows, kernels) for field in fields]
        for col in (0, 3, 7, 11):
            references = [group_increment_shell(
                points[row, col], velocities[i, row, col], points.reshape(-1, 3),
                velocities[i].reshape(-1, 3), gradients[i].reshape(-1, 3, 3),
                gradw[i].reshape(-1, 3), weights.ravel(), radius=radius,
                mollifier_scale=scale, decomposition=True)
                for i, radius in enumerate(radii)]
            reference_raw = np.array([
                [*(result[name] for name in raw_names), *result["mixed_moment"], result["kernel_mass"]]
                for result in references])
            reference_split = np.array([[result[name] for name in split_names] for result in references])
            raw = np.stack([result[0][col] for result in fft])
            split = np.stack([result[1][col] for result in fft])
            np.testing.assert_allclose(raw, reference_raw, rtol=2e-10, atol=2e-10)
            np.testing.assert_allclose(split, reference_split, rtol=2e-10, atol=2e-10)
            origin_velocities = velocities[:, row, col]
            actual = reconstruct_increment(points[row, col], origin_velocities, radii, radii, raw, split)
            expected = reconstruct_increment(points[row, col], origin_velocities, radii, radii,
                                             reference_raw, reference_split)
            np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-10)
            np.testing.assert_allclose(actual[0], actual[1:].sum(), rtol=2e-10, atol=2e-10)

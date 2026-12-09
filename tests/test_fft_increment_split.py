import numpy as np
import pytest

from experiments.group_filter.disk_group_fft import build_kernels
from experiments.group_filter.fft_increment_split import (
    evaluate_row, prepare_split_fields, reconstruct_increment,
)
from lossett.calc.compute_group_increments import _solid_angles
from lossett.calc.group_increments import _group_increment_shell, group_increment_shell
from lossett.calc.spherical_fft_increment_filter import calculate_increment
from lossett.filtering.group_kernels import mollifier_les_fiber_moments


@pytest.mark.parametrize("scale", [0.35, 0.55])
@pytest.mark.parametrize("atmosphere", ["shallow", "deep"])
@pytest.mark.parametrize("relationship", ["matched", "same"])
def test_fft_split_and_radial_reconstruction_match_reference(scale, atmosphere, relationship):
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
                                   gradw[i], weights, radius, atmosphere=atmosphere)
              for i, radius in enumerate(radii)]
    raw_names = ("horizontal", "structure", "vertical_flux")
    split_names = ("horizontal_isotropic", "horizontal_mixed", "structure_horizontal",
                   "structure_vertical", "vertical_flux_normal", "vertical_flux_mixed")
    for row in (0, 1, 3, 5, 6):
        target_rows, kernels = build_kernels(latitude, len(longitude), row, scale,
                                            filter_kind="increment" if relationship == "matched" else "les")
        fft = [evaluate_row(field, row, target_rows, kernels) for field in fields]
        for col in (0, 3, 7, 11):
            reference = group_increment_shell if relationship == "matched" else _group_increment_shell
            same_options = {}
            if relationship == "same":
                mu = np.clip(points.reshape(-1, 3) @ points[row, col], -1, 1)
                same_options = dict(heat_time=None, fiber_tolerance=1e-9,
                                    fiber_moments=mollifier_les_fiber_moments(mu, scale))
            references = [reference(
                points[row, col], velocities[i, row, col], points.reshape(-1, 3),
                velocities[i].reshape(-1, 3), gradients[i].reshape(-1, 3, 3),
                gradw[i].reshape(-1, 3), weights.ravel(), radius=radius,
                mollifier_scale=scale, atmosphere=atmosphere, decomposition=True, **same_options)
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
            actual = reconstruct_increment(points[row, col], origin_velocities, radii, radii, raw, split,
                                           atmosphere=atmosphere)
            expected = reconstruct_increment(points[row, col], origin_velocities, radii, radii,
                                             reference_raw, reference_split, atmosphere=atmosphere)
            np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-10)
            np.testing.assert_allclose(actual[0], actual[1:].sum(), rtol=2e-10, atol=2e-10)


@pytest.mark.parametrize("relationship", ["matched", "same"])
def test_spherical_fft_increment_manufactured_flow_converges(relationship):
    from lossett.calc.harmonic_increment_filter import calculate_increment as harmonic_increment

    errors = []
    for nlat in (17, 33):
        lat = np.linspace(-np.pi / 2, np.pi / 2, nlat)
        lon = np.arange(2 * nlat) * 2 * np.pi / (2 * nlat)
        shape = (3, nlat, len(lon))
        zeros = np.zeros(shape)
        v = np.broadcast_to(10 * np.cos(lat)[None, :, None], shape)
        args = (lat, lon, [99., 100., 101.], [-1., 0., 1.], None, 9.81, zeros, v, zeros, 0.35)
        options = dict(coordinate_type="height", fluid="boussinesq", atmosphere="shallow",
                       shallow_radius=100., kernel_relationship=relationship)
        actual, _ = calculate_increment(*args, quadrature_tolerance=0.02, **options)
        reference = harmonic_increment(*args, lmax=4, **options)
        selected = np.abs(lat) < np.deg2rad(75)
        errors.append(np.linalg.norm(actual[selected, :, 0] - reference[selected, :, 0])
                      / np.linalg.norm(reference[selected, :, 0]))
    assert errors[0] < 0.01
    assert errors[1] < errors[0] * 0.4


@pytest.mark.parametrize("kernel", ["gaussian", "heat"])
def test_spherical_fft_increment_truncated_matched_kernel_converges(kernel, monkeypatch):
    from lossett.calc.harmonic_increment_filter import calculate_increment as harmonic_increment

    if kernel == "heat":
        from functools import partial
        from lossett.filtering import group_kernels
        monkeypatch.setattr(group_kernels, "noncompact_matched_fiber_table",
                            partial(group_kernels.noncompact_matched_fiber_table, tolerance=1e-4))
    errors = []
    for nlat in (17, 33):
        lat = np.linspace(-np.pi / 2, np.pi / 2, nlat)
        lon = np.arange(2 * nlat) * 2 * np.pi / (2 * nlat)
        shape = (3, nlat, len(lon))
        zeros = np.zeros(shape)
        v = np.broadcast_to(10 * np.cos(lat)[None, :, None], shape)
        args = (lat, lon, [99., 100., 101.], [-1., 0., 1.], None, 9.81, zeros, v, zeros, 0.4)
        options = dict(coordinate_type="height", fluid="boussinesq", atmosphere="shallow",
                       shallow_radius=100., kernel=kernel, cutoff_multiplier=2.)
        actual, _ = calculate_increment(*args, quadrature_tolerance=0.02, **options)
        reference = harmonic_increment(*args, lmax=4, **options)
        selected = np.abs(lat) < np.deg2rad(75)
        errors.append(np.linalg.norm(actual[selected, :, 0] - reference[selected, :, 0])
                      / np.linalg.norm(reference[selected, :, 0]))
    assert errors[1] < errors[0]
    assert errors[1] < 0.025

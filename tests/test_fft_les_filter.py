import numpy as np
import pytest

from experiments.group_filter.disk_group_fft import build_kernels
from experiments.group_filter.benchmark_fft_map import calculate_map
from experiments.group_filter.fft_increment_split import reconstruct_increment
from experiments.group_filter.fft_les_filter import (
    evaluate_les_row, prepare_les_fields, reconstruct_les,
)
from lossett.calc.compute_group_increments import _solid_angles
from lossett.calc.group_filter import group_filter_shell
from lossett.calc.group_increments import group_increment_shell, latlon_shell_fields
from lossett.calc.spherical_fft_les_filter import calculate_les


def grid():
    latitude = np.linspace(-np.pi / 2, np.pi / 2, 7)
    longitude = 0.37 + np.arange(12) * 2 * np.pi / 12
    lat, lon = np.meshgrid(latitude, longitude, indexing="ij")
    points = np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)
    return latitude, longitude, points, _solid_angles(latitude, longitude)


def reference_filter(points, velocity, weights, origin, scale):
    vectors = velocity.reshape(-1, 3)
    tensors = np.einsum("ni,nj->nij", vectors, vectors)
    return group_filter_shell(origin, points.reshape(-1, 3), vectors, tensors, weights.ravel(),
                              mollifier_scale=scale, quadrature_tolerance=100., normalization="none")


@pytest.mark.parametrize("scale", [0.35, 0.55])
def test_fft_les_filter_matches_reference_at_poles_and_longitudes(scale):
    latitude, longitude, points, weights = grid()
    velocity = np.random.default_rng(42).normal(size=points.shape)
    fields = prepare_les_fields(latitude, longitude, velocity, weights)
    for row in (0, 1, 3, 5, 6):
        target_rows, kernels = build_kernels(latitude, len(longitude), row, scale, filter_kind="les")
        vector, tensor, mass = evaluate_les_row(fields, row, target_rows, kernels)
        for col in (0, 3, 7, 11):
            reference = reference_filter(points, velocity, weights, points[row, col], scale)
            np.testing.assert_allclose(vector[col], reference["vector"], rtol=2e-10, atol=2e-10)
            np.testing.assert_allclose(tensor[col], reference["tensor"], rtol=2e-10, atol=2e-10)
            np.testing.assert_allclose(mass[col], reference["kernel_mass"], rtol=0, atol=2e-10)


def test_fft_three_shell_les_transfer_matches_reference():
    latitude, longitude, points, weights = grid()
    radii = np.array([2.4, 2.2, 2.])
    pressure = np.array([150., 200., 250.])
    density = np.array([0.24, 0.32, 0.39])
    gravity = 1.1
    scale = 0.55
    velocities = np.stack([np.array([0.3, -0.5, 0.4]) * factor
                           + np.cross(np.array([0.1, 0.3, -0.2]), points)
                           for factor in (0.8, 1., 1.2)])
    fields = [prepare_les_fields(latitude, longitude, velocity, weights) for velocity in velocities]
    vectors = np.empty_like(velocities)
    tensors = np.empty(points.shape[:-1] + (3, 3))
    expected_vectors = np.empty_like(vectors)
    expected_tensors = np.empty_like(tensors)
    for row in range(len(latitude)):
        target_rows, kernels = build_kernels(latitude, len(longitude), row, scale, filter_kind="les")
        for level in range(3):
            vector, tensor, _ = evaluate_les_row(fields[level], row, target_rows, kernels)
            vectors[level, row] = vector
            if level == 1:
                tensors[row] = tensor
            for col in range(len(longitude)):
                ref = reference_filter(points, velocities[level], weights, points[row, col], scale)
                expected_vectors[level, row, col] = ref["vector"]
                if level == 1:
                    expected_tensors[row, col] = ref["tensor"]
    actual = reconstruct_les(latitude, longitude, radii, pressure, density, gravity, vectors, tensors)
    expected = reconstruct_les(latitude, longitude, radii, pressure, density, gravity,
                               expected_vectors, expected_tensors)
    np.testing.assert_allclose(actual, expected, rtol=2e-9, atol=2e-10)
    np.testing.assert_allclose(actual[..., 0], actual[..., 1:].sum(axis=-1), rtol=2e-9, atol=2e-10)


def test_kernel_family_rejects_unknown_value():
    latitude, longitude, _, _ = grid()
    with pytest.raises(ValueError, match="filter_kind"):
        build_kernels(latitude, len(longitude), 3, 0.55, filter_kind="unknown")


def test_full_fft_map_matches_independent_pairwise_moments():
    latitude, longitude, points, weights = grid()
    radii = np.array([2.4, 2.2, 2.])
    pressure = np.array([150., 200., 250.])
    density = np.array([0.24, 0.32, 0.39])
    gravity, scale = 1.1, 0.55
    lat, lon = np.meshgrid(latitude, longitude, indexing="ij")
    east = np.stack((-np.sin(lon), np.cos(lon), np.zeros_like(lon)), axis=-1)
    north = np.stack((-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)), axis=-1)
    shells = []
    for level, radius in enumerate(radii):
        vector = np.array([0.3, -0.5, 0.4]) * (0.8 + 0.2 * level)
        vector = vector + np.cross(np.array([0.1, 0.3, -0.2]), points)
        shells.append(latlon_shell_fields(
            latitude, longitude, np.sum(vector * east, axis=-1),
            np.sum(vector * north, axis=-1), np.sum(vector * points, axis=-1), radius=radius))
    actual, masses, _ = calculate_map(latitude, longitude, radii, pressure, density, gravity, shells, scale)
    vectors = np.empty((3, *points.shape))
    tensors = np.empty((*points.shape[:-1], 3, 3))
    expected_masses = np.empty_like(masses)
    options = dict(coordinate_type="pressure", fluid="anelastic", reference_density=density, gravity=gravity)
    for row in range(len(latitude)):
        for col in range(len(longitude)):
            increments = []
            for level, shell in enumerate(shells):
                ref = reference_filter(points, shell[1], weights, points[row, col], scale)
                vectors[level, row, col] = ref["vector"]
                if level == 1:
                    tensors[row, col] = ref["tensor"]
                    expected_masses[1, row, col] = ref["kernel_mass"]
                increments.append(group_increment_shell(
                    points[row, col], shell[1][row, col], points.reshape(-1, 3),
                    shell[1].reshape(-1, 3), shell[2].reshape(-1, 3, 3),
                    shell[3].reshape(-1, 3), weights.ravel(), radius=radii[level],
                    mollifier_scale=scale, decomposition=True))
            raw = np.array([[item["horizontal"], item["structure"], item["vertical_flux"],
                             *item["mixed_moment"], item["kernel_mass"]] for item in increments])
            split = np.array([[item[name] for name in (
                "horizontal_isotropic", "horizontal_mixed", "structure_horizontal",
                "structure_vertical", "vertical_flux_normal", "vertical_flux_mixed")]
                              for item in increments])
            expected = reconstruct_increment(points[row, col], np.stack([s[1][row, col] for s in shells]),
                                             pressure, radii, raw, split, **options)
            # The benchmark evaluates a single physical point at each pole.
            if row not in (0, len(latitude) - 1) or col == 0:
                np.testing.assert_allclose(actual[0, row, col], expected, rtol=2e-8, atol=1e-14)
                np.testing.assert_allclose(masses[0, row, col], raw[1, 6], rtol=0, atol=2e-10)
    expected_les = reconstruct_les(latitude, longitude, radii, pressure, density, gravity, vectors, tensors)
    for row in (0, len(latitude) - 1):
        expected_les[row, 1:] = expected_les[row, :1]
        expected_masses[1, row, 1:] = expected_masses[1, row, :1]
    np.testing.assert_allclose(actual[1], expected_les, rtol=2e-8, atol=1e-14)
    np.testing.assert_allclose(masses[1], expected_masses[1], rtol=0, atol=2e-10)


@pytest.mark.parametrize("atmosphere", ["shallow", "deep"])
def test_spherical_fft_les_workflow_matches_pairwise(atmosphere):
    latitude, longitude, points, weights = grid()
    radii, coordinate = np.array([99., 100., 101.]), np.array([-1., 0., 1.])
    lat, _ = np.meshgrid(latitude, longitude, indexing="ij")
    shapes = [(1 + level / 10) * field for level in range(3)
              for field in (np.cos(lat), np.sin(lat) * np.cos(lat), np.sin(lat))]
    u, v, w = (np.stack(shapes[i::3]) for i in range(3))
    options = dict(coordinate_type="height", fluid="anelastic", atmosphere=atmosphere,
                   shallow_radius=100. if atmosphere == "shallow" else None)
    rho = np.array([1.2, 1., 0.8])
    actual, masses = calculate_les(latitude, longitude, radii, coordinate, rho, 9.81, u, v, w, 0.55,
                                   quadrature_tolerance=100., **options)
    vectors = np.empty((3, *points.shape))
    tensors = np.empty(points.shape[:-1] + (3, 3))
    expected_mass = np.empty_like(masses)
    for level in range(3):
        radius = 100. if atmosphere == "shallow" else radii[level]
        velocity = latlon_shell_fields(latitude, longitude, u[level], v[level], w[level], radius=radius)[1]
        for row in range(len(latitude)):
            for col in range(len(longitude)):
                ref = reference_filter(points, velocity, weights, points[row, col], 0.55)
                vectors[level, row, col] = ref["vector"]
                if level == 1:
                    tensors[row, col] = ref["tensor"]
                    expected_mass[row, col] = ref["kernel_mass"]
    expected = reconstruct_les(latitude, longitude, radii, coordinate, rho, 9.81, vectors, tensors, **options)
    for row in (0, len(latitude) - 1):
        expected[row, 1:] = expected[row, :1]
        expected_mass[row, 1:] = expected_mass[row, :1]
    np.testing.assert_allclose(actual, expected, rtol=2e-8, atol=1e-12)
    np.testing.assert_allclose(masses, expected_mass, rtol=0, atol=2e-10)
    with pytest.raises(ArithmeticError, match="kernel mass"):
        calculate_les(latitude, longitude, radii, coordinate, rho, 9.81, u, v, w, 0.55,
                      quadrature_tolerance=1e-12, **options)


def test_spherical_fft_les_manufactured_flow_converges():
    from lossett.calc.harmonic_les_filter import calculate_les as harmonic_les

    errors = []
    for nlat in (17, 33):
        lat = np.linspace(-np.pi / 2, np.pi / 2, nlat)
        lon = np.arange(2 * nlat) * 2 * np.pi / (2 * nlat)
        shape = (3, nlat, len(lon))
        zeros = np.zeros(shape)
        v = np.broadcast_to(10 * np.cos(lat)[None, :, None], shape)
        args = (lat, lon, [99., 100., 101.], [-1., 0., 1.], None, 9.81, zeros, v, zeros, 0.55)
        options = dict(coordinate_type="height", fluid="boussinesq", atmosphere="shallow", shallow_radius=100.)
        actual, _ = calculate_les(*args, **options)
        reference = harmonic_les(*args, lmax=4, **options)[0]
        selected = np.abs(lat) < np.deg2rad(75)
        errors.append(np.linalg.norm(actual[selected, :, 0] - reference[selected, :, 0])
                      / np.linalg.norm(reference[selected, :, 0]))
    assert errors[0] < 0.01
    assert errors[1] < errors[0] * 0.3


@pytest.mark.parametrize("kernel", ["gaussian", "heat"])
def test_spherical_fft_les_truncated_kernel_converges_to_harmonic(kernel):
    from lossett.calc.harmonic_les_filter import calculate_les as harmonic_les

    errors = []
    for nlat in (17, 33):
        lat = np.linspace(-np.pi / 2, np.pi / 2, nlat)
        lon = np.arange(2 * nlat) * 2 * np.pi / (2 * nlat)
        shape = (3, nlat, len(lon))
        zeros = np.zeros(shape)
        v = np.broadcast_to(10 * np.cos(lat)[None, :, None], shape)
        args = (lat, lon, [99., 100., 101.], [-1., 0., 1.], None, 9.81, zeros, v, zeros, 0.55)
        options = dict(coordinate_type="height", fluid="boussinesq", atmosphere="shallow",
                       shallow_radius=100., kernel=kernel, cutoff_multiplier=2.)
        actual, _ = calculate_les(*args, **options)
        reference = harmonic_les(*args, lmax=4, **options)[0]
        selected = np.abs(lat) < np.deg2rad(75)
        errors.append(np.linalg.norm(actual[selected, :, 0] - reference[selected, :, 0])
                      / np.linalg.norm(reference[selected, :, 0]))
    assert errors[1] < errors[0]
    assert errors[1] < 0.025

import numpy as np
import pytest

from experiments.group_filter.benchmark_fft_map import calculate_map
from experiments.group_filter.fft_kernel_cache import KernelCache, finalize, initialize, row_path, write_block
from lossett.calc.group_increments import latlon_shell_fields


def build_cache(root, latitude, longitude, scale):
    initialize(root, latitude, len(longitude), scale)
    for block in range(8):
        write_block(root, latitude, len(longitude), scale, block)
    finalize(root, latitude, len(longitude), scale)
    return KernelCache(root, latitude, len(longitude), scale)


def test_cached_full_map_matches_fresh_kernels(tmp_path):
    latitude = np.linspace(-np.pi / 2, np.pi / 2, 9)
    longitude = 0.37 + np.arange(16) * 2 * np.pi / 16
    lat, lon = np.meshgrid(latitude, longitude, indexing="ij")
    normal = np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)
    east = np.stack((-np.sin(lon), np.cos(lon), np.zeros_like(lon)), axis=-1)
    north = np.stack((-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)), axis=-1)
    radii, pressure, density, gravity = np.array([2.4, 2.2, 2.]), np.array([150., 200., 250.]), \
        np.array([0.24, 0.32, 0.39]), 1.1
    shells = []
    for level, radius in enumerate(radii):
        velocity = np.array([0.3, -0.5, 0.4]) * (0.8 + 0.2 * level)
        velocity = velocity + np.cross(np.array([0.1, 0.3, -0.2]), normal)
        shells.append(latlon_shell_fields(latitude, longitude, np.sum(velocity * east, axis=-1),
                                         np.sum(velocity * north, axis=-1),
                                         np.sum(velocity * normal, axis=-1), radius=radius))
    cache = build_cache(tmp_path / "cache", latitude, longitude, 0.55)
    fresh = calculate_map(latitude, longitude, radii, pressure, density, gravity, shells, 0.55)
    cached = calculate_map(latitude, longitude, radii, pressure, density, gravity, shells, 0.55,
                           kernel_cache=cache)
    np.testing.assert_array_equal(cached[0], fresh[0])
    np.testing.assert_array_equal(cached[1], fresh[1])
    assert cached[2]["kernel_read_and_validate_wall_seconds"] > 0


def test_cache_rejects_mismatch_and_corruption(tmp_path):
    latitude = np.linspace(-np.pi / 2, np.pi / 2, 9)
    longitude = np.arange(16) * 2 * np.pi / 16
    root = tmp_path / "cache"
    initialize(root, latitude, len(longitude), 0.55)
    with pytest.raises(FileNotFoundError):
        KernelCache(root, latitude, len(longitude), 0.55)
    for block in range(8):
        write_block(root, latitude, len(longitude), 0.55, block)
    finalize(root, latitude, len(longitude), 0.55)
    with pytest.raises(ValueError, match="identity"):
        KernelCache(root, latitude, len(longitude), 0.5)
    cache = KernelCache(root, latitude, len(longitude), 0.55)
    path = row_path(root, "les", 0)
    with path.open("ab") as stream:
        stream.write(b"corruption")
    with pytest.raises(ValueError, match="checksum"):
        cache.load(0, "les")

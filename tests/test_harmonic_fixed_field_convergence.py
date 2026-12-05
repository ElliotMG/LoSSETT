import numpy as np
import pytest
import xarray as xr

from experiments.group_filter.harmonic_fixed_field_convergence import (
    difference_metrics, nearest_origins, project_field, synthesize_field,
)
from experiments.group_filter.harmonic_increment_filter import calculate_increment
from experiments.group_filter.harmonic_les_filter import calculate_les


def test_fixed_coefficients_give_same_transfers_on_nested_grids():
    lat = np.linspace(-np.pi / 2, np.pi / 2, 17)
    lon = 0.37 + np.arange(32) * 2 * np.pi / 32
    latitude, longitude = np.meshgrid(lat, lon, indexing="ij")
    normal = np.stack((np.cos(latitude) * np.cos(longitude), np.cos(latitude) * np.sin(longitude),
                       np.sin(latitude)), axis=-1)
    east = np.stack((-np.sin(longitude), np.cos(longitude), np.zeros_like(longitude)), axis=-1)
    north = np.stack((-np.sin(latitude) * np.cos(longitude), -np.sin(latitude) * np.sin(longitude),
                      np.cos(latitude)), axis=-1)
    cartesian = np.array([0.3, -0.5, 0.4]) + np.cross(np.array([0.2, 0.1, -0.3]), normal)
    u = np.sum(cartesian * east, axis=-1)
    v = np.sum(cartesian * north, axis=-1)
    w = 1.2 + np.sum(cartesian * normal, axis=-1)
    factors = np.array([0.8, 1., 1.2])[:, None, None]
    source = xr.Dataset(
        {name: (("pressure", "latitude", "longitude"), factors * values)
         for name, values in (("u", u), ("v", v), ("w", w))},
        coords={"pressure": [150., 200., 250.], "latitude": np.rad2deg(lat), "longitude": np.rad2deg(lon)},
    )
    degree = 8
    tangent, radial = project_field(source, degree, 1)
    pressure, radii, density, gravity = (np.array([150., 200., 250.]), np.array([2.4, 2.2, 2.]),
                                         np.array([0.24, 0.32, 0.39]), 1.1)
    transfers = []
    for factor in (1, 2):
        refined_lat = np.linspace(-np.pi / 2, np.pi / 2, factor * 16 + 1)
        refined_lon = lon[0] + np.arange(factor * 32) * 2 * np.pi / (factor * 32)
        fields = synthesize_field(tangent, radial, refined_lat, refined_lon, degree, 1)
        increment = calculate_increment(refined_lat, refined_lon, radii, pressure, density, gravity,
                                        *fields, 0.7, lmax=degree)
        les = calculate_les(refined_lat, refined_lon, radii, pressure, density, gravity,
                            *fields, 0.7, lmax=degree)[0]
        transfers.append(np.stack((increment, les)))
    assert np.max(np.abs(transfers[0])) > 1e-4
    np.testing.assert_allclose(transfers[0], transfers[1][:, ::2, ::2], rtol=0, atol=2e-12)
    metrics = difference_metrics(transfers[0], transfers[1][:, ::2, ::2], lat, lon)
    assert np.max(metrics["global"]["area_weighted_rms"]) < 2e-12
    assert np.max(metrics["poles_max_abs"]) < 2e-12


def test_difference_metrics_use_spherical_area_weights():
    lat = np.linspace(-np.pi / 2, np.pi / 2, 5)
    lon = np.arange(8) * 2 * np.pi / 8
    actual = np.zeros((2, len(lat), len(lon), 5))
    actual[:, 2, :, :] = 1
    metrics = difference_metrics(actual, np.zeros_like(actual), lat, lon)
    expected = np.sqrt(np.sin(np.pi / 8))
    np.testing.assert_allclose(metrics["global"]["area_weighted_rms"], expected)
    assert np.max(metrics["poles_max_abs"]) == 0


def test_requested_origins_use_nearest_base_grid_nodes_and_wrap_longitude():
    lat = np.deg2rad(np.arange(-90, 91, 30))
    lon = np.deg2rad(np.arange(0, 360, 45))
    np.testing.assert_allclose(nearest_origins(lat, lon, [(44, -44), (-62, 91)]),
                               [(30, 315), (-60, 90)], atol=1e-12)
    with pytest.raises(ValueError, match="sample origins"):
        nearest_origins(lat, lon, [(91, 0)])

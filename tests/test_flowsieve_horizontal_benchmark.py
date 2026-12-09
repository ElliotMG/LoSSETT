"""Regression checks for the horizontal FlowSieve comparison."""

import numpy as np
import pytest
import xarray as xr

from benchmarks.flowsieve_horizontal import compare, prepare


def test_flow_comparison_keeps_connection_diagnostic_separate():
    lat = np.array([-60., 0., 60.])
    lon = np.arange(4) * 90.
    shape = (1, 1, len(lat), len(lon))
    data = {"u_lon_tor": 0.5, "u_lon_pot": 1.5, "u_lat_tor": 1., "u_lat_pot": 2.,
            "coarse_uu": 5., "coarse_uv": 7., "coarse_vv": 11., "Pi_Helm": 102.5,
            "Pi_tot": 205.}
    flow = xr.Dataset(
        {name: (("time", "depth", "latitude", "longitude"), np.full(shape, value))
         for name, value in data.items()},
        coords={"time": [0.], "depth": [0.], "latitude": lat, "longitude": lon},
        attrs={"rho0": 1025., "R_earth": 6_371_000.},
    )
    correction = np.tan(np.deg2rad(lat))[:, None] / 6_371_000
    expected = {"east": np.full(shape[2:], 2.), "north": np.full(shape[2:], 3.),
                "uu": np.full(shape[2:], 5.), "uv": np.full(shape[2:], 7.),
                "vv": np.full(shape[2:], 11.),
                "horizontal_transfer": np.broadcast_to(0.1 + correction, shape[2:])}
    metrics = compare(flow, expected, 75.)
    assert metrics["horizontal_transfer"]["difference_rms"] > 0
    assert metrics["connection_adjusted_diagnostic"]["difference_rms"] == 0
    assert metrics["pi_tot"]["flowsieve_rms"] == pytest.approx(0.2)
    assert metrics["pi_tot"]["difference_rms"] > 0
    assert metrics["pi_tot_vs_pi_helm"]["difference_rms"] == pytest.approx(0.1)


def test_flow_preparation_preserves_projected_horizontal_field():
    lat = np.linspace(-np.pi / 2, np.pi / 2, 17)
    lon = np.arange(32) * 2 * np.pi / 32
    latitude, longitude = np.meshgrid(lat, lon, indexing="ij")
    u = -np.sin(longitude)
    v = -np.sin(latitude) * np.cos(longitude)
    field = xr.Dataset({"u": (("latitude", "longitude"), u), "v": (("latitude", "longitude"), v)},
                       coords={"latitude": np.rad2deg(lat), "longitude": np.rad2deg(lon)})
    _, _, projected_u, projected_v, potentials, _, _ = prepare(field, 8, 1)
    np.testing.assert_allclose(projected_u, u, rtol=0, atol=1e-13)
    np.testing.assert_allclose(projected_v, v, rtol=0, atol=1e-13)
    assert set(potentials) == {"Phi", "Psi", "uiuj_F_r", "uiuj_F_Phi", "uiuj_F_Psi", "u_lat"}
    invalid = field.copy(deep=True)
    invalid["u"].values[0, 0] += 1
    with pytest.raises(ValueError, match="polar velocity"):
        prepare(invalid, 8, 1)

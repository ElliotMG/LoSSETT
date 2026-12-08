import numpy as np
import pytest
import xarray as xr

from experiments.group_filter.benchmark_harmonic_transfer_budget import main as benchmark_budget
from experiments.group_filter.harmonic_transfer_budget import calculate_budget


def test_matched_budget_and_spectral_work_on_manufactured_shell():
    lat = np.linspace(-np.pi / 2, np.pi / 2, 33)
    lon = np.arange(64) * 2 * np.pi / 64
    latitude, longitude = np.meshgrid(lat, lon, indexing="ij")
    normal = np.stack((np.cos(latitude) * np.cos(longitude),
                       np.cos(latitude) * np.sin(longitude), np.sin(latitude)), axis=-1)
    east = np.stack((-np.sin(longitude), np.cos(longitude), np.zeros_like(longitude)), axis=-1)
    north = np.stack((-np.sin(latitude) * np.cos(longitude),
                      -np.sin(latitude) * np.sin(longitude), np.cos(latitude)), axis=-1)
    vector = (np.cross(np.array([0.3, 0.7, -0.2]), normal)
              + (normal[..., 0] * normal[..., 2])[..., None] * normal)
    velocity = [np.sum(vector * direction, axis=-1) for direction in (east, north, normal)]
    factors = np.array([1.001, 1., 0.999])[:, None, None]
    fields = [factors * value for value in velocity]
    budget = calculate_budget(lat, lon, [2.002, 2.001, 2.], [1., 1.001, 1.002],
                              [1., 1., 1.], 1., *fields, 0.7, lmax=4)
    assert np.max(np.abs(budget["continuity"])) > 1e-3
    assert np.max(np.abs(budget["residual"])) < 1e-6
    np.testing.assert_allclose(budget["weighted_spectral_work"],
                               budget["direct_filtered_nonlinear_work"], rtol=0, atol=1e-13)
    assert budget["sharp_lowpass_work"].shape == (5,)


def test_budget_rejects_insufficient_cubic_resolution():
    lat = np.linspace(-np.pi / 2, np.pi / 2, 17)
    lon = np.arange(32) * 2 * np.pi / 32
    values = np.zeros((3, len(lat), len(lon)))
    with pytest.raises(ValueError, match="cubic"):
        calculate_budget(lat, lon, [3, 2, 1], [1, 2, 3], [1, 1, 1], 1,
                         values, values, values, 0.7, lmax=6)


def test_vertical_product_rule_residual_decreases_with_stencil_spacing():
    lat = np.linspace(-np.pi / 2, np.pi / 2, 25)
    lon = np.arange(48) * 2 * np.pi / 48
    latitude, longitude = np.meshgrid(lat, lon, indexing="ij")
    base = (np.cos(latitude), np.cos(latitude) * np.cos(longitude),
            np.sin(latitude) + 0.2 * np.cos(latitude) * np.cos(longitude))
    residuals = []
    for step in (0.08, 0.04, 0.02):
        z = np.array([-step, 0., step])
        amplitudes = (1 + 0.5 * z)[:, None, None]
        fields = [amplitudes * component for component in base]
        result = calculate_budget(lat, lon, 2 + z, 1 - z, [1., 1., 1.], 1.,
                                  *fields, 0.7, lmax=5)
        residuals.append(np.max(np.abs(result["residual"])))
    assert residuals[0] > 1e-7
    assert residuals[1] < 0.3 * residuals[0]
    assert residuals[2] < 0.3 * residuals[1]


def test_real_budget_driver_saves_fields_and_spectrum(tmp_path, monkeypatch):
    latitude = np.linspace(-90, 90, 33)
    longitude = np.arange(64) * 360 / 64 - 180
    lat, lon = np.deg2rad(np.meshgrid(latitude, longitude, indexing="ij"))
    shape = (1, 3, 33, 64)
    coordinates = {"time": [np.datetime64("2020-09-01")], "pressure": [150., 200., 250.],
                   "latitude": latitude, "longitude": longitude}
    dims = ("time", "pressure", "latitude", "longitude")
    source, reference, output = (tmp_path / name for name in ("input.nc", "reference.nc", "budget.nc"))
    u = np.broadcast_to(-np.sin(lon), shape)
    v = np.broadcast_to(-np.sin(lat) * np.cos(lon), shape)
    w = np.broadcast_to(np.cos(lat) * np.cos(lon), shape)
    xr.Dataset({"u": (dims, u), "v": (dims, v), "w": (dims, w)}, coords=coordinates).to_netcdf(source)
    xr.Dataset({"transfer": (("formulation", "component", "latitude", "longitude"),
                             np.zeros((2, 1, 33, 64)))},
               coords={"formulation": ["increment", "les"], "component": ["total"],
                       "latitude": latitude, "longitude": longitude},
               attrs={"source": str(source), "time_utc": "2020-09-01", "pressure_pa": 20000.,
                      "g_support_radius_m": 16000000., "input_projection_lmax": 8}).to_netcdf(reference)
    monkeypatch.setattr("sys.argv", ["budget", "--input", str(source), "--reference", str(reference),
                                    "--output", str(output), "--lmax", "4", "--support-km", "16000"])
    benchmark_budget()
    with xr.open_dataset(output) as result:
        assert result.increment.shape == (33, 64)
        assert result.degree_work.shape == (5,)
        assert np.isfinite(result.residual.values).all()
    assert output.with_suffix(".json").exists()
    refined = tmp_path / "refined.nc"
    monkeypatch.setattr("sys.argv", ["budget", "--input", str(source), "--reference", str(reference),
                                    "--output", str(refined), "--lmax", "4", "--support-km", "16000",
                                    "--vertical-step-fraction", "0.1"])
    benchmark_budget()
    with xr.open_dataset(refined) as result:
        np.testing.assert_allclose(result.attrs["stencil_pressure_pa"], [19500., 20000., 20500.])
        assert result.attrs["vertical_interpolation"].startswith("quadratic")

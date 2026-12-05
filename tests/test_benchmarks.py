import json

import numpy as np
import pytest
import xarray as xr

from benchmarks.flowsieve_horizontal import compare, prepare
from benchmarks.fft_scaling import main as fft_scaling
from benchmarks.harmonic_bandwidth import main as bandwidth_sweep
from benchmarks.harmonic_scaling import main as harmonic_scaling
from benchmarks.harmonic_vertical import main as vertical_sweep
from benchmarks.pairwise_scaling import main as pairwise_scaling
from experiments.group_filter.pairwise_pilot.dyamond_fast_maps import MapCalculator
from tests.test_harmonic_manufactured_transfer import radial_flow_reference


def test_flow_comparison_keeps_connection_diagnostic_separate():
    lat = np.array([-60., 0., 60.])
    lon = np.arange(4) * 90.
    shape = (1, 1, len(lat), len(lon))
    data = {"u_lon_tor": 0.5, "u_lon_pot": 1.5, "u_lat_tor": 1., "u_lat_pot": 2.,
            "coarse_uu": 5., "coarse_uv": 7., "coarse_vv": 11., "Pi_Helm": 102.5}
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


def test_bandwidth_sweep_keeps_input_fixed_and_reports_components(tmp_path, monkeypatch):
    lat = np.linspace(-np.pi / 2, np.pi / 2, 17)
    lon = 0.37 + np.arange(32) * 2 * np.pi / 32
    latitude, longitude = np.meshgrid(lat, lon, indexing="ij")
    mu = np.sin(latitude)
    factors = np.array([0.8, 1., 1.2])[:, None, None]
    fields = {
        "u": factors * np.cos(latitude),
        "v": factors * mu * np.cos(latitude),
        "w": factors * (1. + mu + 0.2 * np.cos(latitude) * np.cos(longitude)),
    }
    source, output = tmp_path / "input.nc", tmp_path / "sweep"
    xr.Dataset(
        {name: (("time", "pressure", "latitude", "longitude"), values[None])
         for name, values in fields.items()},
        coords={"time": [np.datetime64("2020-09-01")], "pressure": [150., 200., 250.],
                "latitude": np.rad2deg(lat), "longitude": np.rad2deg(lon)},
    ).to_netcdf(source)
    arguments = ["benchmark", "--input", str(source), "--output-dir", str(output),
                 "--input-lmax", "2", "--lmax", "3", "6", "--base-nlat", "17", "--base-nlon", "32",
                 "--factors", "1", "2", "--support-km", "16000"]
    monkeypatch.setattr("sys.argv", arguments)
    bandwidth_sweep()
    report = json.loads((output / "summary.json").read_text())
    assert report["input_lmax"] == 2
    assert report["calculation_lmax"] == [3, 6]
    assert report["input_sha256"]
    for record in report["runs"]:
        assert [grid["factor"] for grid in record["grids"]] == [1, 2]
        for grid in record["grids"]:
            differences = grid["difference_from_highest_bandwidth"]["global"]["max_abs"]
            assert np.asarray(differences).shape == (2, 5)
    assert np.max(report["runs"][0]["grids"][0]["difference_from_highest_bandwidth"]["global"]["max_abs"]) > 1e-10
    assert np.max(report["runs"][1]["grids"][0]["difference_from_highest_bandwidth"]["global"]["max_abs"]) == 0
    with pytest.raises(FileExistsError):
        bandwidth_sweep()


def test_bandwidth_sweep_rejects_nonincreasing_degrees(tmp_path, monkeypatch):
    output = tmp_path / "sweep"
    monkeypatch.setattr("sys.argv", ["benchmark", "--input", "unused.nc", "--output-dir", str(output),
                                    "--input-lmax", "2", "--lmax", "6", "3",
                                    "--base-nlat", "17", "--base-nlon", "32"])
    with pytest.raises(SystemExit):
        bandwidth_sweep()
    assert not output.exists()


def test_vertical_sweep_uses_continuous_reference_and_refines(tmp_path, monkeypatch):
    output = tmp_path / "vertical"
    monkeypatch.setattr("sys.argv", ["benchmark", "--output-dir", str(output),
                                    "--steps", "0.4", "0.2", "0.1"])
    vertical_sweep()
    report = json.loads((output / "summary.json").read_text())
    assert [row["step"] for row in report["steps"]] == [0.4, 0.2, 0.1]
    for row in report["steps"][1:]:
        np.testing.assert_allclose(row["total_max_error_order"], [2., 2.], rtol=0, atol=0.1)
    with xr.open_dataset(output / "transfers.nc") as saved:
        assert saved.transfer.shape == (3, 2, 17, 32, 5)
        lat, lon = np.deg2rad(saved.latitude.values), np.deg2rad(saved.longitude.values)
        for i, step in enumerate([0.4, 0.2, 0.1]):
            offset = np.array([-step, 0., step])
            amplitudes = 1 + 0.2 * offset + 0.3 * offset**2 + 0.1 * offset**3
            expected_les, expected_increment = radial_flow_reference(
                lat, lon, saved.pressure.values[i], saved.density.values[i], 0.8,
                amplitudes, saved.radius.values[i, 1], 0.7,
            )
            np.testing.assert_allclose(saved.transfer.values[i], [expected_increment, expected_les],
                                       rtol=0, atol=1e-10)
        small_step = 1e-4
        offset = np.array([-small_step, 0., small_step])
        amplitudes = 1 + 0.2 * offset + 0.3 * offset**2 + 0.1 * offset**3
        les, increment = radial_flow_reference(
            lat, lon, 2 + offset, 1.3 * np.exp(0.1 * offset), 0.8, amplitudes, 4.2, 0.7,
        )
        np.testing.assert_allclose(saved.analytic_transfer.values, [increment, les], rtol=0, atol=1e-9)
    with pytest.raises(FileExistsError):
        vertical_sweep()


def test_vertical_sweep_rejects_invalid_steps(tmp_path, monkeypatch):
    output = tmp_path / "vertical"
    monkeypatch.setattr("sys.argv", ["benchmark", "--output-dir", str(output), "--steps", "0.1", "0.2"])
    with pytest.raises(SystemExit):
        vertical_sweep()
    assert not output.exists()


def test_full_backend_benchmarks_match_pairwise_reference(tmp_path, monkeypatch):
    lat = np.linspace(-np.pi / 2, np.pi / 2, 17)
    lon = np.arange(32) * 2 * np.pi / 32
    latitude, longitude = np.meshgrid(lat, lon, indexing="ij")
    factors = np.array([0.8, 1., 1.2])[:, None, None]
    fields = {
        "u": factors * np.cos(latitude),
        "v": factors * np.sin(latitude) * np.cos(latitude),
        "w": factors * (1. + np.sin(latitude) + 0.2 * np.cos(latitude) * np.cos(longitude)),
    }
    source = tmp_path / "input.nc"
    xr.Dataset(
        {name: (("time", "pressure", "latitude", "longitude"), values[None])
         for name, values in fields.items()},
        coords={"time": [np.datetime64("2020-09-01")], "pressure": [150., 200., 250.],
                "latitude": np.rad2deg(lat), "longitude": np.rad2deg(lon)},
    ).to_netcdf(source)
    pairwise_dir = tmp_path / "pairwise"
    monkeypatch.setattr("sys.argv", ["benchmark", "--input", str(source), "--output-dir", str(pairwise_dir),
                                    "--support-km", "16000", "--repetitions", "2"])
    pairwise_scaling()
    report = json.loads((pairwise_dir / "summary.json").read_text())
    assert len(report["records"]) == 2
    assert all(row["peak_rss_kib"] > 0 and row["compute"]["wall_seconds"] > 0 for row in report["records"])
    reference = pairwise_dir / "rep_1.nc"
    baseline = MapCalculator(source, 16000.)
    with xr.open_dataset(reference) as saved:
        for row, col in ((0, 0), (8, 7), (16, 0)):
            for method_index, method in enumerate((baseline.increment_at, baseline.les_at)):
                expected, mass = method(row, col, decomposition=True)
                np.testing.assert_allclose(saved.transfer.values[method_index, row, col], expected,
                                           rtol=2e-8, atol=1e-14)
                np.testing.assert_allclose(saved.kernel_mass.values[method_index, row, col], mass,
                                           rtol=0, atol=1e-12)
    fft_dir = tmp_path / "fft"
    monkeypatch.setattr("sys.argv", ["benchmark", "--input", str(source), "--reference", str(reference),
                                    "--output-dir", str(fft_dir), "--support-km", "16000",
                                    "--threads", "1", "--repetitions", "1"])
    fft_scaling()
    fft_report = json.loads((fft_dir / "summary.json").read_text())
    assert np.asarray(fft_report["records"][0]["max_transfer_difference_by_formulation_component"]).shape == (2, 5)
    harmonic_dir = tmp_path / "harmonic"
    monkeypatch.setattr("sys.argv", ["benchmark", "--input", str(source), "--reference", str(reference),
                                    "--output-dir", str(harmonic_dir), "--support-km", "16000",
                                    "--lmax", "3", "--threads", "1", "--repetitions", "1"])
    harmonic_scaling()
    harmonic_report = json.loads((harmonic_dir / "summary.json").read_text())
    assert np.asarray(harmonic_report["records"][0]["reference_comparison"]["rms_difference"]).shape == (2, 5)

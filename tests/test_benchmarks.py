import json

import numpy as np
import pytest
import xarray as xr

from benchmarks.flowsieve_horizontal import compare, prepare
from benchmarks.cartesian_manufactured import main as cartesian_manufactured
from benchmarks.cartesian_monc import main as cartesian_monc
from benchmarks.cartesian_performance import main as cartesian_performance
from benchmarks.fft_scaling import main as fft_scaling
from benchmarks.harmonic_bandwidth import main as bandwidth_sweep
from benchmarks.harmonic_input_bandwidth import main as input_bandwidth_sweep
from benchmarks.summarize_bandwidth_components import (
    main as summarize_bandwidth_components, single_shell, summarize_components,
)
from benchmarks.harmonic_scaling import main as harmonic_scaling
from benchmarks.harmonic_vertical import main as vertical_sweep
from benchmarks.pairwise_scaling import main as pairwise_scaling
from experiments.group_filter.pairwise_pilot.dyamond_fast_maps import MapCalculator
from experiments.group_filter.harmonic_fixed_field_convergence import project_field
from experiments.group_filter.harmonic_les_orientation import main as harmonic_les_orientation
from tests.test_harmonic_manufactured_transfer import radial_flow_reference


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


def test_input_bandwidth_sweep_uses_one_source_and_fixed_cli_grid(tmp_path, monkeypatch):
    lat = np.linspace(-np.pi / 2, np.pi / 2, 17)
    lon = np.arange(32) * 2 * np.pi / 32
    latitude, longitude = np.meshgrid(lat, lon, indexing="ij")
    factors = np.array([0.8, 1., 1.2])[:, None, None]
    fields = {
        "u": factors * np.cos(latitude),
        "v": factors * np.sin(latitude) * np.cos(latitude),
        "w": factors * (1. + np.sin(latitude) + 0.2 * np.cos(latitude)**4 * np.cos(4 * longitude)),
    }
    source, output = tmp_path / "input.nc", tmp_path / "sweep"
    dataset = xr.Dataset(
        {**{name: (("time", "pressure", "latitude", "longitude"), values[None],
                   {"units": "m s-1"}) for name, values in fields.items()},
         "reference_density": (("pressure",), [0.2, 0.3, 0.4], {"units": "kg m-3"})},
        coords={"time": [np.datetime64("2020-09-01")],
                "pressure": ("pressure", [150., 200., 250.], {"units": "hPa"}),
                "latitude": ("latitude", np.rad2deg(lat), {"units": "degrees_north"}),
                "longitude": ("longitude", np.rad2deg(lon), {"units": "degrees_east"})},
        attrs={"reference_radius_m": 6384608.410513142, "reference_pressure_hpa": 150.},
    )
    dataset.to_netcdf(source)
    monkeypatch.setattr("sys.argv", [
        "benchmark", "--input", str(source), "--output-dir", str(output),
        "--input-lmax", "2", "6", "--lmax", "6", "--nlat", "17", "--nlon", "32",
        "--support-km", "2000",
    ])
    input_bandwidth_sweep()
    report = json.loads((output / "summary.json").read_text())
    assert report["input_lmax"] == [2, 6]
    assert report["calculation_lmax"] == 6
    assert report["input_sha256"]
    with xr.open_dataset(output / "input_2.nc") as low, xr.open_dataset(output / "input_6.nc") as high:
        xr.testing.assert_equal(low.latitude, high.latitude)
        xr.testing.assert_equal(low.longitude, high.longitude)
        xr.testing.assert_equal(low.reference_density, high.reference_density)
        assert float(abs(low.w - high.w).max()) > 0.1
        expected = project_field(dataset.isel(time=0), 2, 1)
        actual = project_field(low.isel(time=0), 2, 1)
        for expected_coefficients, actual_coefficients in zip(expected, actual):
            np.testing.assert_allclose(actual_coefficients, expected_coefficients, rtol=0, atol=1e-12)
    low, high = report["runs"]
    assert np.asarray(low["difference_from_highest"]["2000"]["global"]["area_weighted_rms"]).shape == (2, 5)
    assert np.max(low["difference_from_highest"]["2000"]["global"]["max_abs"]) > 0
    assert np.max(high["difference_from_highest"]["2000"]["global"]["max_abs"]) == 0
    with pytest.raises(FileExistsError):
        input_bandwidth_sweep()
    component_report = tmp_path / "components.json"
    monkeypatch.setattr("sys.argv", [
        "benchmark", "--input-dir", str(output), "--output", str(component_report),
    ])
    summarize_bandwidth_components()
    component_summary = json.loads(component_report.read_text())
    assert component_summary["reference_lmax"] == 6
    assert component_summary["components"] == ["total", "mixed", "non_mixed"]
    record = component_summary["records"][0]
    np.testing.assert_allclose(
        np.asarray(record["difference"]["global"]["area_weighted_rms"])[:, 0],
        np.asarray(low["difference_from_highest"]["2000"]["global"]["area_weighted_rms"])[:, 0],
        rtol=1e-12, atol=1e-15,
    )
    with pytest.raises(FileExistsError):
        summarize_bandwidth_components()


def test_input_bandwidth_sweep_rejects_invalid_degrees(tmp_path, monkeypatch):
    output = tmp_path / "sweep"
    monkeypatch.setattr("sys.argv", [
        "benchmark", "--input", "unused.nc", "--output-dir", str(output),
        "--input-lmax", "6", "2", "--lmax", "6", "--nlat", "17", "--nlon", "32",
    ])
    with pytest.raises(SystemExit):
        input_bandwidth_sweep()
    assert not output.exists()


def test_bandwidth_component_summary_preserves_cancellation():
    coordinates = {
        "formulation": ["increment", "les"],
        "latitude": [-90., -60., -30., 0., 30., 60., 90.],
        "longitude": [0., 90., 180., 270.],
        "component": ["total", "horizontal_isotropic", "horizontal_deviatoric", "vertical_normal", "mixed"],
    }
    shape = (2, 7, 4, 5)
    dims = ("formulation", "latitude", "longitude", "component")
    reference = xr.DataArray(np.broadcast_to([7., 2., 1., 0., 4.], shape), dims=dims, coords=coordinates)
    actual = xr.DataArray(np.broadcast_to([7., 1., 1., 0., 5.], shape), dims=dims, coords=coordinates)
    result = summarize_components(actual, reference)
    np.testing.assert_allclose(result["difference"]["global"]["area_weighted_rms"], [[0., 1., 1.]] * 2)
    np.testing.assert_allclose(result["reference_signal"]["global"]["area_weighted_rms"], [[7., 4., 3.]] * 2)


def test_bandwidth_component_summary_rejects_invalid_closure():
    coordinates = {
        "formulation": ["increment"],
        "latitude": [-90., -60., -30., 0., 30., 60., 90.],
        "longitude": [0., 90., 180., 270.],
        "component": ["total", "horizontal_isotropic", "horizontal_deviatoric", "vertical_normal", "mixed"],
    }
    shape = (1, 7, 4, 5)
    dims = ("formulation", "latitude", "longitude", "component")
    reference = xr.DataArray(np.broadcast_to([7., 2., 1., 0., 4.], shape), dims=dims, coords=coordinates)
    invalid = xr.DataArray(np.broadcast_to([8., 2., 1., 0., 4.], shape), dims=dims, coords=coordinates)
    with pytest.raises(ValueError, match="component closure"):
        summarize_components(invalid, reference)
    with pytest.raises(ValueError, match="different time"):
        summarize_components(reference.assign_coords(time=1), reference.assign_coords(time=0))
    with pytest.raises(ValueError, match="align"):
        summarize_components(reference.assign_coords(longitude=[1., 91., 181., 271.]), reference)
    with pytest.raises(ArithmeticError, match="nonfinite"):
        summarize_components(reference * np.nan, reference)


def test_bandwidth_component_summary_requires_one_shell():
    dataset = xr.Dataset({"transfer": (("time", "level"), [[1.], [2.]])},
                         coords={"time": [0, 1], "level": [200.]})
    with pytest.raises(ValueError, match="exactly one time and level"):
        single_shell(dataset)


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
        from lossett.calc.spherical_pairwise_filter import PairwiseMap
        arrays = [baseline.field[name].transpose("pressure", "latitude", "longitude").values
                  for name in ("u", "v", "w")]
        promoted = PairwiseMap(
            baseline.latitude, baseline.longitude, baseline.radii, baseline.pressure, baseline.density,
            baseline.gravity, *arrays, baseline.scale, coordinate_type="pressure", fluid="anelastic",
            atmosphere="deep",
        )
        values, masses = promoted.calculate(("increment", "les"), decomposition=True)
        np.testing.assert_allclose(values, saved.transfer.values, rtol=2e-8, atol=1e-14)
        np.testing.assert_allclose(masses, saved.kernel_mass.values, rtol=0, atol=1e-12)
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


def test_cartesian_manufactured_grid_and_vertical_refinement(tmp_path, monkeypatch):
    output = tmp_path / "manufactured"
    monkeypatch.setattr("sys.argv", ["benchmark", "--output-dir", str(output), "--grids", "16", "32", "64",
                                    "--vertical-steps", "0.4", "0.2", "0.1"])
    cartesian_manufactured()
    report = json.loads((output / "summary.json").read_text())
    assert [row["n"] for row in report["horizontal"]] == [16, 32, 64]
    assert max(np.max(row["sampled_direct_max_abs_difference"]) for row in report["horizontal"]) < 1e-12
    coarse, middle, finest = (
        np.asarray(row["max_abs_difference_from_finest_grid"]) for row in report["horizontal"]
    )
    assert np.all(coarse > middle)
    assert np.all(middle > finest)
    for row in report["vertical"][1:]:
        np.testing.assert_allclose(row["total_error_order"], [2., 2.], atol=1e-9)
    with np.load(output / "fields.npz") as saved:
        assert saved["vertical"].shape == (3, 2, 64, 64, 5)
        assert np.any(saved["exact_vertical"] != 0)
    with pytest.raises(FileExistsError):
        cartesian_manufactured()


def test_cartesian_performance_repeats_complete_workload(tmp_path, monkeypatch):
    output = tmp_path / "performance"
    monkeypatch.setattr("sys.argv", ["benchmark", "--output-dir", str(output), "--grids", "16",
                                    "--repetitions", "2"])
    cartesian_performance()
    report = json.loads((output / "summary.json").read_text())
    assert len(report["records"]) == 2
    for row in report["records"]:
        assert row["peak_rss_kib"] > 0
        assert all(row["stages"][key] > 0 for key in
                   ("matched_kernel_seconds", "increment_seconds", "les_seconds", "orientation_seconds"))
        with np.load(row["output"]) as saved:
            assert saved["transfer"].shape == (2, 16, 16, 5)
            assert "cos_twice_principal_angle" in saved


def test_cartesian_monc_benchmark_compares_stencils(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    z = np.arange(9, dtype=float)
    zn = z - 0.5
    data = xr.Dataset(
        {name: (("time", "x", "y", "zn" if name != "w" else "z"),
                rng.normal(size=(1, 8, 8, 9))) for name in ("u", "v", "w")},
        coords={"time": [0.], "z": z, "zn": zn},
    )
    data["options_database"] = (("option", "kvp"), np.array(
        [[b"dxx", b"1"], [b"dyy", b"1"]], dtype="S3"))
    reference = xr.Dataset(
        {"rho": (("time", "z"), np.exp(-0.02 * z)[None, :]),
         "rhon": (("time", "zn"), np.exp(-0.02 * zn)[None, :])},
        coords={"time": [0.], "z": z, "zn": zn},
    )
    source, ref_path, output = tmp_path / "velocity.nc", tmp_path / "ref.nc", tmp_path / "monc"
    data.to_netcdf(source)
    reference.to_netcdf(ref_path)
    monkeypatch.setattr("sys.argv", ["benchmark", "--velocity-file", str(source), "--reference-file", str(ref_path),
                                    "--output-dir", str(output), "--time", "0", "--height", "3.5",
                                    "--support-radius", "1.5", "--horizontal-size", "4", "--widths", "3", "5"])
    cartesian_monc()
    report = json.loads((output / "summary.json").read_text())
    assert report["reference_width"] == 5
    assert len(report["records"]) == 2
    assert np.max(report["records"][0]["max_abs_difference_from_last_width"]) > 0
    assert np.max(report["records"][1]["max_abs_difference_from_last_width"]) == 0
    for row in report["records"]:
        assert row["metrics"]["peak_rss_kib"] > 0
        assert row["metrics"]["four_part"]["les_sum_error_rms"] < 1e-10
        with np.load(row["output"]) as saved:
            assert "orientation_cos_twice_principal_angle" in saved


def test_spherical_orientation_cli_saves_reconstructible_factors(tmp_path, monkeypatch):
    lat = np.linspace(-np.pi / 2, np.pi / 2, 17)
    lon = np.arange(32) * 2 * np.pi / 32
    latitude, longitude = np.meshgrid(lat, lon, indexing="ij")
    factors = np.array([0.8, 1., 1.2])[:, None, None]
    fields = {
        "u": factors * (np.cos(latitude) - 0.3 * np.sin(longitude)),
        "v": factors * (np.sin(latitude) * np.cos(latitude) - 0.3 * np.sin(latitude) * np.cos(longitude)),
        "w": factors * (np.sin(latitude) + 0.2 * np.cos(latitude) * np.cos(longitude)),
    }
    source, output = tmp_path / "input.nc", tmp_path / "orientation.nc"
    xr.Dataset(
        {name: (("time", "pressure", "latitude", "longitude"), values[None])
         for name, values in fields.items()},
        coords={"time": [np.datetime64("2020-09-01")], "pressure": [150., 200., 250.],
                "latitude": np.rad2deg(lat), "longitude": np.rad2deg(lon)},
    ).to_netcdf(source)
    monkeypatch.setattr("sys.argv", ["orientation", "--input", str(source), "--output", str(output),
                                    "--lmax", "8", "--support-km", "16000"])
    harmonic_les_orientation()
    with xr.open_dataset(output) as saved:
        np.testing.assert_allclose(saved.transfer, saved.factorized_transfer, rtol=2e-8, atol=1e-14)
        assert saved.transfer.shape == (17, 32, 5)
        assert "cos_twice_principal_angle" in saved
        assert "cos_mixed_angle" in saved
        assert "cos_principal_angle" not in saved
        dev_magnitude = saved.deviatoric_stress_magnitude.values * saved.deviatoric_strain_magnitude.values
        mixed_magnitude = saved.mixed_stress_magnitude.values * saved.mixed_strain_magnitude.values
        parts = np.stack((
            -saved.horizontal_energy.values * saved.horizontal_divergence.values,
            np.where(dev_magnitude == 0, 0, -2 * dev_magnitude * saved.cos_twice_principal_angle.values),
            -saved.vertical_stress.values * saved.vertical_strain.values,
            np.where(mixed_magnitude == 0, 0, -2 * mixed_magnitude * saved.cos_mixed_angle.values),
        ), axis=-1)
        np.testing.assert_allclose(parts, saved.transfer.values[..., 1:], rtol=2e-8, atol=1e-14)
    with pytest.raises(FileExistsError):
        harmonic_les_orientation()

import numpy as np
import pytest
import xarray as xr

from tools import prepare_era5_tutorial
from tools.prepare_era5_tutorial import GRAVITY, RD, VARIABLES, coarsen_for_tutorial, prepare


@pytest.fixture
def snapshot():
    lat = np.linspace(-90, 90, 721)
    lon = np.arange(1440) * 0.25
    shape = (3, lat.size, lon.size)
    zero = np.broadcast_to(0., shape)
    humidity = np.zeros(shape)
    humidity[1, 360, 720] = -1e-6
    pressure = np.array([150., 200., 250.])[:, None, None] * 100
    omega = np.broadcast_to(-pressure * GRAVITY / (RD * 250.), shape)
    values = (zero, zero, omega, np.broadcast_to(250., shape), humidity)
    return xr.Dataset(
        {name: (("level", "latitude", "longitude"), value, {"units": units})
         for (name, units), value in zip(VARIABLES.items(), values)},
        coords={"level": [150, 200, 250], "latitude": lat, "longitude": lon,
                "time": np.datetime64("2020-09-01")},
    )


def test_prepare_era5_converts_velocity_and_records_approximations(snapshot):
    output = prepare(snapshot)
    np.testing.assert_allclose(output.w.values, 1., rtol=0, atol=1e-14)
    assert output.w.dims == ("time", "pressure", "latitude", "longitude")
    assert output.attrs["negative_humidity_count"] == 1
    assert output.attrs["minimum_raw_humidity_kg_kg-1"] == -1e-6
    assert output.attrs["reference_pressure_hpa"] == 150
    assert output.reference_density.attrs["units"] == "kg m-3"
    assert np.all(output.reference_density.values > 0)


def test_prepare_era5_rejects_bad_humidity_and_units(snapshot):
    snapshot.specific_humidity.values[0, 0, 0] = -1e-3
    with pytest.raises(ValueError, match="specific humidity below"):
        prepare(snapshot)
    snapshot.specific_humidity.values[0, 0, 0] = 0
    snapshot.vertical_velocity.attrs["units"] = "m s-1"
    with pytest.raises(ValueError, match="vertical_velocity must have units"):
        prepare(snapshot)


def test_prepare_era5_computes_float32_inputs_in_float64(snapshot):
    snapshot["temperature"] = snapshot.temperature.astype(np.float32)
    snapshot["vertical_velocity"] = snapshot.vertical_velocity.astype(np.float32)
    snapshot["specific_humidity"] = snapshot.specific_humidity.astype(np.float32)
    snapshot.specific_humidity.values[0, 100, 100] = 0.012345
    omega = float(snapshot.vertical_velocity.values[0, 100, 100])
    temperature = float(snapshot.temperature.values[0, 100, 100])
    humidity = float(snapshot.specific_humidity.values[0, 100, 100])
    expected = -omega * RD * temperature * (1 + (1 / 0.62198 - 1) * humidity) / (15000 * GRAVITY)
    output = prepare(snapshot)
    np.testing.assert_allclose(output.w.values[0, 0, 100, 100], expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize("spacing,nlat,nlon", [(0.5, 361, 720), (1.0, 181, 360), (2.0, 91, 180)])
def test_tutorial_coarsening_low_passes_before_sampling(snapshot, spacing, nlat, nlon):
    prepared = prepare(snapshot)
    lat = np.deg2rad(prepared.latitude.values)
    lon = np.deg2rad(prepared.longitude.values)
    prepared.w.values[:] += np.cos(lat[:, None])**400 * np.cos(400 * lon[None, :])
    coarse = coarsen_for_tutorial(prepared, spacing)
    assert coarse.sizes["latitude"] == nlat and coarse.sizes["longitude"] == nlon
    np.testing.assert_allclose(coarse.w, 1, atol=1e-12)
    np.testing.assert_allclose(coarse.u, 0, atol=1e-12)
    np.testing.assert_array_equal(coarse.reference_density, prepared.reference_density)
    assert coarse.attrs["filter_stop_degree"] < 400
    assert coarse.attrs["horizontal_grid_spacing_degrees"] == spacing


def test_tutorial_native_grid_is_not_filtered(snapshot):
    prepared = prepare(snapshot)
    result = coarsen_for_tutorial(prepared, 0.25)
    np.testing.assert_array_equal(result.w, prepared.w)
    assert result.sizes["latitude"] == 721 and result.sizes["longitude"] == 1440
    assert result.attrs["horizontal_grid_spacing_degrees"] == 0.25
    assert "filter_stop_degree" not in result.attrs


@pytest.mark.parametrize("arguments,expected", [
    ([], 1.0), (["--grid-spacing", "0.25"], 0.25),
    (["--grid-spacing", "0.5"], 0.5), (["--grid-spacing", "1.0"], 1.0),
    (["--coarsen"], 2.0),
])
def test_tutorial_cli_selects_grid(monkeypatch, tmp_path, snapshot, arguments, expected):
    selected_spacings = []
    monkeypatch.setattr(prepare_era5_tutorial.xr, "open_dataset", lambda path: snapshot)
    monkeypatch.setattr(prepare_era5_tutorial, "prepare", lambda selected: xr.Dataset(
        attrs={"negative_humidity_count": 0, "reference_radius_m": 1.0}))
    monkeypatch.setattr(prepare_era5_tutorial, "coarsen_for_tutorial",
                        lambda prepared, spacing: selected_spacings.append(spacing) or prepared)
    monkeypatch.setattr("sys.argv", ["prepare_era5_tutorial", "--raw-input", "cached.nc",
                                    "--output", str(tmp_path / "out.nc"), *arguments])
    prepare_era5_tutorial.main()
    assert selected_spacings == [expected]


def test_tutorial_cli_rejects_unsupported_grid(monkeypatch, tmp_path):
    monkeypatch.setattr("sys.argv", ["prepare_era5_tutorial", "--output", str(tmp_path / "out.nc"),
                                    "--grid-spacing", "0.75"])
    with pytest.raises(SystemExit) as exc:
        prepare_era5_tutorial.main()
    assert exc.value.code == 2

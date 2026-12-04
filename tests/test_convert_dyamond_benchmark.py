import json

import numpy as np
import pytest
import xarray as xr

from tools.convert_dyamond_benchmark import load_benchmark_dataset


def benchmark_files(tmp_path):
    latitude = np.array([-90., 0., 90.])
    longitude = np.array([-180., -90., 0., 90.])
    source = tmp_path / "winds.nc"
    dims = ("time", "pressure", "latitude", "longitude")
    xr.Dataset(
        {name: (dims, np.zeros((1, 3, 3, 4))) for name in ("u", "v", "w")},
        coords={"time": [np.datetime64("2020-09-01")], "pressure": [150., 200., 250.],
                "latitude": latitude, "longitude": longitude},
    ).to_netcdf(source)
    path = tmp_path / "n320.npz"
    values = np.arange(24, dtype=float).reshape(2, 3, 4)
    np.savez_compressed(path, values=values, mass=np.ones_like(values), latitude=latitude,
                        longitude=longitude, time=np.datetime64("2020-09-01"), support_km=1000,
                        source=str(source), mode="total_only")
    info = {"grid": "n320", "mode": "total_only", "source": str(source),
            "time_utc": "2020-09-01T00:00:00", "support_km": 1000, "grid_shape": [3, 4],
            "row_start": 0, "row_stop": 3}
    metrics = tmp_path / "n320.json"
    metrics.write_text(json.dumps(info))
    return path, metrics, values


def test_converter_preserves_data_and_documents_reconstructed_setup(tmp_path):
    path, metrics, values = benchmark_files(tmp_path)
    ds = load_benchmark_dataset(path, metrics)
    np.testing.assert_array_equal(
        ds.transfer.sel(formulation="increment", component="total").values.squeeze(), values[0])
    np.testing.assert_array_equal(
        ds.transfer.sel(formulation="les", component="total").values.squeeze(), values[1])
    assert ds.g_support_radius_m.item() == pytest.approx(1_000_000.)
    assert ds.h_support_radius_m.item() == pytest.approx(500_000.)
    np.testing.assert_array_equal(ds.stencil_pressure.values, [15000., 20000., 25000.])
    assert ds.reference_density.attrs["units"] == "kg m-3"
    assert ds.attrs["normalization"] == "none"
    assert "not recorded" in ds.attrs["calculation_provenance"]


def test_converter_rejects_mismatched_metadata(tmp_path):
    path, metrics, _ = benchmark_files(tmp_path)
    info = json.loads(metrics.read_text())
    info["support_km"] = 500
    metrics.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="metadata"):
        load_benchmark_dataset(path, metrics)

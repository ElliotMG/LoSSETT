import fcntl
import json

import netCDF4
import numpy as np
import pytest
import xarray as xr

from lossett.calc.transfer_block import append_paired_block, create_paired_block
from lossett.calc.transfer_output import paired_transfer_dataset


START = np.datetime64("2020-09-01T00:00:00")


def sample(*, hour=3, pressure=20000., support=1_000_000., value=1., source="a.nc",
           normalization="none"):
    radius = 6_400_000. - pressure / 1000
    return paired_transfer_dataset(
        values=np.full((2, 3, 4, 1), value), kernel_mass=np.ones((2, 3, 4)),
        latitude=[-90., 0., 90.], longitude=[-180., -90., 0., 90.],
        time=START + np.timedelta64(hour, "h"), pressure_pa=pressure, radius_m=radius,
        mollifier_scale=support / (4 * radius), components=("total",),
        setup={"diagnostic": "example", "normalization": normalization,
               "velocity_source": source, "calculation_provenance": "test"},
    )


def test_out_of_order_dimensions_and_sparse_records(tmp_path):
    path = tmp_path / "block.nc"
    first = sample()
    create_paired_block(path, first, block_start=START)
    append_paired_block(path, first, g_support_radius_m=1_000_000.)
    append_paired_block(path, sample(pressure=30000., value=2.), g_support_radius_m=1_000_000.)
    append_paired_block(path, sample(pressure=25000., value=3., source="b.nc"),
                        g_support_radius_m=1_000_000.)
    append_paired_block(path, sample(hour=12, pressure=25000., support=500_000., value=4.),
                        g_support_radius_m=500_000.)
    with netCDF4.Dataset(path) as raw:
        assert all(raw.dimensions[name].isunlimited() for name in ("time", "pressure", "g_support_radius"))
    with xr.open_dataset(path) as ds:
        np.testing.assert_array_equal(ds.pressure.values, [20000., 30000., 25000.])
        np.testing.assert_array_equal(ds.sortby("pressure").pressure.values, [20000., 25000., 30000.])
        assert ds.transfer.sel(time="2020-09-01T03:00", pressure=25000., g_support_radius=1_000_000.,
                               formulation="les", component="total").values[0, 0] == 3.
        assert np.isnan(ds.record_complete.sel(time="2020-09-01T12:00", pressure=20000.,
                                                g_support_radius=500_000.).item())
        assert ds.record_complete.sel(time="2020-09-01T12:00", pressure=25000.,
                                      g_support_radius=500_000.).item() == 1
        assert ds.mollifier_scale.sel(pressure=25000., g_support_radius=500_000.).item() == pytest.approx(
            500_000 / (4 * (6_400_000 - 25)))
        metadata = json.loads(ds.record_metadata.sel(time="2020-09-01T03:00", pressure=25000.,
                                                      g_support_radius=1_000_000.).item())
        assert metadata["attributes"]["velocity_source"] == "b.nc"


def test_rejects_duplicate_incompatible_and_outside_block(tmp_path):
    path = tmp_path / "block.nc"
    first = sample()
    create_paired_block(path, first, block_start=START)
    append_paired_block(path, first, g_support_radius_m=1_000_000.)
    with pytest.raises(FileExistsError):
        create_paired_block(path, first, block_start=START)
    with pytest.raises(ValueError, match="already complete"):
        append_paired_block(path, first, g_support_radius_m=1_000_000.)
    with pytest.raises(ValueError, match="configuration"):
        append_paired_block(path, sample(hour=6, normalization="row"), g_support_radius_m=1_000_000.)
    with pytest.raises(ValueError, match="12-hour"):
        append_paired_block(path, sample(hour=0), g_support_radius_m=1_000_000.)
    with pytest.raises(ValueError, match="support"):
        append_paired_block(path, sample(hour=6), g_support_radius_m=500_000.)


def test_boolean_configuration_is_preserved(tmp_path):
    path = tmp_path / "block.nc"
    first = sample()
    first.attrs["allow_underresolved_support"] = True
    create_paired_block(path, first, block_start=START)
    append_paired_block(path, first, g_support_radius_m=1_000_000.)
    with xr.open_dataset(path) as ds:
        assert json.loads(ds.attrs["configuration_json"])["allow_underresolved_support"] is True
        assert json.loads(ds.record_metadata.values.item())["attributes"]["allow_underresolved_support"] is True


def test_uncommitted_payload_can_be_retried(tmp_path, monkeypatch):
    import lossett.calc.transfer_block as block

    path = tmp_path / "block.nc"
    first = sample()
    create_paired_block(path, first, block_start=START)
    original = block._write_payload

    def interrupt(*args, **kwargs):
        original(*args, **kwargs)
        raise OSError("simulated failure")

    monkeypatch.setattr(block, "_write_payload", interrupt)
    with pytest.raises(OSError, match="simulated failure"):
        append_paired_block(path, first, g_support_radius_m=1_000_000.)
    with xr.open_dataset(path) as ds:
        assert np.isnan(ds.record_complete.values.item())
    monkeypatch.setattr(block, "_write_payload", original)
    append_paired_block(path, first, g_support_radius_m=1_000_000.)
    with xr.open_dataset(path) as ds:
        assert ds.record_complete.values.item() == 1
        np.testing.assert_array_equal(ds.transfer.values.squeeze(), np.ones((2, 3, 4)))


def test_writer_lock_rejects_concurrent_writer(tmp_path):
    path = tmp_path / "block.nc"
    first = sample()
    create_paired_block(path, first, block_start=START)
    with open(str(path) + ".lock", "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            append_paired_block(path, first, g_support_radius_m=1_000_000.)

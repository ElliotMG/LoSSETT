from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from experiments.group_filter.preprocess_n1280_month import snapshot_and_archive
from experiments.group_filter.regional_n1280_month import assemble
from experiments.group_filter.regional_pairwise_map import COMPONENTS, FORMULATIONS


def test_snapshot_archive_interval():
    time, path = snapshot_and_archive(0, Path("/archive"))
    assert time.isoformat() == "2020-09-01T00:00:00"
    assert path.name.endswith("20200831T1200Z.pp")
    _, path = snapshot_and_archive(4, Path("/archive"))
    assert path.name.endswith("20200901T0000Z.pp")
    _, path = snapshot_and_archive(5, Path("/archive"))
    assert path.name.endswith("20200901T1200Z.pp")
    with pytest.raises(ValueError):
        snapshot_and_archive(240, Path("/archive"))


def test_assemble_regional_blocks_and_validate_metadata(tmp_path):
    source = tmp_path / "input.nc"
    latitude = np.linspace(30, 70, 8)
    longitude = np.array([-130., 0., 30.])
    xr.Dataset(coords={"latitude": latitude, "longitude": longitude}).to_netcdf(source)
    part_dir = tmp_path / "parts" / "20200901T0000Z"
    part_dir.mkdir(parents=True)
    for i, lat in enumerate(latitude):
        dataset = xr.Dataset(
            {"transfer": (("g_support_radius", "formulation", "latitude", "longitude", "component"),
                          np.full((3, 2, 1, 3, 5), i, dtype=float)),
             "kernel_mass": (("g_support_radius", "formulation", "latitude", "longitude"),
                             np.ones((3, 2, 1, 3))),
             "stencil_pressure": (("stencil",), [15000., 20000., 25000.]),
             "stencil_radius": (("stencil",), [3., 2., 1.]),
             "reference_density": (("stencil",), [1., 2., 3.]),
             "max_sampled_transfer_difference": (("g_support_radius",), [i, i, i]),
             "max_sampled_mass_difference": (("g_support_radius",), [i, i, i])},
            coords={"g_support_radius": [250000., 500000., 1000000.], "formulation": list(FORMULATIONS),
                    "latitude": [lat], "longitude": longitude, "component": list(COMPONENTS),
                    "stencil": [0, 1, 2], "time": np.datetime64("2020-09-01")},
            attrs={"source": str(source), "pressure_pa": 20000., "normalization": "none",
                   "calculator_module": "combined", "original_module": "original", "compute_wall_seconds": 1.},
        )
        dataset.to_netcdf(part_dir / f"part_{i:02d}.nc")
    args = SimpleNamespace(index=0, input=source, root=tmp_path, reference_map=None)
    assemble(args)
    with xr.open_dataset(tmp_path / "netcdf" / "20200901T0000Z_n1280_decomposed.nc") as result:
        np.testing.assert_array_equal(result.latitude.values, latitude)
        np.testing.assert_array_equal(result.transfer.isel(g_support_radius=0, formulation=0,
                                                           longitude=0, component=0).values, np.arange(8))
        np.testing.assert_array_equal(result.max_sampled_transfer_difference.values, [7, 7, 7])
        assert result.attrs["compute_wall_seconds_sum_across_blocks"] == 8
    with pytest.raises(FileExistsError):
        assemble(args)

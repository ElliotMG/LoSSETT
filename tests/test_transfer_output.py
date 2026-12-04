import numpy as np
import pytest
import xarray as xr

from lossett.calc.transfer_output import paired_transfer_dataset, write_transfer_dataset


def example_dataset(components=("total",)):
    shape = (2, 3, 4, len(components))
    values = np.arange(np.prod(shape), dtype=float).reshape(shape)
    return paired_transfer_dataset(
        values=values,
        kernel_mass=np.ones((2, 3, 4)),
        latitude=np.array([-90., 0., 90.]),
        longitude=np.array([-180., -90., 0., 90.]),
        time=np.datetime64("2020-09-01T00:00:00"),
        pressure_pa=20000.,
        radius_m=6_400_000.,
        mollifier_scale=0.01,
        components=components,
        setup={"diagnostic": "example", "normalization": "none",
               "velocity_source": "example.nc", "calculation_provenance": "example"},
    )


@pytest.mark.parametrize("suffix", [".nc", ".zarr"])
def test_paired_transfer_round_trip_and_metadata(tmp_path, suffix):
    ds = example_dataset(("total", "horizontal_isotropic", "horizontal_deviatoric",
                          "vertical_normal", "mixed"))
    path = tmp_path / ("transfer" + suffix)
    write_transfer_dataset(ds, path)
    with (xr.open_dataset(path) if suffix == ".nc" else xr.open_zarr(path)) as actual:
        xr.testing.assert_identical(actual.load(), ds)
        assert actual.transfer.sel(formulation="les", component="mixed").values.item(0) == 64.
        assert actual.mollifier_length_m.item() == pytest.approx(64_000.)
        assert actual.g_support_radius_m.item() == pytest.approx(256_000.)
        assert actual.h_support_radius_m.item() == pytest.approx(128_000.)
        assert actual.pressure.attrs["units"] == "Pa"
        assert actual.transfer.attrs["units"] == "m2 s-3"
        assert actual.attrs["normalization"] == "none"
        assert actual.attrs["velocity_source"] == "example.nc"
    with pytest.raises(FileExistsError):
        write_transfer_dataset(ds, path)


def test_invalid_shapes_and_scales_are_rejected():
    kwargs = dict(
        values=np.zeros((2, 3, 4, 1)), kernel_mass=np.ones((2, 3, 4)),
        latitude=[-90., 0., 90.], longitude=[-180., -90., 0., 90.],
        time=np.datetime64("2020-09-01"), pressure_pa=20000., radius_m=6_400_000.,
        mollifier_scale=0.01, components=("total",),
        setup={"diagnostic": "example", "normalization": "none",
               "velocity_source": "example.nc", "calculation_provenance": "example"},
    )
    with pytest.raises(ValueError, match="shape"):
        paired_transfer_dataset(**{**kwargs, "kernel_mass": np.ones((3, 4))})
    with pytest.raises(ValueError, match="mollifier"):
        paired_transfer_dataset(**{**kwargs, "mollifier_scale": np.pi / 4})
    with pytest.raises(ValueError, match="component"):
        paired_transfer_dataset(**{**kwargs, "components": ("total", "total")})
    with pytest.raises(ValueError, match="setup"):
        paired_transfer_dataset(**{**kwargs, "setup": {"normalization": "none"}})

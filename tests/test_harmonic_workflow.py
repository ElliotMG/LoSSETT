import subprocess
import sys

import numpy as np
import pytest
import xarray as xr

from lossett.calc.compute_harmonic_transfer import harmonic_transfer_dataset
from lossett.calc.harmonic_increment_filter import calculate_increment
from lossett.calc.harmonic_les_filter import calculate_les
from lossett.calc.transfer_output import write_transfer_dataset


def input_dataset():
    lat = np.linspace(-90, 90, 17)
    lon = np.arange(32) * 360 / 32
    shape = (1, 3, len(lat), len(lon))
    u = np.broadcast_to(np.cos(np.deg2rad(lat))[None, None, :, None], shape).copy()
    u *= np.array([1., 1.2, 1.4])[None, :, None, None]
    w = np.broadcast_to(np.sin(np.deg2rad(lat))[None, None, :, None], shape).copy()
    ds = xr.Dataset(
        {"u": (("time", "pressure", "latitude", "longitude"), u),
         "v": (("time", "pressure", "latitude", "longitude"), np.zeros(shape)),
         "w": (("time", "pressure", "latitude", "longitude"), w)},
        coords={"time": [np.datetime64("2020-09-01")], "pressure": [150., 200., 250.],
                "latitude": lat, "longitude": lon},
    )
    ds.pressure.attrs["units"] = "hPa"
    return ds


def options():
    return dict(time_index=0, level_dim="pressure", levels=[150., 200., 250.],
                pressure_unit="hPa", density=[0.24, 0.32, 0.40], gravity=10.,
                initial_radius=6_400_000., scales=[0.4, 0.6], lmax=4,
                velocity_source="example.nc")


@pytest.mark.parametrize("suffix", [".nc", ".zarr"])
def test_harmonic_workflow_matches_calculations_and_round_trips(tmp_path, suffix):
    source = input_dataset()
    out = harmonic_transfer_dataset(source, **options())
    assert out.transfer.dims == ("time", "pressure", "mollifier_scale", "formulation",
                                 "component", "latitude", "longitude")
    assert "kernel_mass" not in out
    np.testing.assert_array_equal(out.reference_pressure, [15000., 20000., 25000.])
    np.testing.assert_allclose(out.reference_density, options()["density"])
    assert out.attrs["input_lmax"] == 4
    assert out.attrs["filtered_moment_lmax"] == 4
    assert out.attrs["increment_product_analysis_lmax"] == 12
    assert out.attrs["les_product_analysis_lmax"] == 8
    assert out.g_support_radius_m.values[0, 0] == pytest.approx(4 * 0.4 * out.shell_radius.item())
    assert out.transfer.attrs["units"] == "m2 s-3"
    lat, lon = np.deg2rad(source.latitude.values), np.deg2rad(source.longitude.values)
    fields = [source[name].values[0] for name in ("u", "v", "w")]
    for scale in (0.4, 0.6):
        args = (lat, lon, out.reference_radius.values, out.reference_pressure.values,
                out.reference_density.values, 10., *fields, scale)
        for name, expected in (("increment", calculate_increment(*args, lmax=4)),
                               ("les", calculate_les(*args, lmax=4)[0])):
            np.testing.assert_allclose(out.transfer.sel(formulation=name, mollifier_scale=scale).values[0, 0],
                                       expected.transpose(2, 0, 1), rtol=0, atol=0)
    path = tmp_path / ("transfer" + suffix)
    write_transfer_dataset(out, path)
    with (xr.open_dataset(path) if suffix == ".nc" else xr.open_zarr(path)) as actual:
        xr.testing.assert_identical(actual.load(), out)
    with pytest.raises(FileExistsError):
        write_transfer_dataset(out, path)


def test_cli_selects_single_formulation(tmp_path):
    source, output = tmp_path / "input.nc", tmp_path / "output.nc"
    input_dataset().to_netcdf(source)
    process = subprocess.run(
        [sys.executable, "-m", "lossett.calc.compute_harmonic_transfer",
         "--velocity-file", str(source), "--output", str(output), "--time-index", "0",
         "--levels", "150", "200", "250", "--pressure-unit", "hPa",
         "--density", "0.24", "0.32", "0.4", "--gravity", "10",
         "--initial-radius", "6400000", "--scales", "0.4", "--lmax", "4",
         "--formulations", "les"], capture_output=True, text=True,
    )
    assert process.returncode == 0, process.stderr
    with xr.open_dataset(output) as out:
        assert out.formulation.values.tolist() == ["les"]
        assert out.attrs["velocity_source"] == str(source)
        assert np.isfinite(out.transfer).all()


def test_harmonic_workflow_rejects_invalid_inputs():
    source = input_dataset()
    with pytest.raises(ValueError, match="pressure unit"):
        harmonic_transfer_dataset(source, **{**options(), "pressure_unit": "Pa"})
    with pytest.raises(ValueError, match="scales"):
        harmonic_transfer_dataset(source, **{**options(), "scales": [np.pi / 4]})
    with pytest.raises(ValueError, match="monotonic"):
        harmonic_transfer_dataset(source, **{**options(), "levels": [150., 250., 200.]})
    with pytest.raises(ValueError, match="formulations"):
        harmonic_transfer_dataset(source, **{**options(), "formulations": ("les", "les")})
    with pytest.raises(ValueError, match="decoded datetime64"):
        harmonic_transfer_dataset(source.assign_coords(time=[0]), **options())
    with pytest.warns(UserWarning, match="sampling heuristic"):
        harmonic_transfer_dataset(source, **{**options(), "scales": [0.01], "formulations": ("les",)})

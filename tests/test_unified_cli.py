import numpy as np
import pytest
import xarray as xr

from lossett.cli import _check_supported, _parser, main
from lossett.calc.harmonic_increment_filter import calculate_increment


def _input(path):
    latitude = np.linspace(-90, 90, 9)
    longitude = np.arange(16) * 360 / 16
    z = np.arange(5.)
    times = np.array(["2020-01-01T00:00", "2020-01-01T01:00"], dtype="datetime64[ns]")
    shape = (2, 5, len(latitude), len(longitude))
    w = np.broadcast_to(np.sin(np.deg2rad(latitude))[None, None, :, None], shape).copy()
    w *= (1 + z[None, :, None, None] / 10)
    dataset = xr.Dataset(
        {"u": (("time", "z", "lat", "lon"), np.zeros(shape)),
         "v": (("time", "z", "lat", "lon"), np.zeros(shape)),
         "w": (("time", "z", "lat", "lon"), w)},
        coords={"time": times, "z": z, "lat": latitude, "lon": longitude},
        attrs={"history": "collocated on a regular grid", "prefilter_history": "degree-2 projection"},
    )
    dataset.z.attrs["units"] = "m"
    dataset.to_netcdf(path)
    return dataset


def _arguments(path, output):
    return ["--input", str(path), "--output-dir", str(output), "--geometry", "spherical",
            "--fluid", "boussinesq", "--vertical-coordinate-type", "z",
            "--vertical-coordinate", "z", "--levels", "2", "--vertical-velocity-type", "w",
            "--x-coordinate", "lat", "--y-coordinate", "lon", "--times", "1",
            "--transfer-type", "both", "--support-radii", "80", "--base-radius", "100", "--lmax", "2"]


def test_unified_cli_calculates_selected_level_and_records_provenance(tmp_path):
    path = tmp_path / "input.nc"
    ds = _input(path)
    with pytest.warns(UserWarning, match="support diameter"):
        main(_arguments(path, tmp_path) + ["--compute-decomposition",
                                         "--collocation-history", "linear interpolation"])
    with xr.open_dataset(tmp_path / "transfer.nc") as out:
        assert out.transfer.dtype == np.dtype("float32")
        assert out.formulation.values.tolist() == ["increment", "les"]
        assert out.attrs["atmosphere"] == "shallow"
        assert out.attrs["kernel_relationship"] == "matched"
        assert out.attrs["scale_reference"] == "g"
        assert out.attrs["prefilter_history"] == "degree-2 projection"
        assert out.attrs["collocation_history"] == "linear interpolation"
        assert out.attrs["input_history"] == "collocated on a regular grid"
        assert out.attrs["software_revision"] != ""
        np.testing.assert_array_equal(out.stencil_coordinate, [[1., 2., 3.]])
        np.testing.assert_allclose(out.g_support_radius, [80.])
        np.testing.assert_allclose(out.h_support_radius, [40.])
        zero = np.zeros((3, 9, 16))
        expected = calculate_increment(
            np.deg2rad(ds.lat), np.deg2rad(ds.lon), [101., 102., 103.], [1., 2., 3.],
            None, None, zero, zero, ds.w.values[1, 1:4], 0.2, lmax=2,
            coordinate_type="height", fluid="boussinesq", atmosphere="shallow", shallow_radius=100.,
        )
        np.testing.assert_allclose(out.transfer.sel(formulation="increment").values[0, 0, 0],
                                   expected.transpose(2, 0, 1).astype("float32"), rtol=0, atol=0)
    with pytest.raises(FileExistsError):
        main(_arguments(path, tmp_path))


def test_datetime_representative_scale_and_explicit_stencil(tmp_path):
    path = tmp_path / "input.nc"
    _input(path)
    args = _arguments(path, tmp_path)
    args[args.index("--times") + 1] = "2020-01-01T01:00:00Z"
    args[args.index("--support-radii")] = "--representative-lengths"
    with pytest.warns(UserWarning, match="support diameter"):
        main(args + ["--time-coord-sel-format", "datetime", "--stencil", "0", "2", "4",
                     "--representative-factor", "2", "--subdomain", "-45", "45", "0", "180"])
    with xr.open_dataset(tmp_path / "transfer.nc") as out:
        np.testing.assert_array_equal(out.stencil_coordinate, [[0., 2., 4.]])
        np.testing.assert_allclose(out.g_support_radius, [40.])
        np.testing.assert_allclose(out.representative_length, [80.])
        assert out.sizes["latitude"] == 5
        assert out.sizes["longitude"] == 9
        assert out.attrs["scale_input_type"] == "representative_length"
        assert out.attrs["collocation_history"] == "unknown"


def test_pressure_and_height_cli_agree_with_constant_reference_density(tmp_path):
    height_path = tmp_path / "height.nc"
    source = _input(height_path)
    pressure_path = tmp_path / "pressure.nc"
    pressure = source.assign_coords(z=1000. - source.z.values).rename({"z": "pressure"})
    pressure.pressure.attrs["units"] = "hPa"
    pressure.to_netcdf(pressure_path)
    height_dir, pressure_dir = tmp_path / "height", tmp_path / "pressure"
    height_dir.mkdir()
    pressure_dir.mkdir()
    height_args = _arguments(height_path, height_dir) + ["--output-dtype", "float64"]
    pressure_args = _arguments(pressure_path, pressure_dir) + [
        "--output-dtype", "float64", "--vertical-coordinate-type", "p",
        "--vertical-coordinate", "pressure", "--levels", "998", "--reference-density", "10",
        "--gravity", "10", "--reference-pressure", "1000", "--reference-radius", "100",
    ]
    with pytest.warns(UserWarning, match="support diameter"):
        main(height_args)
    with pytest.warns(UserWarning, match="support diameter"):
        main(pressure_args)
    with xr.open_dataset(height_dir / "transfer.nc") as height, xr.open_dataset(pressure_dir / "transfer.nc") as pres:
        np.testing.assert_allclose(pres.transfer, height.transfer, rtol=0, atol=1e-14)
        np.testing.assert_allclose(pres.reference_radius, [102.])
        np.testing.assert_allclose(pres.reference_density, [[10., 10., 10.]])
        assert pres.level.attrs["units"] == "Pa"


def test_cli_rejects_missing_stencil_neighbours_and_bad_coordinate_units(tmp_path):
    path = tmp_path / "input.nc"
    source = _input(path)
    with pytest.raises(ValueError, match="neighbouring level"):
        main(_arguments(path, tmp_path) + ["--levels", "0"])
    source.lat.attrs["units"] = "radians"
    source.to_netcdf(path, mode="w")
    with pytest.raises(ValueError, match="geographic degrees"):
        main(_arguments(path, tmp_path))


@pytest.mark.parametrize("options, message", [
    (["--boundary", "limited-area"], "global-sphere"),
    (["--vertical-velocity-type", "omega"], "pressure velocity"),
    (["--increment-position", "midpoint"], "midpoint increments"),
    (["--kernel", "heat"], "kernel"),
])
def test_planned_options_fail_explicitly(tmp_path, options, message):
    args = _parser().parse_args(_arguments(tmp_path / "input.nc", tmp_path) + options)
    with pytest.raises(NotImplementedError, match=message):
        _check_supported(args)

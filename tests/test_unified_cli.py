import json

import numpy as np
import pytest
import xarray as xr

from lossett.cli import _check_supported, _parse_arguments, _parser, main
from lossett.calc.harmonic_increment_filter import calculate_increment
from lossett.calc.harmonic_les_filter import calculate_les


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
            "--transfer-type", "both", "--kernel", "mollifier", "--support-radii", "80",
            "--base-radius", "100", "--lmax", "2"]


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


@pytest.mark.parametrize("horizontal_only", [False, True])
def test_cli_warns_about_vertical_resolution_for_both_velocity_modes(tmp_path, horizontal_only):
    source = tmp_path / "input.nc"
    _input(source)
    args = _arguments(source, tmp_path)
    if horizontal_only:
        args += ["--horizontal-only", "horizontal-velocity"]
    with pytest.warns(UserWarning) as recorded:
        main(args)
    messages = [str(warning.message) for warning in recorded]
    assert sum("vertical derivatives use a three-point stencil" in message for message in messages) == 1
    assert any("interpolation cannot recover" in message.lower() for message in messages)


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
        resolved = json.loads(pres.attrs["resolved_config"])
        assert resolved["vertical_unit"] == "hPa"
        assert resolved["resolved_stencil_coordinate_unit"] == "Pa"
        assert resolved["resolved_stencil_coordinates"] == [[99900., 99800., 99700.]]


def test_cli_rejects_missing_stencil_neighbours_and_bad_coordinate_units(tmp_path):
    path = tmp_path / "input.nc"
    source = _input(path)
    with pytest.raises(ValueError, match="neighbouring level"):
        main(_arguments(path, tmp_path) + ["--levels", "0"])
    source.lat.attrs["units"] = "radians"
    source.to_netcdf(path, mode="w")
    with pytest.raises(ValueError, match="geographic degrees"):
        main(_arguments(path, tmp_path))


@pytest.mark.parametrize("atmosphere", ["shallow", "deep"])
def test_spherical_horizontal_velocity_mode_matches_explicit_zero_w(tmp_path, atmosphere):
    source = tmp_path / "source.nc"
    ds = _input(source)
    latitude = np.deg2rad(ds.lat.values)[None, None, :, None]
    vertical = 1 + ds.z.values[None, :, None, None] / 10
    ds["u"].values[:] = vertical * np.cos(latitude)
    ds["v"].values[:] = vertical * np.sin(latitude) * np.cos(latitude)
    no_w, zero_w = tmp_path / "no_w.nc", tmp_path / "zero_w.nc"
    ds.drop_vars("w").to_netcdf(no_w)
    ds.assign(w=xr.zeros_like(ds.w)).to_netcdf(zero_w)
    mode_dir, reference_dir = tmp_path / "mode", tmp_path / "reference"
    mode_dir.mkdir()
    reference_dir.mkdir()
    common = ["--atmosphere", atmosphere, "--compute-decomposition", "--output-dtype", "float64"]
    with pytest.warns(UserWarning, match="support diameter"):
        main(_arguments(no_w, mode_dir) + common + ["--horizontal-only", "horizontal-velocity"])
    with pytest.warns(UserWarning, match="support diameter"):
        main(_arguments(zero_w, reference_dir) + common)
    with xr.open_dataset(mode_dir / "transfer.nc") as actual, \
            xr.open_dataset(reference_dir / "transfer.nc") as expected:
        np.testing.assert_allclose(actual.transfer, expected.transfer, rtol=0, atol=1e-14)
        assert np.max(np.abs(actual.transfer.sel(component="total"))) > 1e-8
        assert actual.attrs["horizontal_only"] == "horizontal-velocity"
        assert actual.attrs["input_variable_names"] == "u, v"
        assert "not read" in actual.attrs["velocity_treatment"]


@pytest.mark.parametrize("atmosphere", ["shallow", "deep"])
def test_spherical_fft_les_cli_matches_calculator_and_records_mass(tmp_path, atmosphere):
    from lossett.calc.spherical_fft_les_filter import calculate_les

    source = tmp_path / "input.nc"
    ds = _input(source)
    latitude = np.deg2rad(ds.lat.values)[None, None, :, None]
    ds["u"].values[:] = np.cos(latitude)
    ds["v"].values[:] = np.sin(latitude) * np.cos(latitude)
    ds.to_netcdf(source, mode="w")
    args = _arguments(source, tmp_path)
    args[args.index("--transfer-type") + 1] = "les"
    lmax = args.index("--lmax")
    del args[lmax:lmax + 2]
    args += ["--backend", "fft", "--atmosphere", atmosphere, "--quadrature-tolerance", "0.5",
             "--compute-decomposition", "--output-dtype", "float64", "--subdomain", "-45", "45", "0", "180"]
    with pytest.warns(UserWarning, match="H support diameter"):
        main(args)
    radius = 100. if atmosphere == "shallow" else 102.
    expected, mass = calculate_les(
        np.deg2rad(ds.lat), np.deg2rad(ds.lon), [101., 102., 103.], [1., 2., 3.], None, 9.81,
        *(ds[name].values[1, 1:4] for name in ("u", "v", "w")), 80 / (2 * radius),
        coordinate_type="height", fluid="boussinesq", atmosphere=atmosphere,
        shallow_radius=100. if atmosphere == "shallow" else None, quadrature_tolerance=0.5,
    )
    with xr.open_dataset(tmp_path / "transfer.nc") as out:
        rows, cols = slice(2, 7), slice(0, 9)
        np.testing.assert_allclose(out.transfer.values[0, 0, 0, 0], expected[rows, cols].transpose(2, 0, 1))
        np.testing.assert_allclose(out.kernel_mass.values[0, 0, 0], mass[rows, cols])
        assert out.attrs["backend"] == "fft"
        assert out.attrs["normalization"] == "none"
        assert json.loads(out.attrs["resolved_config"])["quadrature_tolerance"] == 0.5
        assert "lmax" not in out.attrs


def test_spherical_fft_rejects_harmonic_options(tmp_path):
    args = _arguments(tmp_path / "input.nc", tmp_path)
    lmax = args.index("--lmax")
    del args[lmax:lmax + 2]
    main(args + ["--backend", "fft", "--validate-config"])
    with pytest.raises(ValueError, match="lmax"):
        main(args + ["--backend", "fft", "--lmax", "2", "--validate-config"])
    with pytest.raises(ValueError, match="quadrature tolerance"):
        main(args + ["--backend", "fft", "--quadrature-tolerance", "0", "--validate-config"])


@pytest.mark.parametrize("atmosphere", ["shallow", "deep"])
@pytest.mark.parametrize("relationship", ["matched", "same"])
def test_pairwise_map_matches_fft_full_workflow(tmp_path, atmosphere, relationship):
    pytest.importorskip("numba")
    from lossett.calc.spherical_fft_increment_filter import calculate_increment
    from lossett.calc.spherical_fft_les_filter import calculate_les
    from lossett.calc.spherical_pairwise_filter import PairwiseMap

    ds = _input(tmp_path / "input.nc")
    latitude = np.deg2rad(ds.lat.values)
    longitude = np.deg2rad(ds.lon.values)
    ds["u"].values[:] = np.cos(latitude)[None, None, :, None]
    ds["v"].values[:] = (np.sin(latitude) * np.cos(latitude))[None, None, :, None]
    fields = [ds[name].values[1, 1:4] for name in ("u", "v", "w")]
    radius = 100. if atmosphere == "shallow" else 102.
    scale = 80 / ((4 if relationship == "matched" else 2) * radius)
    common = dict(coordinate_type="height", fluid="boussinesq", atmosphere=atmosphere,
                  shallow_radius=100. if atmosphere == "shallow" else None, quadrature_tolerance=0.5)
    inputs = (latitude, longitude, [101., 102., 103.], [1., 2., 3.], None, 9.81, *fields, scale)
    pairwise = PairwiseMap(*inputs, kernel_relationship=relationship, **common)
    actual, masses = pairwise.calculate(("increment", "les"), decomposition=True)
    increment, inc_mass = calculate_increment(*inputs, kernel_relationship=relationship, **common)
    les, les_mass = calculate_les(*inputs, **common)
    np.testing.assert_allclose(actual, np.stack((increment, les)), rtol=2e-10, atol=2e-13)
    np.testing.assert_allclose(masses, np.stack((inc_mass, les_mass)), rtol=2e-10, atol=2e-13)
    total_only, total_masses = pairwise.calculate(("increment", "les"), decomposition=False)
    np.testing.assert_allclose(total_only[..., 0], actual[..., 0], rtol=2e-10, atol=2e-13)
    np.testing.assert_allclose(total_masses, masses, rtol=0, atol=0)


@pytest.mark.parametrize("kernel,relationship,cutoff", [
    ("gaussian", "same", 2.),
    ("gaussian", "matched", 2.),
    ("gaussian", "same", None),
    ("heat", "same", 2.),
    ("heat", "matched", None),
])
def test_noncompact_spatial_workflows_match(tmp_path, kernel, relationship, cutoff):
    pytest.importorskip("numba")
    from lossett.calc.spherical_fft_increment_filter import calculate_increment
    from lossett.calc.spherical_fft_les_filter import calculate_les
    from lossett.calc.spherical_pairwise_filter import PairwiseMap

    ds = _input(tmp_path / "input.nc")
    latitude = np.deg2rad(ds.lat.values)
    longitude = np.deg2rad(ds.lon.values)
    ds["u"].values[:] = np.cos(latitude)[None, None, :, None]
    ds["v"].values[:] = (np.sin(latitude) * np.cos(latitude))[None, None, :, None]
    fields = [ds[name].values[1, 1:4] for name in ("u", "v", "w")]
    inputs = (latitude, longitude, [101., 102., 103.], [1., 2., 3.], None, 9.81, *fields, 0.4)
    common = dict(coordinate_type="height", fluid="boussinesq", atmosphere="shallow",
                  shallow_radius=100., quadrature_tolerance=10., kernel=kernel,
                  cutoff_multiplier=cutoff, full_support=cutoff is None)
    pairwise = PairwiseMap(*inputs, kernel_relationship=relationship, **common)
    actual, masses = pairwise.calculate(("increment", "les"), decomposition=True)
    increment, inc_mass = calculate_increment(*inputs, kernel_relationship=relationship, **common)
    les, les_mass = calculate_les(*inputs, **common)
    np.testing.assert_allclose(actual, np.stack((increment, les)), rtol=2e-9, atol=2e-12)
    np.testing.assert_allclose(masses, np.stack((inc_mass, les_mass)), rtol=2e-9, atol=2e-12)


def test_noncompact_spatial_requires_explicit_support_choice():
    from lossett.calc.spherical_fft_kernels import build_kernels

    lat = np.linspace(-np.pi / 2, np.pi / 2, 7)
    with pytest.raises(ValueError, match="support"):
        build_kernels(lat, 12, 3, 0.4, kernel="gaussian", filter_kind="les")
    with pytest.raises(ValueError, match="support"):
        build_kernels(lat, 12, 3, 0.4, kernel="heat", filter_kind="les",
                      cutoff_multiplier=2., full_support=True)


@pytest.mark.parametrize("atmosphere,relationship,formulation", [
    ("shallow", "matched", "both"),
    ("deep", "same", "increment"),
    ("shallow", "same", "les"),
])
def test_spherical_pairwise_cli_matches_fft(tmp_path, atmosphere, relationship, formulation):
    pytest.importorskip("numba")
    source = tmp_path / "input.nc"
    ds = _input(source)
    latitude = np.deg2rad(ds.lat.values)[None, None, :, None]
    ds["u"].values[:] = np.cos(latitude)
    ds["v"].values[:] = np.sin(latitude) * np.cos(latitude)
    ds.to_netcdf(source, mode="w")
    pair_dir, fft_dir = tmp_path / "pair", tmp_path / "fft"
    pair_dir.mkdir()
    fft_dir.mkdir()
    for backend, directory in (("pairwise", pair_dir), ("fft", fft_dir)):
        args = _arguments(source, directory)
        i = args.index("--lmax")
        del args[i:i + 2]
        args[args.index("--transfer-type") + 1] = formulation
        args += ["--backend", backend, "--atmosphere", atmosphere, "--kernel-relationship", relationship,
                 "--quadrature-tolerance", "0.5", "--compute-decomposition", "--output-dtype", "float64",
                 "--subdomain", "-45", "45", "0", "180"]
        with pytest.warns(UserWarning, match="support diameter"):
            main(args)
    with xr.open_dataset(pair_dir / "transfer.nc") as actual, xr.open_dataset(fft_dir / "transfer.nc") as expected:
        np.testing.assert_allclose(actual.transfer, expected.transfer, rtol=2e-10, atol=2e-13)
        np.testing.assert_allclose(actual.kernel_mass, expected.kernel_mass, rtol=2e-10, atol=2e-13)
        assert actual.attrs["backend"] == "pairwise"
        assert actual.attrs["normalization"] == "none"
        assert json.loads(actual.attrs["resolved_config"])["quadrature_tolerance"] == 0.5


def test_spherical_pairwise_cli_pressure_anelastic_horizontal_only(tmp_path):
    pytest.importorskip("numba")
    source = tmp_path / "input.nc"
    ds = _input(source).drop_vars("w")
    latitude = np.deg2rad(ds.lat.values)[None, None, :, None]
    ds["u"].values[:] = np.cos(latitude)
    ds["v"].values[:] = np.sin(latitude) * np.cos(latitude)
    ds = ds.assign_coords(z=1000. - ds.z.values).rename({"z": "pressure"})
    ds.pressure.attrs["units"] = "hPa"
    ds.to_netcdf(source, mode="w")
    outputs = []
    for backend in ("pairwise", "fft"):
        directory = tmp_path / backend
        directory.mkdir()
        args = _arguments(source, directory)
        i = args.index("--lmax")
        del args[i:i + 2]
        args += ["--backend", backend, "--atmosphere", "deep", "--fluid", "anelastic",
                 "--vertical-coordinate-type", "p", "--vertical-coordinate", "pressure",
                 "--levels", "998", "--reference-density", "1", "1.1", "1.2", "1.3", "1.4",
                 "--reference-pressure", "1000", "--reference-radius", "100", "--gravity", "10",
                 "--quadrature-tolerance", "0.5", "--horizontal-only", "horizontal-velocity",
                 "--output-dtype", "float64"]
        with pytest.warns(UserWarning, match="support diameter"):
            main(args)
        with xr.open_dataset(directory / "transfer.nc") as out:
            outputs.append(out.load())
    np.testing.assert_allclose(outputs[0].transfer, outputs[1].transfer, rtol=2e-10, atol=2e-13)
    np.testing.assert_allclose(outputs[0].kernel_mass, outputs[1].kernel_mass, rtol=2e-10, atol=2e-13)
    assert outputs[0].attrs["input_variable_names"] == "u, v"


@pytest.mark.parametrize("atmosphere", ["shallow", "deep"])
@pytest.mark.parametrize("relationship", ["matched", "same"])
@pytest.mark.parametrize("formulation", ["increment", "both"])
def test_spherical_fft_increment_cli_matches_calculator(tmp_path, atmosphere, relationship, formulation):
    from lossett.calc.spherical_fft_increment_filter import calculate_increment

    source = tmp_path / "input.nc"
    ds = _input(source)
    latitude = np.deg2rad(ds.lat.values)[None, None, :, None]
    vertical = 1 + ds.z.values[None, :, None, None] / 10
    ds["u"].values[:] = vertical * np.cos(latitude)
    ds["v"].values[:] = vertical * np.sin(latitude) * np.cos(latitude)
    ds.to_netcdf(source, mode="w")
    args = _arguments(source, tmp_path)
    args[args.index("--transfer-type") + 1] = formulation
    args[args.index("--support-radii") + 1] = "200"
    lmax = args.index("--lmax")
    del args[lmax:lmax + 2]
    args += ["--backend", "fft", "--atmosphere", atmosphere, "--kernel-relationship", relationship,
             "--quadrature-tolerance", "0.5", "--compute-decomposition", "--output-dtype", "float64"]
    main(args)
    radius = 100. if atmosphere == "shallow" else 102.
    scale = 200 / ((4 if relationship == "matched" else 2) * radius)
    expected, mass = calculate_increment(
        np.deg2rad(ds.lat), np.deg2rad(ds.lon), [101., 102., 103.], [1., 2., 3.], None, 9.81,
        *(ds[name].values[1, 1:4] for name in ("u", "v", "w")), scale,
        coordinate_type="height", fluid="boussinesq", atmosphere=atmosphere,
        shallow_radius=100. if atmosphere == "shallow" else None, quadrature_tolerance=0.5,
        kernel_relationship=relationship,
    )
    with xr.open_dataset(tmp_path / "transfer.nc") as out:
        np.testing.assert_allclose(out.transfer.sel(formulation="increment").values[0, 0, 0],
                                   expected.transpose(2, 0, 1))
        actual_mass = out.kernel_mass.sel(formulation="increment") if formulation == "both" else out.kernel_mass
        np.testing.assert_allclose(actual_mass.values[0, 0, 0], mass)
        assert ("formulation" in out.kernel_mass.dims) == (formulation == "both")
        assert out.kernel_mass.attrs["description"] == "G for increment, H for LES"


def test_spherical_fft_pressure_anelastic_horizontal_only_zarr(tmp_path):
    from lossett.calc.group_increments import hydrostatic_radius
    from lossett.calc.spherical_fft_increment_filter import calculate_increment
    from lossett.calc.spherical_fft_les_filter import calculate_les

    source = tmp_path / "input.nc"
    ds = _input(source).assign_coords(z=[1000., 980., 960., 940., 920.]).rename({"z": "pressure"})
    ds.pressure.attrs["units"] = "hPa"
    latitude = np.deg2rad(ds.lat.values)[None, None, :, None]
    ds["u"].values[:] = np.cos(latitude)
    ds["v"].values[:] = np.sin(latitude) * np.cos(latitude)
    ds.drop_vars("w").to_netcdf(source, mode="w")
    args = _arguments(source, tmp_path)
    for option, value in (("--fluid", "anelastic"), ("--vertical-coordinate-type", "p"),
                          ("--vertical-coordinate", "pressure"), ("--levels", "960"),
                          ("--transfer-type", "both"), ("--support-radii", "8000000"),
                          ("--base-radius", "6371000")):
        args[args.index(option) + 1] = value
    lmax = args.index("--lmax")
    del args[lmax:lmax + 2]
    args += ["--backend", "fft", "--horizontal-only", "horizontal-velocity",
             "--reference-density", "1.2", "1.1", "1.0", "0.9", "0.8",
             "--reference-pressure", "960", "--reference-radius", "6371000",
             "--quadrature-tolerance", "0.5", "--output-dtype", "float64", "--output-format", "zarr"]
    with pytest.warns(UserWarning, match="H support diameter"):
        main(args)
    rho = np.array([1.1, 1., 0.9])
    pressure = np.array([98000., 96000., 94000.])
    lower_radius = hydrostatic_radius(pressure[1::-1], rho[1::-1], 9.81, 6371000.)[-1]
    upper_radius = hydrostatic_radius(pressure[1:], rho[1:], 9.81, 6371000.)[-1]
    zero = np.zeros_like(ds.u.values[1, 1:4])
    arguments = (np.deg2rad(ds.lat), np.deg2rad(ds.lon), [lower_radius, 6371000., upper_radius],
                 pressure, rho, 9.81, ds.u.values[1, 1:4], ds.v.values[1, 1:4], zero,
                 8000000 / (4 * 6371000))
    options = dict(coordinate_type="pressure", fluid="anelastic",
                   atmosphere="shallow", shallow_radius=6371000., quadrature_tolerance=0.5)
    expected_les, mass_les = calculate_les(*arguments, **options)
    expected_inc, mass_inc = calculate_increment(*arguments, **options)
    with xr.open_zarr(tmp_path / "transfer.zarr") as out:
        for name, expected, mass in (("les", expected_les, mass_les), ("increment", expected_inc, mass_inc)):
            np.testing.assert_allclose(out.transfer.sel(formulation=name).values[0, 0, 0, 0], expected[..., 0])
            np.testing.assert_allclose(out.kernel_mass.sel(formulation=name).values[0, 0, 0], mass)
        assert out.attrs["input_variable_names"] == "u, v"
        assert out.level.attrs["units"] == "Pa"


@pytest.mark.parametrize("options, message", [
    (["--boundary", "limited-area"], "global-sphere"),
    (["--vertical-velocity-type", "omega"], "pressure velocity"),
    (["--increment-position", "midpoint"], "midpoint increments"),
    (["--horizontal-only", "horizontal-derivatives"], "horizontal-derivative-only"),
])
def test_planned_options_fail_explicitly(tmp_path, options, message):
    args = _parser().parse_args(_arguments(tmp_path / "input.nc", tmp_path) + options)
    with pytest.raises(NotImplementedError, match=message):
        _check_supported(args)


@pytest.mark.parametrize("kernel", ["gaussian", "heat"])
@pytest.mark.parametrize("relationship", ["same", "matched"])
def test_spherical_harmonic_noncompact_kernel_uses_h_length_and_full_support(
    tmp_path, kernel, relationship,
):
    source = tmp_path / "input.nc"
    ds = _input(source)
    args = _arguments(source, tmp_path)
    args[args.index("--kernel") + 1] = kernel
    args[args.index("--support-radii")] = "--representative-lengths"
    args[args.index("--representative-lengths") + 1] = "40"
    args += ["--representative-factor", "2", "--kernel-relationship", relationship,
             "--compute-decomposition", "--output-dtype", "float64"]
    with pytest.warns(UserWarning):
        main(args)
    zero = np.zeros((3, 9, 16))
    expected = calculate_increment(
        np.deg2rad(ds.lat), np.deg2rad(ds.lon), [101., 102., 103.], [1., 2., 3.],
        None, None, zero, zero, ds.w.values[1, 1:4], 20 / (2 * 100), lmax=2,
        coordinate_type="height", fluid="boussinesq", atmosphere="shallow", shallow_radius=100.,
        kernel=kernel, kernel_relationship=relationship,
    )
    expected_les = calculate_les(
        np.deg2rad(ds.lat), np.deg2rad(ds.lon), [101., 102., 103.], [1., 2., 3.],
        None, None, zero, zero, ds.w.values[1, 1:4], 20 / (2 * 100), lmax=2,
        coordinate_type="height", fluid="boussinesq", atmosphere="shallow", shallow_radius=100.,
        kernel=kernel,
    )[0]
    with xr.open_dataset(tmp_path / "transfer.nc") as out:
        assert out.attrs["kernel"] == kernel
        assert out.attrs["scale_reference"] == "h"
        assert out.attrs["scale_input_type"] == "representative_length"
        np.testing.assert_array_equal(out.representative_length, [40.])
        np.testing.assert_array_equal(out.h_effective_radius, [20.])
        np.testing.assert_allclose(out.h_support_radius, [[np.pi * 100]])
        np.testing.assert_allclose(out.g_support_radius, [[np.pi * 100]])
        np.testing.assert_allclose(out.transfer.sel(formulation="increment").values[0, 0, 0],
                                   expected.transpose(2, 0, 1), rtol=0, atol=0)
        np.testing.assert_allclose(out.transfer.sel(formulation="les").values[0, 0, 0],
                                   expected_les.transpose(2, 0, 1), rtol=0, atol=0)


def test_noncompact_full_support_uses_each_deep_metric_radius(tmp_path):
    source = tmp_path / "input.nc"
    _input(source)
    args = _arguments(source, tmp_path)
    args[args.index("--kernel") + 1] = "heat"
    args[args.index("--support-radii")] = "--representative-lengths"
    args += ["--levels", "1", "3", "--atmosphere", "deep"]
    with pytest.warns(UserWarning):
        main(args)
    with xr.open_dataset(tmp_path / "transfer.nc") as out:
        np.testing.assert_allclose(out.h_support_radius[:, 0], np.pi * np.array([101., 103.]))
        np.testing.assert_allclose(out.g_support_radius[:, 0], np.pi * np.array([101., 103.]))


@pytest.mark.parametrize("kernel", ["gaussian", "heat"])
def test_spherical_harmonic_cli_uses_cutoff_for_both_formulations(tmp_path, kernel):
    source = tmp_path / "input.nc"
    ds = _input(source)
    args = _arguments(source, tmp_path)
    args[args.index("--kernel") + 1] = kernel
    args[args.index("--support-radii")] = "--representative-lengths"
    args[args.index("--representative-lengths") + 1] = "40"
    args += ["--kernel-cutoff-multiplier", "2", "--compute-decomposition", "--output-dtype", "float64"]
    with pytest.warns(UserWarning):
        main(args)
    zero = np.zeros((3, 9, 16))
    inputs = (np.deg2rad(ds.lat), np.deg2rad(ds.lon), [101., 102., 103.], [1., 2., 3.],
              None, None, zero, zero, ds.w.values[1, 1:4], 0.2)
    options = dict(lmax=2, coordinate_type="height", fluid="boussinesq", atmosphere="shallow",
                   shallow_radius=100., kernel=kernel, cutoff_multiplier=2.)
    expected = np.stack((calculate_increment(*inputs, **options), calculate_les(*inputs, **options)[0]))
    with xr.open_dataset(tmp_path / "transfer.nc") as out:
        assert out.attrs["kernel_support"] == "cutoff"
        assert out.attrs["kernel_cutoff_multiplier"] == 2.
        np.testing.assert_allclose(out.h_support_radius, [[80.]])
        np.testing.assert_allclose(out.g_support_radius, [[160.]])
        np.testing.assert_allclose(out.transfer.values[0, 0, 0], np.moveaxis(expected, -1, 1),
                                   rtol=0, atol=0)


@pytest.mark.parametrize("options, message", [
    (["--kernel", "gaussian"], "representative lengths"),
    (["--kernel", "heat", "--representative-lengths", "40", "--scale-reference", "g"], "H"),
])
def test_noncompact_kernel_rejects_ambiguous_scales(tmp_path, options, message):
    argv = _arguments(tmp_path / "input.nc", tmp_path)
    if "--representative-lengths" in options:
        index = argv.index("--support-radii")
        del argv[index:index + 2]
    args = _parse_arguments(argv + options)
    with pytest.raises(ValueError, match=message):
        _check_supported(args)


def _config(path, output):
    return f"""
config_version = 1
input = {json.dumps(str(path))}
output_dir = {json.dumps(str(output))}
geometry = "spherical"
fluid = "boussinesq"
vertical_coordinate_type = "z"
vertical_coordinate = "z"
vertical_velocity_type = "w"
x_coordinate = "lat"
y_coordinate = "lon"
levels = [2]
times = [1]
transfer_type = "both"
kernel = "mollifier"
support_radii = [80]
base_radius = 100
lmax = 2
compute_decomposition = true
"""


@pytest.mark.parametrize("source", ["cli", "toml"])
def test_kernel_choice_is_required(source, tmp_path, capsys):
    if source == "cli":
        args = [value for value in _arguments(tmp_path / "input.nc", tmp_path)
                if value not in ("--kernel", "mollifier")]
    else:
        config = tmp_path / "run.toml"
        config.write_text(_config(tmp_path / "input.nc", tmp_path).replace('kernel = "mollifier"\n', ""))
        args = ["--config", str(config)]
    with pytest.raises(SystemExit):
        _parse_arguments(args)
    assert "--kernel" in capsys.readouterr().err


def test_cli_kernel_can_complete_or_override_toml_configuration(tmp_path):
    config = tmp_path / "run.toml"
    contents = _config(tmp_path / "input.nc", tmp_path)
    config.write_text(contents.replace('kernel = "mollifier"\n', ""))
    assert _parse_arguments(["--config", str(config), "--kernel", "gaussian"]).kernel == "gaussian"
    config.write_text(contents.replace('kernel = "mollifier"', 'kernel = "heat"'))
    assert _parse_arguments(["--config", str(config), "--kernel", "mollifier"]).kernel == "mollifier"


def test_toml_config_runs_full_sphere_heat_kernel(tmp_path):
    source, config = tmp_path / "input.nc", tmp_path / "run.toml"
    _input(source)
    contents = (_config(source, tmp_path).replace('kernel = "mollifier"', 'kernel = "heat"')
                .replace("support_radii = [80]", "representative_lengths = [40]"))
    config.write_text(contents)
    with pytest.warns(UserWarning):
        main(["--config", str(config)])
    with xr.open_dataset(tmp_path / "transfer.nc") as out:
        assert out.attrs["kernel"] == "heat"
        assert out.attrs["scale_reference"] == "h"
        np.testing.assert_array_equal(out.h_effective_radius, [40.])
        assert np.isfinite(out.transfer).all()


@pytest.mark.parametrize("backend", ["fft", "pairwise"])
def test_noncompact_spatial_cli_requires_support_choice(tmp_path, backend):
    argv = _arguments(tmp_path / "input.nc", tmp_path)
    for option in ("--support-radii", "--lmax"):
        index = argv.index(option)
        del argv[index:index + 2]
    argv += ["--kernel", "heat", "--representative-lengths", "40", "--backend", backend]
    with pytest.raises(ValueError, match="support"):
        main(argv + ["--validate-config"])
    main(argv + ["--kernel-full-support", "--validate-config"])
    main(argv + ["--kernel-cutoff-multiplier", "2", "--validate-config"])
    with pytest.raises(ValueError, match="support"):
        main(argv + ["--kernel-full-support", "--kernel-cutoff-multiplier", "2", "--validate-config"])
    with pytest.raises(ValueError, match="cutoff"):
        main(argv + ["--kernel-cutoff-multiplier", "0", "--validate-config"])


@pytest.mark.parametrize("backend,kernel,relationship,cutoff", [
    ("fft", "gaussian", "same", 2.),
    ("fft", "gaussian", "matched", 2.),
    ("pairwise", "heat", "matched", None),
])
def test_noncompact_spatial_cli_records_support(tmp_path, backend, kernel, relationship, cutoff):
    source = tmp_path / "input.nc"
    ds = _input(source)
    argv = _arguments(source, tmp_path)
    for option in ("--support-radii", "--lmax"):
        index = argv.index(option)
        del argv[index:index + 2]
    argv[argv.index("--kernel") + 1] = kernel
    argv += ["--representative-lengths", "40", "--backend", backend,
             "--kernel-relationship", relationship, "--quadrature-tolerance", "10",
             "--compute-decomposition", "--output-dtype", "float64"]
    argv += (["--kernel-full-support"] if cutoff is None
             else ["--kernel-cutoff-multiplier", str(cutoff)])
    with pytest.warns(UserWarning):
        main(argv)
    latitude, longitude = np.deg2rad(ds.lat.values), np.deg2rad(ds.lon.values)
    fields = [ds[name].values[1, 1:4] for name in ("u", "v", "w")]
    inputs = (latitude, longitude, [101., 102., 103.], [1., 2., 3.], None, 9.81, *fields, 0.2)
    options = dict(coordinate_type="height", fluid="boussinesq", atmosphere="shallow",
                   shallow_radius=100., quadrature_tolerance=10., kernel=kernel,
                   cutoff_multiplier=cutoff, full_support=cutoff is None)
    if backend == "fft":
        from lossett.calc.spherical_fft_increment_filter import calculate_increment as fft_increment
        from lossett.calc.spherical_fft_les_filter import calculate_les as fft_les
        expected = np.stack((fft_increment(*inputs, kernel_relationship=relationship, **options)[0],
                             fft_les(*inputs, **options)[0]))
    else:
        from lossett.calc.spherical_pairwise_filter import PairwiseMap
        expected = PairwiseMap(*inputs, kernel_relationship=relationship, **options).calculate(
            ("increment", "les"), decomposition=True,
        )[0]
    h_support = np.pi * 100 if cutoff is None else min(40 * cutoff, np.pi * 100)
    g_support = min(h_support * (2 if relationship == "matched" else 1), np.pi * 100)
    with xr.open_dataset(tmp_path / "transfer.nc") as out:
        assert out.attrs["kernel"] == kernel
        assert out.attrs["backend"] == backend
        assert out.attrs["kernel_support"] == ("full" if cutoff is None else "cutoff")
        if cutoff is not None:
            assert out.attrs["kernel_cutoff_multiplier"] == cutoff
            assert "cutoff" in out.h_support_radius.attrs["description"].lower()
        np.testing.assert_allclose(out.h_effective_radius, [40.])
        np.testing.assert_allclose(out.h_support_radius, [[h_support]])
        np.testing.assert_allclose(out.g_support_radius, [[g_support]])
        np.testing.assert_allclose(out.transfer.values[0, 0, 0], np.moveaxis(expected, -1, 1),
                                   rtol=2e-12, atol=2e-13)


def test_cli_support_choice_overrides_toml_alternative(tmp_path):
    config = tmp_path / "run.toml"
    contents = (_config(tmp_path / "input.nc", tmp_path).replace('kernel = "mollifier"', 'kernel = "heat"')
                .replace("support_radii = [80]", "representative_lengths = [40]")
                .replace("lmax = 2", 'backend = "fft"'))
    config.write_text(contents + "\nkernel_full_support = true\n")
    args = _parse_arguments(["--config", str(config), "--kernel-cutoff-multiplier", "2"])
    assert args.kernel_cutoff_multiplier == 2 and not args.kernel_full_support
    _check_supported(args)
    config.write_text(contents + "\nkernel_cutoff_multiplier = 2\n")
    args = _parse_arguments(["--config", str(config), "--kernel-full-support"])
    assert args.kernel_full_support and args.kernel_cutoff_multiplier is None
    _check_supported(args)
    args = _parse_arguments(["--config", str(config), "--no-kernel-full-support"])
    assert not args.kernel_full_support and args.kernel_cutoff_multiplier == 2
    _check_supported(args)


def test_toml_configuration_cli_overrides_and_resolved_metadata(tmp_path):
    source, config = tmp_path / "input.nc", tmp_path / "run.toml"
    _input(source)
    config.write_text(_config(source, tmp_path))
    with pytest.warns(UserWarning, match="support diameter"):
        main(["--config", str(config), "--no-compute-decomposition", "--output-dtype", "float64",
              "--representative-lengths", "40", "--representative-factor", "0.5"])
    with xr.open_dataset(tmp_path / "transfer.nc") as out:
        assert out.transfer.dtype == np.dtype("float64")
        assert out.component.values.tolist() == ["total"]
        np.testing.assert_array_equal(out.g_support_radius, [80.])
        resolved = json.loads(out.attrs["resolved_config"])
        assert resolved["compute_decomposition"] is False
        assert resolved["output_dtype"] == "float64"
        assert resolved["support_radii"] is None
        assert resolved["representative_lengths"] == [40.]
        assert resolved["backend"] == "harmonic"
        assert resolved["boundary"] == "global-sphere"
        assert resolved["scale_reference"] == "g"
        assert resolved["vertical_unit"] == "m"
        assert resolved["resolved_time_indices"] == [1]
        assert resolved["resolved_stencil_coordinates"] == [[1., 2., 3.]]
        assert resolved["resolved_stencil_coordinate_unit"] == "m"
        assert resolved["config"] == str(config)


def test_toml_configuration_without_overrides(tmp_path):
    source, config = tmp_path / "input.nc", tmp_path / "run.toml"
    _input(source)
    config.write_text(_config(source, tmp_path))
    with pytest.warns(UserWarning, match="support diameter"):
        main(["--config", str(config)])
    with xr.open_dataset(tmp_path / "transfer.nc") as out:
        assert out.component.size == 5
        resolved = json.loads(out.attrs["resolved_config"])
        assert resolved["compute_decomposition"] is True
        assert resolved["output_dtype"] == "float32"


def test_toml_static_validation_and_density_override(tmp_path, capsys):
    config = tmp_path / "run.toml"
    config.write_text(_config(tmp_path / "missing.nc", tmp_path) + "\nreference_density = [1.0]\n")
    main(["--config", str(config), "--density-variable", "rho", "--validate-config"])
    assert "input, grid and output paths were not checked" in capsys.readouterr().out
    assert not (tmp_path / "transfer.nc").exists()
    args = _parse_arguments(["--config", str(config), "--density-variable", "rho"])
    assert args.reference_density is None
    assert args.density_variable == "rho"
    assert args.atmosphere == "shallow"


@pytest.mark.parametrize("options, message", [
    (["--fluid", "anelastic"], "reference density is required"),
    (["--vertical-coordinate-type", "p", "--reference-density", "1"], "reference-pressure"),
    (["--reference-pressure", "1000"], "apply only to pressure"),
    (["--lmax", "1"], "lmax must be at least 2"),
    (["--levels", "2", "2"], "distinct finite values"),
])
def test_static_validation_rejects_invalid_effective_options(tmp_path, options, message):
    config = tmp_path / "run.toml"
    config.write_text(_config(tmp_path / "missing.nc", tmp_path))
    with pytest.raises(ValueError, match=message):
        main(["--config", str(config), "--validate-config", *options])


def test_toml_boolean_and_cli_values_override_each_other(tmp_path):
    config = tmp_path / "run.toml"
    contents = _config(tmp_path / "input.nc", tmp_path).replace(
        "compute_decomposition = true", "compute_decomposition = false"
    )
    config.write_text(contents)
    args = _parse_arguments(["--config", str(config), "--compute-decomposition", "--threads", "3"])
    assert args.compute_decomposition is True
    assert args.threads == 3


def test_toml_string_starting_with_dash_and_help_with_missing_config(tmp_path, capsys):
    config = tmp_path / "run.toml"
    config.write_text(_config(tmp_path / "input.nc", tmp_path) + '\nprefilter_history = "--custom-filter"\n')
    args = _parse_arguments(["--config", str(config)])
    assert args.prefilter_history == "--custom-filter"
    with pytest.raises(SystemExit) as result:
        _parse_arguments(["--config", str(tmp_path / "missing.toml"), "--help"])
    assert result.value.code == 0
    assert "--config" in capsys.readouterr().out


@pytest.mark.parametrize("extra, message", [
    ("unknown_option = 1", "unknown configuration keys"),
    ("threads = true", "invalid value type"),
    ('output_dtype = "float16"', "invalid value"),
    ('times = [2020-01-01T01:00:00Z]', "invalid value type"),
    ("[nested]\nthreads = 2", "unknown configuration keys"),
    ("config_version = 2", "config_version must be"),
])
def test_toml_rejects_invalid_configuration(tmp_path, extra, message, capsys):
    config = tmp_path / "run.toml"
    contents = _config(tmp_path / "input.nc", tmp_path)
    if extra.startswith("times ="):
        contents = contents.replace("times = [1]", extra)
    elif extra.startswith("config_version ="):
        contents = contents.replace("config_version = 1", extra)
    else:
        contents += "\n" + extra + "\n"
    config.write_text(contents)
    with pytest.raises(SystemExit):
        _parse_arguments(["--config", str(config)])
    assert message in capsys.readouterr().err

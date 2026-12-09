import json

import numpy as np
import pytest
import xarray as xr

from lossett.calc.cartesian_filter import increment_moments, matched_kernel, mollifier_kernel, noncompact_kernel
from lossett.cli import main


def _input(path):
    x, y = np.meshgrid(np.arange(16.), np.arange(18.), indexing="ij")
    a, b = 2 * np.pi * x / 16, 2 * np.pi * y / 18
    velocity = np.stack((np.sin(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a) + np.cos(b)), axis=-1)
    vertical = np.stack((0.2 * np.cos(a), 0.1 * np.sin(b), 0.3 * np.sin(a + b)), axis=-1)
    gradient = np.empty(velocity.shape + (3,))
    gradient[..., 0] = np.stack((np.cos(a) * np.cos(b), -np.sin(a) * np.sin(b), np.cos(a)), axis=-1) * (2 * np.pi / 16)
    gradient[..., 1] = np.stack((-np.sin(a) * np.sin(b), np.cos(a) * np.cos(b), -np.sin(b)), axis=-1) * (2 * np.pi / 18)
    gradient[..., 2] = vertical
    fields = np.stack([velocity + z * vertical for z in (-1., 0., 1.)])
    ds = xr.Dataset(
        {name: (("time", "height", "grid_x", "grid_y"), fields[None, ..., i])
         for i, name in enumerate(("u", "v", "w"))},
        coords={"time": np.array(["2020-01-01"], dtype="datetime64[ns]"),
                "height": [-1., 0., 1.], "grid_x": np.arange(16.), "grid_y": np.arange(18.)},
        attrs={"history": "collocated", "prefilter_history": "band-limited"},
    )
    for name in ("height", "grid_x", "grid_y"):
        ds[name].attrs["units"] = "m"
    ds.to_netcdf(path)
    return velocity, gradient


def _args(source, output):
    return [
        "--input", str(source), "--output-dir", str(output), "--geometry", "cartesian",
        "--fluid", "boussinesq", "--vertical-coordinate-type", "z", "--vertical-coordinate", "height",
        "--levels", "0", "--vertical-velocity-type", "w", "--times", "0",
        "--x-coordinate", "grid_x", "--y-coordinate", "grid_y", "--transfer-type", "both",
        "--kernel", "mollifier", "--support-radii", "4", "--compute-decomposition", "--output-dtype", "float64",
    ]


def test_cartesian_cli_warns_about_vertical_resolution(tmp_path):
    source = tmp_path / "input.nc"
    _input(source)
    with pytest.warns(UserWarning) as recorded:
        main(_args(source, tmp_path))
    messages = [str(warning.message) for warning in recorded]
    assert sum("vertical derivatives use a three-point stencil" in message for message in messages) == 1
    assert any("interpolation cannot recover" in message.lower() for message in messages)


@pytest.mark.parametrize("fluid", ["boussinesq", "anelastic"])
@pytest.mark.parametrize("output_format", ["netcdf", "zarr"])
def test_cartesian_cli_matches_direct_periodic_sums(tmp_path, fluid, output_format):
    source = tmp_path / "input.nc"
    velocity, gradient = _input(source)
    rho = np.exp(np.array([0.2, 0., -0.2]))
    args = _args(source, tmp_path) + [
        "--fluid", fluid, "--output-format", output_format, "--subdomain", "1", "12", "2", "16",
    ]
    if fluid == "anelastic":
        args += ["--reference-density", *(str(value) for value in rho)]
    with pytest.warns(UserWarning, match="support diameter"):
        main(args)
    path = tmp_path / ("transfer.nc" if output_format == "netcdf" else "transfer.zarr")
    output = xr.open_dataset(path) if output_format == "netcdf" else xr.open_zarr(path)
    with output as out:
        assert out.attrs["geometry"] == "cartesian"
        assert out.attrs["backend"] == "fft"
        assert out.attrs["prefilter_history"] == "band-limited"
        assert out.x.size == 12 and out.y.size == 15
        assert json.loads(out.attrs["resolved_config"])["boundary"] == "periodic"
        np.testing.assert_array_equal(out.g_support_radius, [4.])
        np.testing.assert_array_equal(out.h_support_radius, [2.])
        h_kernel = mollifier_kernel((16, 18), (1., 1.), 2.)
        g_kernel = matched_kernel(h_kernel)
        names = ["horizontal_isotropic", "horizontal_deviatoric", "vertical_normal", "mixed"]
        for origin in ((1, 2), (12, 16)):
            inc = increment_moments(velocity, gradient, origin, g_kernel,
                                    density_log_gradient=-0.2 if fluid == "anelastic" else 0.,
                                    decomposition=True)
            shifted_u = np.roll(velocity, (-origin[0], -origin[1]), axis=(0, 1))
            shifted_grad = np.roll(gradient, (-origin[0], -origin[1]), axis=(0, 1))
            mean = np.einsum("xy,xyi->i", h_kernel, shifted_u)
            stress = np.einsum("xy,xyi,xyj->ij", h_kernel, shifted_u, shifted_u) - np.outer(mean, mean)
            grad_mean = np.einsum("xy,xyij->ij", h_kernel, shifted_grad)
            expected_inc = [inc["transfer"], *(inc["decomposition"][name] for name in names)]
            actual = out.transfer.sel(x=origin[0], y=origin[1]).values[0, 0, 0]
            np.testing.assert_allclose(actual[0], expected_inc, rtol=0, atol=2e-15)
            np.testing.assert_allclose(actual[1, 0], -np.sum(stress * grad_mean), rtol=0, atol=2e-15)
            np.testing.assert_allclose(actual[:, 0], actual[:, 1:].sum(axis=-1), atol=2e-15)


@pytest.mark.parametrize("kernel", ["gaussian", "heat"])
@pytest.mark.parametrize("relationship", ["same", "matched"])
@pytest.mark.parametrize("cutoff", [None, 1.])
def test_cartesian_noncompact_cli_matches_periodic_sums(tmp_path, kernel, relationship, cutoff):
    source = tmp_path / "input.nc"
    velocity, gradient = _input(source)
    args = _args(source, tmp_path)
    args[args.index("--kernel") + 1] = kernel
    args[args.index("--support-radii")] = "--representative-lengths"
    args[args.index("--representative-lengths") + 1] = "6"
    args += ["--representative-factor", "2", "--kernel-relationship", relationship]
    if cutoff is not None:
        args += ["--kernel-cutoff-multiplier", str(cutoff)]
    with pytest.warns(UserWarning):
        main(args)
    h_kernel = noncompact_kernel((16, 18), (1., 1.), 3., kernel=kernel, cutoff_multiplier=cutoff)
    g_kernel = matched_kernel(h_kernel) if relationship == "matched" else h_kernel
    origin = (3, 5)
    inc = increment_moments(velocity, gradient, origin, g_kernel, density_log_gradient=0.)
    shifted_u = np.roll(velocity, (-origin[0], -origin[1]), axis=(0, 1))
    shifted_grad = np.roll(gradient, (-origin[0], -origin[1]), axis=(0, 1))
    mean = np.einsum("xy,xyi->i", h_kernel, shifted_u)
    stress = np.einsum("xy,xyi,xyj->ij", h_kernel, shifted_u, shifted_u) - np.outer(mean, mean)
    grad_mean = np.einsum("xy,xyij->ij", h_kernel, shifted_grad)
    with xr.open_dataset(tmp_path / "transfer.nc") as out:
        assert out.attrs["kernel"] == kernel
        assert out.attrs["scale_reference"] == "h"
        np.testing.assert_array_equal(out.h_effective_radius, [3.])
        np.testing.assert_array_equal(out.representative_length, [6.])
        h_support = np.hypot(8., 9.) if cutoff is None else min(3 * cutoff, np.hypot(8., 9.))
        g_support = min(h_support * (2 if relationship == "matched" else 1), np.hypot(8., 9.))
        np.testing.assert_allclose(out.h_support_radius, [h_support])
        np.testing.assert_allclose(out.g_support_radius, [g_support])
        assert out.attrs["kernel_support"] == ("full" if cutoff is None else "cutoff")
        actual = out.transfer.sel(x=origin[0], y=origin[1]).values[0, 0, 0, :, 0]
        np.testing.assert_allclose(actual, [inc["transfer"], -np.sum(stress * grad_mean)], atol=2e-15)


@pytest.mark.parametrize("options, message", [
    (["--boundary", "global-sphere"], "periodic boundaries"),
    (["--backend", "harmonic"], "only the FFT backend"),
    (["--vertical-coordinate-type", "theta"], "height or pressure coordinates"),
    (["--atmosphere", "deep"], "not applicable"),
    (["--lmax", "3"], "not supported"),
])
def test_cartesian_unsupported_options_are_rejected(tmp_path, options, message):
    with pytest.raises((ValueError, NotImplementedError), match=message):
        main(_args(tmp_path / "missing.nc", tmp_path) + options + ["--validate-config"])


def test_cartesian_rejects_nonuniform_grid_and_wrapped_support(tmp_path):
    source = tmp_path / "input.nc"
    _input(source)
    with pytest.raises(ValueError, match="half each periodic domain"):
        main(_args(source, tmp_path) + ["--support-radii", "8"])
    with xr.open_dataset(source) as opened:
        ds = opened.load()
    ds = ds.assign_coords(grid_x=np.arange(16.) ** 2)
    ds.to_netcdf(source, mode="w")
    with pytest.raises(ValueError, match="uniformly spaced"):
        main(_args(source, tmp_path))


def test_cartesian_les_defaults_and_representative_lengths(tmp_path):
    source = tmp_path / "input.nc"
    _input(source)
    with xr.open_dataset(source) as opened:
        ds = opened.load().rename({"grid_x": "x", "grid_y": "y"})
    ds.to_netcdf(source, mode="w")
    args = _args(source, tmp_path)
    for option in ("--x-coordinate", "--y-coordinate"):
        index = args.index(option)
        del args[index:index + 2]
    args[args.index("--transfer-type") + 1] = "les"
    args[args.index("--support-radii")] = "--representative-lengths"
    args.remove("--compute-decomposition")
    with pytest.warns(UserWarning, match="support diameter"):
        main(args + ["--representative-factor", "2"])
    with xr.open_dataset(tmp_path / "transfer.nc") as out:
        assert out.formulation.values.tolist() == ["les"]
        assert out.component.values.tolist() == ["total"]
        assert out.attrs["scale_reference"] == "h"
        np.testing.assert_array_equal(out.h_support_radius, [2.])
        np.testing.assert_array_equal(out.g_support_radius, [4.])
        np.testing.assert_array_equal(out.representative_length, [4.])


@pytest.mark.parametrize("scale_reference", ["g", "h"])
def test_cartesian_same_kernel_uses_requested_radius_for_both_transfers(tmp_path, scale_reference):
    source = tmp_path / "input.nc"
    velocity, gradient = _input(source)
    args = _args(source, tmp_path) + [
        "--support-radii", "5", "--kernel-relationship", "same", "--scale-reference", scale_reference,
    ]
    with pytest.raises(ValueError, match="half each periodic domain"):
        main(args + ["--support-radii", "8"])
    main(args)
    kernel = mollifier_kernel((16, 18), (1., 1.), 5.)
    origin = (3, 5)
    inc = increment_moments(velocity, gradient, origin, kernel, density_log_gradient=0.)
    shifted_u = np.roll(velocity, (-origin[0], -origin[1]), axis=(0, 1))
    shifted_grad = np.roll(gradient, (-origin[0], -origin[1]), axis=(0, 1))
    mean = np.einsum("xy,xyi->i", kernel, shifted_u)
    stress = np.einsum("xy,xyi,xyj->ij", kernel, shifted_u, shifted_u) - np.outer(mean, mean)
    grad_mean = np.einsum("xy,xyij->ij", kernel, shifted_grad)
    with xr.open_dataset(tmp_path / "transfer.nc") as out:
        np.testing.assert_array_equal(out.g_support_radius, [5.])
        np.testing.assert_array_equal(out.h_support_radius, [5.])
        assert out.attrs["kernel_relationship"] == "same"
        actual = out.transfer.sel(x=origin[0], y=origin[1]).values[0, 0, 0, :, 0]
        np.testing.assert_allclose(actual, [inc["transfer"], -np.sum(stress * grad_mean)], atol=2e-15)


@pytest.mark.parametrize("fluid", ["boussinesq", "anelastic"])
def test_cartesian_horizontal_velocity_mode_matches_explicit_zero_w(tmp_path, fluid):
    source = tmp_path / "source.nc"
    _input(source)
    with xr.open_dataset(source) as opened:
        ds = opened.load()
    no_w, zero_w = tmp_path / "no_w.nc", tmp_path / "zero_w.nc"
    ds.drop_vars("w").to_netcdf(no_w)
    ds.assign(w=xr.zeros_like(ds.w)).to_netcdf(zero_w)
    mode_dir, reference_dir = tmp_path / "mode", tmp_path / "reference"
    mode_dir.mkdir()
    reference_dir.mkdir()
    common = ["--fluid", fluid]
    if fluid == "anelastic":
        common += ["--reference-density", "1.2", "1", "0.8"]
    with pytest.warns(UserWarning, match="support diameter"):
        main(_args(no_w, mode_dir) + common + ["--horizontal-only", "horizontal-velocity"])
    with pytest.warns(UserWarning, match="support diameter"):
        main(_args(zero_w, reference_dir) + common)
    with xr.open_dataset(mode_dir / "transfer.nc") as actual, \
            xr.open_dataset(reference_dir / "transfer.nc") as expected:
        np.testing.assert_allclose(actual.transfer, expected.transfer, rtol=0, atol=1e-14)
        assert np.max(np.abs(actual.transfer.sel(component="total"))) > 1e-8
        assert actual.attrs["horizontal_only"] == "horizontal-velocity"
        assert actual.attrs["input_variable_names"] == "u, v"


@pytest.mark.parametrize("fluid", ["boussinesq", "anelastic"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("unit", ["Pa", "hPa"])
def test_cartesian_pressure_coordinate_chain_rule(tmp_path, fluid, reverse, unit):
    height_path, pressure_path = tmp_path / "height.nc", tmp_path / "pressure.nc"
    _input(height_path)
    with xr.open_dataset(height_path) as opened:
        pressure = opened.load().assign_coords(height=[1001., 1000., 999.]).rename({"height": "pressure"})
    if unit == "Pa":
        pressure = pressure.assign_coords(pressure=pressure.pressure * 100)
    pressure.pressure.attrs["units"] = unit
    if reverse:
        pressure = pressure.isel(pressure=slice(None, None, -1))
    pressure.to_netcdf(pressure_path)
    height_dir, pressure_dir = tmp_path / "height", tmp_path / "pressure"
    height_dir.mkdir()
    pressure_dir.mkdir()
    rho = np.array([10., 10., 10.]) if fluid == "boussinesq" else 10 * np.exp([0.2, 0., -0.2])
    common = ["--fluid", fluid, "--gravity", "10"]
    height_args = _args(height_path, height_dir) + common + ["--reference-density", *(str(r) for r in rho)]
    pressure_rho = rho[::-1] if reverse else rho
    pressure_args = _args(pressure_path, pressure_dir) + common + [
        "--vertical-coordinate-type", "p", "--vertical-coordinate", "pressure",
        "--levels", "100000" if unit == "Pa" else "1000",
        "--reference-density", *(str(r) for r in pressure_rho),
    ]
    with pytest.warns(UserWarning, match="support diameter"):
        main(height_args)
    with pytest.warns(UserWarning, match="support diameter"):
        main(pressure_args)
    with xr.open_dataset(height_dir / "transfer.nc") as height, xr.open_dataset(pressure_dir / "transfer.nc") as pres:
        np.testing.assert_allclose(pres.transfer, height.transfer, rtol=0, atol=3e-15)
        assert pres.level.attrs["units"] == "Pa"
        resolved = json.loads(pres.attrs["resolved_config"])
        assert resolved["vertical_unit"] == unit
        assert resolved["resolved_stencil_coordinate_unit"] == "Pa"


def test_cartesian_pressure_requires_density_and_rejects_nonpositive_pressure(tmp_path):
    source = tmp_path / "pressure.nc"
    _input(source)
    args = _args(source, tmp_path) + ["--vertical-coordinate-type", "p"]
    with pytest.raises(ValueError, match="reference density is required"):
        main(args + ["--validate-config"])
    with pytest.raises(ValueError, match="only to spherical"):
        main(args + ["--reference-density", "10", "--reference-radius", "100",
                     "--validate-config"])
    with xr.open_dataset(source) as opened:
        ds = opened.load().assign_coords(height=[-1., 0., 1.])
    ds.height.attrs["units"] = "Pa"
    ds.to_netcdf(source, mode="w")
    with pytest.raises(ValueError, match="pressure coordinate values must be positive"):
        main(args + ["--reference-density", "10"])

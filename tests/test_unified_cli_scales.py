import numpy as np
import pytest
import xarray as xr

from lossett.cli import main
from lossett.calc.harmonic_increment_filter import calculate_increment
from lossett.calc.harmonic_les_filter import calculate_les
from tests.test_unified_cli import _arguments, _input


@pytest.mark.parametrize("scale_reference, expected_g, expected_h", [
    (None, 160., 80.),
    ("g", 80., 40.),
])
def test_les_support_reference_and_zarr_output(tmp_path, scale_reference, expected_g, expected_h):
    source = tmp_path / "input.nc"
    _input(source)
    args = _arguments(source, tmp_path)
    args[args.index("--transfer-type") + 1] = "les"
    args += ["--output-format", "zarr"]
    if scale_reference is not None:
        args += ["--scale-reference", scale_reference]
    with pytest.warns(UserWarning, match="support diameter"):
        main(args)
    with xr.open_zarr(tmp_path / "transfer.zarr") as out:
        assert out.formulation.values.tolist() == ["les"]
        assert out.component.values.tolist() == ["total"]
        assert out.attrs["scale_reference"] == (scale_reference or "h")
        np.testing.assert_allclose(out.g_support_radius, [expected_g])
        np.testing.assert_allclose(out.h_support_radius, [expected_h])
        assert np.isfinite(out.transfer).all()


@pytest.mark.parametrize("scale_reference", ["g", "h"])
@pytest.mark.parametrize("atmosphere", ["shallow", "deep"])
def test_spherical_same_kernel_uses_h_support_for_increment_and_les(tmp_path, scale_reference, atmosphere):
    source = tmp_path / "input.nc"
    ds = _input(source)
    args = _arguments(source, tmp_path) + [
        "--kernel-relationship", "same", "--scale-reference", scale_reference,
        "--atmosphere", atmosphere, "--compute-decomposition", "--output-dtype", "float64",
    ]
    with pytest.warns(UserWarning, match="support diameter"):
        main(args)
    radius = 100. if atmosphere == "shallow" else 102.
    zero = np.zeros((3, 9, 16))
    expected = calculate_increment(
        np.deg2rad(ds.lat), np.deg2rad(ds.lon), [101., 102., 103.], [1., 2., 3.],
        None, None, zero, zero, ds.w.values[1, 1:4], 80 / (2 * radius), lmax=2,
        coordinate_type="height", fluid="boussinesq", atmosphere=atmosphere,
        shallow_radius=100. if atmosphere == "shallow" else None, kernel_relationship="same",
    )
    expected_les = calculate_les(
        np.deg2rad(ds.lat), np.deg2rad(ds.lon), [101., 102., 103.], [1., 2., 3.],
        None, None, zero, zero, ds.w.values[1, 1:4], 80 / (2 * radius), lmax=2,
        coordinate_type="height", fluid="boussinesq", atmosphere=atmosphere,
        shallow_radius=100. if atmosphere == "shallow" else None,
    )[0]
    with xr.open_dataset(tmp_path / "transfer.nc") as out:
        np.testing.assert_array_equal(out.g_support_radius, [80.])
        np.testing.assert_array_equal(out.h_support_radius, [80.])
        assert out.attrs["kernel_relationship"] == "same"
        np.testing.assert_allclose(out.transfer.sel(formulation="increment").values[0, 0, 0],
                                   expected.transpose(2, 0, 1), rtol=0, atol=0)
        np.testing.assert_allclose(out.transfer.sel(formulation="les").values[0, 0, 0],
                                   expected_les.transpose(2, 0, 1), rtol=0, atol=0)


def test_spherical_same_kernel_checks_its_actual_support(tmp_path):
    source = tmp_path / "input.nc"
    _input(source)
    args = _arguments(source, tmp_path) + ["--kernel-relationship", "same"]
    with pytest.raises(ValueError, match="half the sphere circumference"):
        main(args + ["--support-radii", "315"])
    main(args + ["--support-radii", "300"])
    with xr.open_dataset(tmp_path / "transfer.nc") as out:
        np.testing.assert_array_equal(out.g_support_radius, [300.])
        np.testing.assert_array_equal(out.h_support_radius, [300.])

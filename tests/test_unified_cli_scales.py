import numpy as np
import pytest
import xarray as xr

from lossett.cli import main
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

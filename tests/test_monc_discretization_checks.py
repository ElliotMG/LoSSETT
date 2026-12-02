import numpy as np
import pytest
import xarray as xr

from experiments.cartesian.monc_discretization_checks import (
    _time_dimension, collocate, evaluate, load_monc, remove_nyquist, resize_horizontal, shift_face_to_center,
    vertical_derivative,
)
from experiments.cartesian.monc_vertical_reconstruction import (
    reconstruct_quadratic, reconstructed_flux_checks, transfer_comparison,
)
from experiments.cartesian.monc_transport_decomposition import decompose, held_out_predictions
from lossett.calc.cartesian_filter import matched_kernel, mollifier_kernel


def test_time_dimension_supports_different_diagnostic_cadences():
    dataset = xr.Dataset(
        {"u": (("time_series_600_600", "x", "y", "zn"), np.zeros((1, 2, 2, 2))),
         "rho": (("time_series_10_60", "z"), np.ones((2, 2)))},
        coords={"time_series_600_600": [21600.], "time_series_10_60": [21594., 21600.]},
    )
    assert _time_dimension(dataset, "u", ("x", "y", "zn")) == "time_series_600_600"
    assert _time_dimension(dataset, "rho", ("z",)) == "time_series_10_60"
    with pytest.raises(ValueError, match="one time dimension"):
        _time_dimension(dataset, "u", ("x", "y"))


def test_load_monc_handles_different_time_dimensions_and_single_precision(tmp_path):
    z = np.arange(9, dtype=float)
    zn = z - 0.5
    velocity = np.zeros((1, 4, 4, 9), dtype=np.float32)
    data = xr.Dataset(
        {"u": (("t_600", "x", "y", "zn"), velocity + 1),
         "v": (("t_600", "x", "y", "zn"), velocity + 2),
         "w": (("t_600", "x", "y", "z"), velocity),
         "options_database": (("option", "kvp"), np.array(
             [[b"dxx", b"2"], [b"dyy", b"3"]], dtype="S3"))},
        coords={"t_600": [21600.], "z": z, "zn": zn},
    )
    reference = xr.Dataset(
        {"rho": (("t_ref", "z"), np.ones((2, 9))),
         "rhon": (("t_ref", "zn"), np.ones((2, 9)))},
        coords={"t_ref": [21594., 21600.], "z": z, "zn": zn},
    )
    data_path, reference_path = tmp_path / "velocity.nc", tmp_path / "reference.nc"
    data.to_netcdf(data_path)
    reference.to_netcdf(reference_path)
    u, v, w, rho, heights, spacing, native = load_monc(data_path, reference_path, 21600., 3.5)
    assert u.dtype == v.dtype == w.dtype == np.dtype(float)
    assert spacing == (2., 3.)
    np.testing.assert_array_equal(heights, zn[1:8])
    np.testing.assert_allclose(native, 0)
    np.testing.assert_allclose(rho, 1)


def test_fourier_face_shift_and_common_nyquist_policy():
    n = 16
    phase = 2 * np.pi * np.arange(n) / n
    u = np.broadcast_to(np.cos(3 * (phase[:, None] + np.pi / n)), (n, n))
    v = np.broadcast_to(np.sin(2 * (phase[None, :] + np.pi / n)), (n, n))
    expected_u = np.broadcast_to(np.cos(3 * phase[:, None]), (n, n))
    expected_v = np.broadcast_to(np.sin(2 * phase[None, :]), (n, n))
    result = collocate(u, v, np.zeros_like(u), "fourier")
    np.testing.assert_allclose(result[..., 0], expected_u, atol=2e-15)
    np.testing.assert_allclose(result[..., 1], expected_v, atol=2e-15)
    nyquist = np.broadcast_to((-1.) ** np.arange(n)[:, None], (n, n))
    np.testing.assert_allclose(shift_face_to_center(nyquist, 0), 0., atol=1e-15)
    np.testing.assert_allclose(remove_nyquist(nyquist), 0., atol=1e-15)


@pytest.mark.parametrize("width,degree", [(3, 2), (5, 4), (7, 6)])
def test_vertical_derivative_is_exact_for_stencil_polynomials(width, degree):
    z = np.arange(-3, 4) * 0.1
    values = 2 + 3 * z + z**degree
    assert vertical_derivative(values, 0.1, width) == pytest.approx(3., abs=1e-13)


def test_padding_preserves_resolved_field_and_suppresses_cubic_aliasing():
    n = 24
    x = 2 * np.pi * np.arange(n) / n
    values = np.broadcast_to(np.cos(7 * x)[:, None], (n, n))
    padded = resize_horizontal(values, (3 * n, 3 * n))
    np.testing.assert_allclose(resize_horizontal(padded, (n, n)), values, atol=2e-15)
    aliased = remove_nyquist(values**3)
    projected = resize_horizontal(padded**3, (n, n))
    expected = 0.75 * values
    np.testing.assert_allclose(projected, expected, atol=3e-15)
    assert np.max(np.abs(aliased - expected)) > 0.2


@pytest.mark.parametrize("horizontal", ["spectral", "centered"])
@pytest.mark.parametrize("vertical", [3, 5, 7])
def test_product_rule_flux_identity_for_arbitrary_discrete_fields(horizontal, vertical):
    rng = np.random.default_rng(42)
    levels = rng.normal(size=(7, 8, 8, 3))
    rho = np.exp(-0.2 * np.arange(7))
    H = mollifier_kernel((8, 8), (1., 1.), 2.5)
    result = evaluate(levels, rho, 1., (1., 1.), H, horizontal=horizontal, vertical=vertical)
    for label in ("same", "matched"):
        assert np.max(np.abs(result[label]["analytic_residual"])) < 2e-14
        np.testing.assert_allclose(result[label]["residual"],
                                   -result[label]["flux_product_defect"], atol=2e-14)
        np.testing.assert_allclose(result[label]["flux_product_defect"],
                                   np.sum(result[label]["flux_product_defect_xyz"], axis=-1), atol=2e-14)


def test_padded_full_identity_eliminates_horizontal_aliasing_on_common_modes():
    n = 16
    x, y = np.meshgrid(2 * np.pi * np.arange(n) / n, 2 * np.pi * np.arange(n) / n, indexing="ij")
    velocity = np.stack((np.sin(5 * x) + np.cos(3 * y), np.cos(5 * x + 2 * y),
                         np.sin(2 * x + 4 * y)), axis=-1)
    levels = np.broadcast_to(velocity, (7,) + velocity.shape)
    H = remove_nyquist(mollifier_kernel((n, n), (1., 1.), 3.5))
    raw = evaluate(levels, np.ones(7), 1., (1., 1.), H)
    pad_shape = (3 * n, 3 * n)
    padded = np.stack([resize_horizontal(level, pad_shape) for level in levels])
    H_pad = resize_horizontal(H, pad_shape) / 9
    fine = evaluate(padded, np.ones(7), 1., (1 / 3, 1 / 3), H_pad)
    for label in ("same", "matched"):
        assert np.max(np.abs(remove_nyquist(raw[label]["residual"]))) > 1e-3
        retained = resize_horizontal(fine[label]["residual"], (n, n))
        assert np.max(np.abs(retained)) < 1e-13
        retained_parts = resize_horizontal(fine[label]["flux_product_defect_xyz"], (n, n))
        assert np.max(np.abs(retained_parts[..., :2])) < 1e-13


def test_quadratic_reconstruction_matches_levels_and_rejects_extrapolation():
    levels = np.array([3., 1., 5.])
    for offset, expected in ((-2., 3.), (0., 1.), (2., 5.), (1., 2.25)):
        assert reconstruct_quadratic(levels, 2., offset) == pytest.approx(expected)
    with pytest.raises(ValueError, match="within"):
        reconstruct_quadratic(levels, 2., 2.1)


def test_reconstructed_flux_derivative_converges_and_closes_identity():
    rng = np.random.default_rng(42)
    n = 8
    coarse = remove_nyquist(rng.normal(size=(3, n, n, 3)).transpose(1, 2, 0, 3))
    coarse = coarse.transpose(2, 0, 1, 3)
    levels = np.stack([coarse[0] + z * coarse[1] + z**2 * coarse[2]
                       for z in np.arange(-3, 4)])
    shape = (3 * n, 3 * n)
    padded = np.stack([resize_horizontal(level, shape) for level in levels])
    H = remove_nyquist(mollifier_kernel((n, n), (1., 1.), 2.5))
    H_pad = resize_horizontal(H, shape) / 9
    _, records = reconstructed_flux_checks(
        padded, np.exp(-0.02 * np.arange(-3, 4)), 1., (1 / 3, 1 / 3), H_pad,
        (n, n), [1., 0.5, 0.25, 0.125, 0.0625],
    )
    for label in ("same", "matched"):
        errors = [item[label]["vertical_flux_derivative_difference_rms"] for item in records]
        assert errors[0] > 1e-3
        assert 3.8 < errors[-2] / errors[-1] < 4.2
        for item in records:
            assert item[label]["corrected_identity_residual_rms"] == pytest.approx(
                item[label]["vertical_flux_derivative_difference_rms"], abs=1e-12
            )


def test_pi_g_uses_g_for_stress_and_filtered_gradient():
    n = 12
    x, y = np.meshgrid(2 * np.pi * np.arange(n) / n, 2 * np.pi * np.arange(n) / n, indexing="ij")
    velocity = np.stack((np.sin(x) + np.cos(3 * y), np.cos(2 * x + y), np.sin(x + y)), axis=-1)
    rng = np.random.default_rng(7)
    grad = rng.normal(size=(n, n, 3, 3))
    H = mollifier_kernel((n, n), (1., 1.), 3.5)
    result = transfer_comparison(velocity, grad, H, np.zeros((n, n)))
    G = matched_kernel(H)
    mean = np.einsum("xy,xyi->i", G, velocity)
    stress = np.einsum("xy,xyi,xyj->ij", G, velocity, velocity) - np.outer(mean, mean)
    mean_grad = np.einsum("xy,xyij->ij", G, grad)
    assert result["pi_G"][0, 0] == pytest.approx(-np.sum(stress * mean_grad), abs=1e-14)
    assert np.max(np.abs(result["pi_G"] - result["pi_H"])) > 1e-3


def test_transport_decomposition_uses_explicit_continuity_correction():
    rng = np.random.default_rng(39)
    levels = rng.normal(size=(7, 8, 8, 3))
    H = mollifier_kernel((8, 8), (1., 1.), 2.5)
    result = evaluate(levels, np.exp(-0.02 * np.arange(7)), 1., (1., 1.), H)
    fields = decompose(result)
    np.testing.assert_allclose(fields["residual"], result["matched"]["analytic_residual"], atol=1e-14)
    assert np.sqrt(np.mean(fields["continuity"]**2)) > 1e-3
    np.testing.assert_allclose(fields["difference"], fields["transport"] + fields["continuity"], atol=1e-14)


def test_horizontal_frame_shift_preserves_transfers_but_changes_partition():
    rng = np.random.default_rng(42)
    levels = rng.normal(size=(7, 8, 8, 3))
    H = mollifier_kernel((8, 8), (1., 1.), 2.5)
    rho = np.exp(-0.02 * np.arange(7))
    original = decompose(evaluate(levels, rho, 1., (1., 1.), H))
    shifted = decompose(evaluate(levels - np.array([3., -2., 0.]), rho, 1., (1., 1.), H))
    for key in ("D_G", "pi_H", "difference", "chi"):
        np.testing.assert_allclose(original[key], shifted[key], atol=2e-13)
    assert np.sqrt(np.mean((original["continuity"] - shifted["continuity"])**2)) > 1e-3
    np.testing.assert_allclose(original["transport"] + original["continuity"],
                               shifted["transport"] + shifted["continuity"], atol=2e-13)


def test_held_out_interpolation_detects_curvature_and_recovers_cubic():
    heights = np.arange(-3, 4, dtype=float)
    profile = (heights**3 + 2 * heights**2 + heights)[:, None, None, None]
    levels = np.broadcast_to(profile, (7, 2, 2, 3))
    errors = held_out_predictions(levels, heights)
    assert min(errors["2"]["rms_by_component_m_per_s"]) > 0.1
    assert max(errors["4"]["rms_by_component_m_per_s"]) < 1e-12
    assert max(errors["6"]["rms_by_component_m_per_s"]) < 1e-12

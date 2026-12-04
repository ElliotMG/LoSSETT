import numpy as np
import pytest
import xarray as xr

from experiments.cartesian.monc_discretization_checks import (
    _increment_transfer, _time_dimension, collocate, evaluate, horizontal_derivative, load_monc,
    plot_context, remove_nyquist, resize_horizontal, shift_face_to_center, vertical_derivative,
)
from experiments.cartesian.monc_vertical_reconstruction import (
    reconstruct_quadratic, reconstructed_flux_checks, transfer_comparison,
)
from experiments.cartesian.monc_transport_decomposition import decompose, held_out_predictions
from experiments.cartesian.monc_resolution_control import load_profiles, stencil
from experiments.cartesian.monc_compatible_reconstruction import (
    compatible_levels, reconstruct_center, run as run_compatible,
)
from experiments.cartesian.monc_compatible_identity import (
    centered_third_moment, independent_identity_checks, local_velocity_at_offset,
)
from experiments.cartesian.monc_commutator_flux_check import commutator_flux_divergence
from experiments.cartesian.monc_three_budget_partition import partition_checks
from lossett.calc.cartesian_filter import filter_horizontal, increment_moments, matched_kernel, mollifier_kernel


@pytest.mark.parametrize("support_key", ["filter_support_radius_m", "H_support_radius_m"])
def test_plot_context_identifies_snapshot_and_filter(support_key):
    summary = {"velocity_file": "/archive/Smag_simple_dx100_dz040/snapshot.nc", "time_s": 18000.,
               "height_m": 980., "horizontal_spacing_m": [100., 100.], support_key: 800.}
    label = plot_context(summary)
    for text in ("MONC Smag_simple_dx100_dz040", "t = 18000 s", "z = 980 m",
                 "H support = 800 m", "grid = 100 x 100 m"):
        assert text in label


def test_centered_third_moment_matches_direct_increment_average():
    rng = np.random.default_rng(501)
    velocity = rng.normal(size=(8, 8, 3))
    kernel = matched_kernel(mollifier_kernel((8, 8), (1., 1.), 2.5))
    computed = centered_third_moment(velocity, kernel)
    mean = filter_horizontal(velocity, kernel)
    for origin in ((0, 0), (3, 5)):
        centered = np.roll(velocity, (-origin[0], -origin[1]), axis=(0, 1)) - mean[origin]
        direct = np.einsum("xy,xyi,xy->i", kernel, centered, np.sum(centered**2, axis=-1))
        np.testing.assert_allclose(computed[origin], direct, atol=1e-14)


def test_direct_matched_commutator_flux_divergence():
    n = 16
    x, y = np.meshgrid(2 * np.pi * np.arange(n) / n, 2 * np.pi * np.arange(n) / n, indexing="ij")
    velocity = np.stack((np.sin(x) + np.cos(y), np.cos(x + y), np.sin(2 * x - y)), axis=-1)
    nonlinear = np.stack((np.cos(2 * x + y), np.sin(x - y), np.sin(2 * y)), axis=-1)
    H = mollifier_kernel((n, n), (1., 1.), 3.5)
    G = matched_kernel(H)
    U, N = filter_horizontal(velocity, H), filter_horizontal(nonlinear, H)
    expected = (np.sum(velocity * filter_horizontal(nonlinear, G), axis=-1)
                + np.sum(filter_horizontal(velocity, G) * nonlinear, axis=-1)
                - 2 * np.sum(U * N, axis=-1)) / 2
    origin = (3, 5)
    actual = commutator_flux_divergence(velocity, nonlinear, H, (1., 1.), origin,
                                         quadrature_order=16, interpolation_factor=4, step=0.01)
    assert actual == pytest.approx(expected[origin], abs=2e-6)


def test_local_compatible_field_matches_center_and_face_mass_fluxes():
    rng = np.random.default_rng(16)
    velocity = rng.normal(size=(8, 8, 3))
    grad = rng.normal(size=(8, 8, 3, 3))
    h, dz = -0.2, 0.4
    np.testing.assert_array_equal(local_velocity_at_offset(velocity, grad, h, dz, 0.), velocity)
    for offset in (-dz / 2, dz / 2):
        shifted = local_velocity_at_offset(velocity, grad, h, dz, offset)
        expected_mass = velocity[..., 2] + offset * (grad[..., 2, 2] + h * velocity[..., 2])
        np.testing.assert_allclose(np.exp(h * offset) * shifted[..., 2], expected_mass, atol=1e-15)
    step = dz / 10000
    difference = (local_velocity_at_offset(velocity, grad, h, dz, step)
                  - local_velocity_at_offset(velocity, grad, h, dz, -step)) / (2 * step)
    np.testing.assert_allclose(difference, grad[..., 2], atol=2e-10)
    with pytest.raises(ValueError, match="within"):
        local_velocity_at_offset(velocity, grad, h, dz, dz)


@pytest.mark.parametrize("h", [0., -0.2])
def test_three_budget_partition_independent_fluxes_with_continuity_defect(h):
    rng = np.random.default_rng(216)
    n = 8
    u = rng.normal(size=(7, n, n))
    v = rng.normal(size=u.shape)
    w = rng.normal(size=(8, n, n))
    rho = np.exp(h * np.arange(-3, 4))
    rho_faces = np.exp(h * (np.arange(-3, 5) - 0.5))
    velocity, grad, _, _ = reconstruct_center(u, v, w, rho, rho_faces, (1., 1.), 1.)
    shape = (3 * n, 3 * n)
    kernel = remove_nyquist(mollifier_kernel((n, n), (1., 1.), 2.5))
    kernel = resize_horizontal(kernel, shape) / 9
    records, fields = partition_checks(
        resize_horizontal(velocity, shape), resize_horizontal(grad, shape),
        h, 1., (1 / 3, 1 / 3), kernel, (n, n), [0.4, 0.2, 0.1, 0.05, 0.025],
    )
    errors = [record["corrected_residual_rms"] for record in records]
    assert 3.8 < errors[-2] / errors[-1] < 4.2
    assert errors[-1] < errors[0] / 200
    assert records[-1]["continuity_correction_rms"] > 1e-3
    assert records[-1]["uncorrected_residual_rms"] > 10 * errors[-1]
    np.testing.assert_allclose(
        fields["uncorrected_residual"] - fields["corrected_residual"],
        fields["continuity_correction"], atol=1e-14,
    )


@pytest.mark.parametrize("h", [0., -0.2])
def test_independent_compatible_identity_converges_with_nonzero_continuity(h):
    rng = np.random.default_rng(314)
    n = 8
    u = rng.normal(size=(7, n, n))
    v = rng.normal(size=u.shape)
    w = rng.normal(size=(8, n, n))
    rho = np.exp(h * np.arange(-3, 4))
    rho_faces = np.exp(h * (np.arange(-3, 5) - 0.5))
    levels = compatible_levels(u, v, w, rho, rho_faces)
    _, grad, _, _ = reconstruct_center(u, v, w, rho, rho_faces, (1., 1.), 1.)
    padded_shape = (3 * n, 3 * n)
    padded_levels = np.stack([resize_horizontal(level, padded_shape) for level in levels])
    padded_grad = resize_horizontal(grad, padded_shape)
    H = remove_nyquist(mollifier_kernel((n, n), (1., 1.), 2.5))
    H_pad = resize_horizontal(H, padded_shape) / 9
    records, fields = independent_identity_checks(
        padded_levels, rho, 1., (1 / 3, 1 / 3), H_pad, padded_grad,
        (n, n), [0.4, 0.2, 0.1, 0.05],
    )
    assert np.sqrt(np.mean(fields["continuity_correction"]**2)) > 1e-3
    assert np.sqrt(np.mean(fields["difference"]**2)) > 1e-3
    for label in ("same", "matched"):
        errors = [record[label]["corrected_residual_rms"] for record in records]
        assert errors[0] > 1e-4
        assert 3.8 < errors[-2] / errors[-1] < 4.2
        assert errors[-1] < errors[0] / 50
    np.testing.assert_allclose(
        fields["uncorrected_residual"] - fields["corrected_residual"],
        fields["continuity_correction"], atol=1e-14,
    )
    np.testing.assert_allclose(
        fields["third_moment_divergence"] + fields["other_B_divergence"]
        + fields["commutator_divergence"],
        fields["flux_divergence"], atol=1e-14,
    )
    np.testing.assert_allclose(
        fields["third_moment_horizontal"] + fields["third_moment_vertical"],
        fields["third_moment_divergence"], atol=1e-14,
    )


@pytest.mark.parametrize("width", [3, 5, 7])
def test_compatible_reconstruction_preserves_native_mass_divergence(width):
    rng = np.random.default_rng(413)
    u = rng.normal(size=(7, 12, 10))
    v = rng.normal(size=u.shape)
    w = rng.normal(size=(8, 12, 10))
    rho = np.exp(-0.02 * np.arange(7))
    rho_faces = np.exp(-0.02 * (np.arange(8) - 0.5))
    velocity, grad, h, native_chi = reconstruct_center(
        u, v, w, rho, rho_faces, (2., 3.), 4., width
    )
    chi = np.trace(grad, axis1=-2, axis2=-1) + h * velocity[..., 2]
    np.testing.assert_allclose(chi, remove_nyquist(native_chi), atol=2e-15)
    assert np.sqrt(np.mean(chi**2)) > 0.1
    np.testing.assert_allclose(
        velocity[..., 2],
        remove_nyquist((rho_faces[3] * w[3] + rho_faces[4] * w[4]) / (2 * rho[3])),
        atol=1e-14,
    )


@pytest.mark.parametrize("width,order", [(3, 2), (5, 4), (7, 6)])
def test_compatible_reconstruction_converges_on_anelastic_cell_averages(width, order):
    errors = []
    vertical_errors = []
    for n in (16, 32, 64):
        dx = 2 * np.pi / n
        dz = dx
        x = np.arange(n) * dx
        z = np.arange(-3, 4) * dz + 0.7
        z_faces = (np.arange(-3, 5) - 0.5) * dz + 0.7
        h = -0.2
        rho = np.exp(h * z)
        rho_faces = np.exp(h * z_faces)
        sinc_z = np.sinc(dz / (2 * np.pi))
        sinc_x = np.sinc(dx / (2 * np.pi))
        face_u = np.sin(x + dx / 2)[None, :, None] * np.sin(z)[:, None, None] * sinc_z
        face_u = np.broadcast_to(face_u / rho[:, None, None], (7, n, 4))
        face_v = np.zeros_like(face_u)
        face_w = np.cos(x)[None, :, None] * np.cos(z_faces)[:, None, None] * sinc_x
        face_w = np.broadcast_to(face_w / rho_faces[:, None, None], (8, n, 4))
        velocity, grad, h_est, native_chi = reconstruct_center(
            face_u, face_v, face_w, rho, rho_faces, (dx, 1.), dz, width
        )
        expected = (np.sin(x) * sinc_x * sinc_z
                    * (np.cos(z[3]) - h * np.sin(z[3])) / rho[3])
        errors.append(np.max(np.abs(grad[:, :, 0, 2] - expected[:, None])))
        np.testing.assert_allclose(native_chi, 0, atol=2e-14)
        np.testing.assert_allclose(
            np.trace(grad, axis1=-2, axis2=-1) + h_est * velocity[..., 2],
            0, atol=2e-14,
        )
        expected_wz = (np.cos(x) * sinc_x * sinc_z
                       * (-np.sin(z[3]) - h * np.cos(z[3])) / rho[3])
        vertical_errors.append(np.max(np.abs(grad[..., 2, 2] - expected_wz[:, None])))
    assert errors[0] / errors[1] > 2**order * 0.8
    assert errors[1] / errors[2] > 2**order * 0.8
    assert vertical_errors[0] / vertical_errors[1] > 3.8
    assert vertical_errors[1] / vertical_errors[2] > 3.8


def test_compatible_reconstruction_rejects_invalid_density_and_spacing():
    horizontal = np.zeros((7, 4, 4))
    vertical = np.zeros((8, 4, 4))
    with pytest.raises(ValueError, match="densities"):
        reconstruct_center(horizontal, horizontal, vertical, np.ones(7), np.zeros(8), (1., 1.), 1.)
    with pytest.raises(ValueError, match="spacings"):
        reconstruct_center(horizontal, horizontal, vertical, np.ones(7), np.ones(8), (0., 1.), 1.)


def test_compatible_center_gradient_in_full_matched_identity():
    rng = np.random.default_rng(921)
    u = rng.normal(size=(7, 8, 8))
    v = rng.normal(size=u.shape)
    w = rng.normal(size=(8, 8, 8))
    rho = np.exp(-0.02 * np.arange(7))
    rho_faces = np.exp(-0.02 * (np.arange(8) - 0.5))
    levels = compatible_levels(u, v, w, rho, rho_faces)
    _, grad, _, native = reconstruct_center(u, v, w, rho, rho_faces, (1., 1.), 1.)
    kernel = mollifier_kernel((8, 8), (1., 1.), 2.5)
    result = evaluate(levels, rho, 1., (1., 1.), kernel, center_gradient=grad)
    np.testing.assert_allclose(result["chi"], remove_nyquist(native), atol=1e-14)
    for label in ("same", "matched"):
        assert np.max(np.abs(result[label]["analytic_residual"])) < 2e-14
    with pytest.raises(ValueError, match="center_gradient"):
        evaluate(levels, rho, 1., (1., 1.), kernel, center_gradient=np.zeros((8, 8, 3)))


def test_compatible_transfer_converges_to_independent_analytic_field():
    transfer_errors, les_errors = [], []
    height, h = 0.7, -0.2
    for n in (16, 32, 64):
        dx = 2 * np.pi / n
        x = np.arange(n) * dx
        z = height + np.arange(-3, 4) * dx
        z_faces = height + (np.arange(-3, 5) - 0.5) * dx
        rho, rho_faces = np.exp(h * z), np.exp(h * z_faces)
        sinc = np.sinc(dx / (2 * np.pi))
        u = np.sin(x + dx / 2)[None, :, None] * np.sin(z)[:, None, None] * sinc
        u = np.broadcast_to(u / rho[:, None, None], (7, n, 4))
        w = np.cos(x)[None, :, None] * np.cos(z_faces)[:, None, None] * sinc
        w = np.broadcast_to(w / rho_faces[:, None, None], (8, n, 4))
        velocity, grad, _, _ = reconstruct_center(u, np.zeros_like(u), w, rho, rho_faces, (dx, 1.), dx)

        exact = np.zeros_like(velocity)
        exact[:, :, 0] = (np.sin(x) * np.sin(height) / rho[3])[:, None]
        exact[:, :, 2] = (np.cos(x) * np.cos(height) / rho[3])[:, None]
        exact_grad = np.zeros_like(grad)
        exact_grad[:, :, 0, 0] = (np.cos(x) * np.sin(height) / rho[3])[:, None]
        exact_grad[:, :, 0, 2] = (np.sin(x) * (np.cos(height) - h * np.sin(height)) / rho[3])[:, None]
        exact_grad[:, :, 2, 0] = (-np.sin(x) * np.cos(height) / rho[3])[:, None]
        exact_grad[:, :, 2, 2] = (np.cos(x) * (-np.sin(height) - h * np.cos(height)) / rho[3])[:, None]
        H = mollifier_kernel((n, 4), (dx, 1.), 1.5)
        G = matched_kernel(H)

        def diagnostics(field, gradient):
            transfer = increment_moments(field, gradient, (0, 0), G, density_log_gradient=h)["transfer"]
            U = filter_horizontal(field, H)
            stress = filter_horizontal(field[..., :, None] * field[..., None, :], H)
            stress -= U[..., :, None] * U[..., None, :]
            pi = -np.einsum("...ij,...ij->...", stress, filter_horizontal(gradient, H))
            return transfer, pi[0, 0]

        numerical = diagnostics(velocity, grad)
        reference = diagnostics(exact, exact_grad)
        transfer_errors.append(abs(numerical[0] - reference[0]))
        les_errors.append(abs(numerical[1] - reference[1]))
    for errors in (transfer_errors, les_errors):
        assert errors[0] > 1e-5
        assert errors[0] / errors[1] > 3.5
        assert errors[1] / errors[2] > 3.5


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
    profiles, densities, dz, grid_spacing, native_shape, height, native_chi, dtypes = load_profiles(
        data_path, reference_path, 21600., 3.5, [1], 4
    )
    assert dz == 1.
    assert grid_spacing == (2., 3.)
    assert native_shape == (4, 4)
    assert height == 3.5
    assert dtypes["u"] == "float32"
    np.testing.assert_allclose(stencil(profiles, 0, 1)[..., 0], 1)
    np.testing.assert_allclose(stencil(densities, 0, 1), 1)
    np.testing.assert_allclose(native_chi, 0)


def test_compatible_monc_runner_preserves_projected_native_defect(tmp_path):
    rng = np.random.default_rng(42)
    z = np.arange(9, dtype=float)
    zn = z - 0.5
    data = xr.Dataset(
        {name: (("time", "x", "y", "zn" if name != "w" else "z"),
                rng.normal(size=(1, 8, 8, 9))) for name in ("u", "v", "w")},
        coords={"time": [0.], "z": z, "zn": zn},
    )
    data["options_database"] = (("option", "kvp"), np.array(
        [[b"dxx", b"1"], [b"dyy", b"1"]], dtype="S3"
    ))
    reference = xr.Dataset(
        {"rho": (("time", "z"), np.exp(-0.02 * z)[None, :]),
         "rhon": (("time", "zn"), np.exp(-0.02 * zn)[None, :])},
        coords={"time": [0.], "z": z, "zn": zn},
    )
    data_path, reference_path = tmp_path / "velocity.nc", tmp_path / "reference.nc"
    data.to_netcdf(data_path)
    reference.to_netcdf(reference_path)
    summary, fields = run_compatible(data_path, reference_path, 0., 3.5, 1.5, horizontal_size=4)
    assert summary["native_shape"] == [8, 8]
    assert summary["shape"] == [4, 4]
    assert summary["native_continuity_retained_modes_rms_per_s"] > 0.1
    for width in (3, 5, 7):
        assert np.sqrt(np.mean(fields[f"compatible_{width}"]["chi"]**2)) == pytest.approx(
            summary["native_continuity_retained_modes_rms_per_s"], abs=1e-13
        )
        assert "finite_difference_residual" not in fields[f"compatible_{width}"]


def test_resolution_stencil_uses_the_same_center_for_each_stride():
    profiles = {offset: np.array([offset, offset**2]) for offset in range(-24, 25)}
    for stride in (1, 2, 4, 8):
        selected = stencil(profiles, 0, stride)
        np.testing.assert_array_equal(selected[:, 0], np.arange(-3, 4) * stride)
        np.testing.assert_array_equal(selected[3], profiles[0])
    with pytest.raises(ValueError, match="positive"):
        stencil(profiles, 0, 0)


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


def test_plane_spectral_flux_relations_retain_vertical_transport():
    n = 32
    spacing = 2 * np.pi / n
    x, y = np.meshgrid(np.arange(n) * spacing, np.arange(n) * spacing, indexing="ij")

    def field(z):
        f, df = 1 + 0.4 * z + 0.3 * z**2, 0.4 + 0.6 * z
        g, dg = 0.4 + 0.2 * z - 0.1 * z**2, 0.2 - 0.2 * z
        phase = 2 * x + y + 0.3
        return np.stack((df * np.sin(x) * np.sin(y) + dg * np.sin(phase),
                         (1 + 0.2 * z) * np.cos(2 * x),
                         -f * np.cos(x) * np.sin(y) - 2 * g * np.cos(phase)), axis=-1)

    u = field(0.)
    u[..., 2] += 0.8
    a = 0.2
    phase = 2 * x + y + 0.3
    du = np.stack((0.6 * np.sin(x) * np.sin(y) - 0.2 * np.sin(phase),
                   0.2 * np.cos(2 * x),
                   -0.4 * np.cos(x) * np.sin(y) - 0.4 * np.cos(phase)), axis=-1) + a * u
    h = -a
    grad = np.stack((horizontal_derivative(u, 0, spacing, "spectral"),
                     horizontal_derivative(u, 1, spacing, "spectral"), du), axis=-1)
    np.testing.assert_allclose(np.trace(grad, axis1=-2, axis2=-1) + h * u[..., 2], 0, atol=1e-13)
    nonlinear = np.einsum("...ij,...j->...i", grad, u)
    H = mollifier_kernel((n, n), (spacing, spacing), 1.0)
    G = matched_kernel(H)
    U = filter_horizontal(u, H)
    dU = filter_horizontal(du, H)
    tau = filter_horizontal(u[..., :, None] * u[..., None, :], H) - U[..., :, None] * U[..., None, :]
    dtau = filter_horizontal(du[..., :, None] * u[..., None, :] + u[..., :, None] * du[..., None, :], H)
    dtau -= dU[..., :, None] * U[..., None, :] + U[..., :, None] * dU[..., None, :]
    dA_z = (np.sum(U * dU, axis=-1) * U[..., 2] + np.sum(U**2, axis=-1) * dU[..., 2] / 2
            + np.sum(dU * tau[..., :, 2] + U * dtau[..., :, 2], axis=-1))
    A_z = np.sum(U**2, axis=-1) * U[..., 2] / 2 + np.sum(U * tau[..., :, 2], axis=-1)
    u_G = filter_horizontal(u, G)
    structure = filter_horizontal(np.sum(u**2, axis=-1), G) - 2 * np.sum(u * u_G, axis=-1) + np.sum(u**2, axis=-1)
    dstructure = (filter_horizontal(2 * np.sum(u * du, axis=-1), G)
                  - 2 * np.sum(du * u_G + u * filter_horizontal(du, G), axis=-1)
                  + 2 * np.sum(u * du, axis=-1))
    dB = (np.sum(u * du, axis=-1) * u[..., 2] + np.sum(u**2, axis=-1) * du[..., 2] / 2
          - (du[..., 2] * structure + u[..., 2] * dstructure) / 4)
    B = np.sum(u**2, axis=-1) * u[..., 2] / 2 - u[..., 2] * structure / 4
    uhat = np.fft.fft2(u, axes=(0, 1)) / n**2
    nhat = np.fft.fft2(nonlinear, axes=(0, 1)) / n**2
    transfer = -np.real(np.sum(np.conj(uhat) * nhat, axis=-1))
    spectral = -np.sum(np.fft.fft2(G).real * transfer)
    D = np.sum(_increment_transfer(u, grad, h, G), axis=-1)
    pi = -np.einsum("...ij,...ij->...", tau, filter_horizontal(grad, H))
    assert abs(np.mean(dB + h * B)) > 1e-5
    assert np.mean(D) == pytest.approx(spectral - np.mean(dB + h * B), abs=1e-13)
    assert np.mean(pi) == pytest.approx(spectral - np.mean(dA_z + h * A_z), abs=1e-13)


@pytest.mark.parametrize("h", [0., -0.2])
def test_three_energy_budgets_partition_increment_transfer(h):
    n = 32
    spacing = 2 * np.pi / n
    x, y = np.meshgrid(np.arange(n) * spacing, np.arange(n) * spacing, indexing="ij")
    fprime, fsecond, mean_w = 0.4, 0.6, 0.3
    u = np.stack(((fprime + h) * np.sin(x) * np.sin(y),
                  0.3 * np.cos(2 * x),
                  -np.cos(x) * np.sin(y) + mean_w), axis=-1)
    dz_u = np.stack(((fsecond + h * fprime) * np.sin(x) * np.sin(y),
                     0.1 * np.cos(2 * x),
                     -fprime * np.cos(x) * np.sin(y) - h * mean_w), axis=-1)
    grad = np.stack((horizontal_derivative(u, 0, spacing, "spectral"),
                     horizontal_derivative(u, 1, spacing, "spectral"), dz_u), axis=-1)
    np.testing.assert_allclose(np.trace(grad, axis1=-2, axis2=-1) + h * u[..., 2], 0, atol=1e-13)
    G = mollifier_kernel((n, n), (spacing, spacing), 1.)
    F = lambda value: filter_horizontal(value, G)
    U, grad_U = F(u), F(grad)
    v, grad_v = u - U, grad - grad_U
    outer = u[..., :, None] * u[..., None, :]
    raw_second = F(outer)
    tau = raw_second - U[..., :, None] * U[..., None, :]
    dz_U = grad_U[..., :, 2]
    dz_second = F(dz_u[..., :, None] * u[..., None, :] + u[..., :, None] * dz_u[..., None, :])
    dz_tau = dz_second - dz_U[..., :, None] * U[..., None, :] - U[..., :, None] * dz_U[..., None, :]
    div_tau = (
        horizontal_derivative(tau[..., :, 0], 0, spacing, "spectral")
        + horizontal_derivative(tau[..., :, 1], 1, spacing, "spectral")
        + dz_tau[..., :, 2] + h * tau[..., :, 2]
    )
    pi = -np.einsum("...ij,...ij->...", tau, grad_U)
    transfer = (np.sum(v * div_tau, axis=-1)
                - np.einsum("...i,...j,...ij->...", v, v, grad_U))

    norm2 = np.sum(u**2, axis=-1)
    dot = np.sum(u * dz_u, axis=-1)
    raw_norm2 = F(norm2)
    M = (F(u * norm2[..., None]) - U * raw_norm2[..., None]
         - 2 * np.einsum("...ij,...j->...i", raw_second, U)
         + 2 * U * np.sum(U**2, axis=-1)[..., None])
    dz_Mz = (F(dz_u[..., 2] * norm2 + 2 * u[..., 2] * dot)
             - dz_U[..., 2] * raw_norm2 - U[..., 2] * F(2 * dot)
             - 2 * np.sum(dz_second[..., 2, :] * U + raw_second[..., 2, :] * dz_U, axis=-1)
             + 2 * dz_U[..., 2] * np.sum(U**2, axis=-1)
             + 4 * U[..., 2] * np.sum(U * dz_U, axis=-1))
    div_M = (horizontal_derivative(M[..., 0], 0, spacing, "spectral")
             + horizontal_derivative(M[..., 1], 1, spacing, "spectral")
             + dz_Mz + h * M[..., 2])
    tau_trace = np.trace(tau, axis1=-2, axis2=-1)
    dz_trace = np.trace(dz_tau, axis1=-2, axis2=-1)
    B = -M + v * tau_trace[..., None]
    dz_Bz = -dz_Mz + (dz_u[..., 2] - dz_U[..., 2]) * tau_trace + v[..., 2] * dz_trace
    div_B = (horizontal_derivative(B[..., 0], 0, spacing, "spectral")
             + horizontal_derivative(B[..., 1], 1, spacing, "spectral")
             + dz_Bz + h * B[..., 2])

    D = np.sum(_increment_transfer(u, grad, h, G), axis=-1)
    np.testing.assert_allclose(D, (pi + transfer) / 2 + div_B / 4, atol=3e-13)
    if h:
        assert np.max(np.abs(h * np.sum(v * tau[..., :, 2], axis=-1))) > 1e-4

    alpha = 0.37
    force = alpha * u + np.einsum("...ij,...j->...i", grad, u)
    force_U = F(force)
    energy = norm2 / 2
    energy_flux = F(energy[..., None] * u)
    dz_energy_flux_z = F(dot * u[..., 2] + energy * dz_u[..., 2])
    div_energy_flux = (
        horizontal_derivative(energy_flux[..., 0], 0, spacing, "spectral")
        + horizontal_derivative(energy_flux[..., 1], 1, spacing, "spectral")
        + dz_energy_flux_z + h * energy_flux[..., 2]
    )
    np.testing.assert_allclose(alpha * F(norm2) + div_energy_flux,
                               F(np.sum(u * force, axis=-1)), atol=3e-13)
    grad_resolved_energy = np.einsum("...i,...ij->...j", U, grad_U)
    resolved_lhs = (alpha * np.sum(U**2, axis=-1) + np.sum(U * grad_resolved_energy, axis=-1)
                    - pi + np.sum(U * div_tau, axis=-1))
    np.testing.assert_allclose(resolved_lhs, -pi + np.sum(U * force_U, axis=-1), atol=3e-13)
    k = tau_trace / 2
    residual_energy = np.sum(v**2, axis=-1) / 2
    grad_k = np.stack((horizontal_derivative(k, 0, spacing, "spectral"),
                       horizontal_derivative(k, 1, spacing, "spectral"), dz_trace / 2), axis=-1)
    grad_residual = np.einsum("...i,...ij->...j", v, grad_v)
    sgs_force = F(np.sum(u * force, axis=-1)) - np.sum(U * force_U, axis=-1)
    residual_force = np.sum(v * (force - force_U), axis=-1)
    lhs_k = 2 * alpha * k + np.sum(U * grad_k, axis=-1)
    lhs_residual = 2 * alpha * residual_energy + np.sum(U * grad_residual, axis=-1)
    np.testing.assert_allclose(lhs_k, pi - div_M / 2 + sgs_force, atol=3e-13)
    np.testing.assert_allclose(lhs_residual,
                               transfer - np.sum(v * grad_residual, axis=-1) + residual_force,
                               atol=3e-13)
    increment_energy = (k + residual_energy) / 2
    grad_increment = (grad_k + grad_residual) / 2
    lhs_increment = 2 * alpha * increment_energy + np.sum(u * grad_increment, axis=-1)
    np.testing.assert_allclose(lhs_increment, D + (sgs_force + residual_force) / 2, atol=3e-13)

    offsets = np.argwhere(G > 0)
    weights = G[tuple(offsets.T)]
    for origin in ((0, 0), (5, 7), (15, 21)):
        points = (offsets + origin) % n
        indices = tuple(points.T)
        values, gradients, forces = u[indices], grad[indices], force[indices]
        delta = values[None, :, :] - values[:, None, :]
        delta_force = forces[None, :, :] - forces[:, None, :]
        pair_gradient = gradients[None, :, :, :] + gradients[:, None, :, :]
        pair_mean = (values[None, :, :] + values[:, None, :]) / 2
        pair_energy = np.einsum("a,b,abi,abi->", weights, weights, delta, delta) / 4
        pair_force = np.einsum("a,b,abi,abi->", weights, weights, delta, delta_force) / 2
        pair_flux = np.einsum("a,b,abj,abi,abi->j", weights, weights, pair_mean, delta, delta) / 4
        pair_transfer = -np.einsum(
            "a,b,abi,abj,abij->", weights, weights, delta, delta, pair_gradient
        ) / 4
        endpoint_transfer = -np.einsum(
            "a,b,abi,abj,bij->", weights, weights, delta, delta, gradients
        ) / 2
        endpoint_flux = np.einsum(
            "a,b,aj,abi,abi->j", weights, weights, values, delta, delta
        ) / 4
        np.testing.assert_allclose(pair_energy, k[origin], atol=2e-14)
        np.testing.assert_allclose(pair_force, sgs_force[origin], atol=2e-14)
        np.testing.assert_allclose(pair_flux, (U * k[..., None] + M / 4)[origin], atol=2e-14)
        np.testing.assert_allclose(pair_transfer, (pi - div_M / 4)[origin], atol=2e-13)
        np.testing.assert_allclose(endpoint_transfer, pair_transfer, atol=2e-14)
        np.testing.assert_allclose(endpoint_flux, pair_flux, atol=2e-14)

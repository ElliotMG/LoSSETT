import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import xarray as xr

from experiments.group_filter.benchmark_harmonic_paired import main as benchmark_paired
from experiments.group_filter.benchmark_harmonic_resolution import main as benchmark_resolution
from experiments.group_filter.benchmark_matched_harmonic_fft import main as benchmark_matched
from experiments.group_filter.fft_increment_split import reconstruct_increment
from lossett.calc.harmonic_derivatives import spectral_shell_fields
from lossett.calc.harmonic_increment_filter import _shell_moments, calculate_increment
from lossett.calc.harmonic_vector_filter import _filter_spin, _response
from experiments.group_filter.validate_harmonic_increment_real import main as validate_origins
from experiments.group_filter.validate_harmonic_les_real import main as validate_les_origins
from lossett.calc.group_increments import _group_increment_shell, group_increment_shell
from lossett.filtering.group_kernels import heat_fiber_moments, mollifier_les_fiber_moments
from tests.test_harmonic_vector_filter import cc_weights, grid


def test_harmonic_package_imports_without_experiment_checkout(tmp_path):
    source = Path(__file__).resolve().parents[1] / "src"
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(source)!r}); "
        "import lossett.calc.harmonic_increment_filter; "
        "import lossett.calc.harmonic_les_filter; "
        "assert not any(name == 'experiments' or name.startswith('experiments.') for name in sys.modules)"
    )
    process = subprocess.run([sys.executable, "-I", "-c", code], cwd=tmp_path, capture_output=True, text=True)
    assert process.returncode == 0, process.stderr


def test_increment_moments_and_decomposition_against_pairwise():
    lat, lon, normal, east, north = grid(49, 96)
    potential = normal[..., 0] * normal[..., 2]
    gradient = np.stack((normal[..., 2], np.zeros_like(potential), normal[..., 0]), axis=-1)
    gradient -= 2 * potential[..., None] * normal
    velocity = (np.array([0.3, -0.5, 0.4]) + np.cross(np.array([0.2, 0.1, -0.3]), normal)
                + (1.2 + 0.25 * potential)[..., None] * normal + 0.2 * gradient)
    u, v, w = (np.sum(velocity * basis, axis=-1) for basis in (east, north, normal))
    factors = np.array([0.8, 1., 1.2])[:, None, None]
    arrays = [factors * value for value in (u, v, w)]
    radii, pressure, density, gravity = np.array([2.4, 2.2, 2.]), np.array([150., 200., 250.]), \
        np.array([0.24, 0.32, 0.39]), 1.1
    scale, lmax = 0.7, 8
    actual = calculate_increment(lat, lon, radii, pressure, density, gravity, *arrays, scale, lmax=lmax)
    moments = [_shell_moments(lat, lon, *(value[i] for value in arrays), radii[i],
                              scale, lmax, 1, horizontal=i == 1) for i in range(3)]
    shells = [spectral_shell_fields(lat, lon, *(value[i] for value in arrays),
                                    radius=radii[i], lmax=lmax) for i in range(3)]
    weights = cc_weights(len(lat), len(lon)).ravel()
    for row, col in ((0, 0), (12, 31), (24, 50), (48, 0)):
        references = []
        for i, (direction, vector, grad, gradw) in enumerate(shells):
            reference = group_increment_shell(
                direction[row, col], vector[row, col], direction.reshape(-1, 3), vector.reshape(-1, 3),
                grad.reshape(-1, 3, 3), gradw.reshape(-1, 3), weights, radius=radii[i],
                mollifier_scale=scale, decomposition=True)
            references.append(reference)
            for name in ("structure_horizontal", "structure_vertical"):
                assert moments[i][name][row, col] == pytest.approx(reference[name], abs=3e-5)
            for name, reference_name in (("flux_normal", "vertical_flux_normal"),
                                         ("flux_mixed", "vertical_flux_mixed")):
                assert moments[i][name][row, col] == pytest.approx(reference[reference_name], abs=5e-5)
            np.testing.assert_allclose(moments[i]["mixed_moment"][row, col],
                                       reference["mixed_moment"], rtol=0, atol=3e-5)
            if i == 1:
                for name in ("horizontal_total", "horizontal_isotropic", "horizontal_mixed"):
                    reference_name = "horizontal" if name == "horizontal_total" else name
                    assert moments[i][name][row, col] == pytest.approx(reference[reference_name], abs=5e-5)
        raw = np.array([[r["horizontal"], r["structure"], r["vertical_flux"], *r["mixed_moment"],
                         r["kernel_mass"]] for r in references])
        split = np.array([[r["horizontal_isotropic"], r["horizontal_mixed"], r["structure_horizontal"],
                           r["structure_vertical"], r["vertical_flux_normal"], r["vertical_flux_mixed"]]
                          for r in references])
        expected = reconstruct_increment(normal[row, col], np.stack([shell[1][row, col] for shell in shells]),
                                         pressure, radii, raw, split, coordinate_type="pressure",
                                         fluid="anelastic", reference_density=density, gravity=gravity)
        np.testing.assert_allclose(actual[row, col], expected, rtol=0, atol=8e-5)


def test_increment_rejects_invalid_pressure_geometry():
    lat, lon, _, _, _ = grid(17, 32)
    zero = np.zeros((3, len(lat), len(lon)))
    with pytest.raises(ValueError, match="pressure reference"):
        calculate_increment(lat, lon, [2., 2.1, 2.2], [150., 200., 250.], [1., 1., 1.], 1.,
                            zero, zero, zero, 0.7, lmax=6)
    with pytest.raises(ValueError, match="output_lmax"):
        calculate_increment(lat, lon, [2.2, 2.1, 2.], [150., 200., 250.], [1., 1., 1.], 1.,
                            zero, zero, zero, 0.7, lmax=6, output_lmax=7)
    with pytest.raises(ValueError, match="kernel_relationship"):
        calculate_increment(lat, lon, [2.2, 2.1, 2.], [150., 200., 250.], [1., 1., 1.], 1.,
                            zero, zero, zero, 0.7, lmax=6, kernel_relationship="invalid")


def test_same_kernel_increment_moments_match_direct_group_quadrature():
    lat, lon, normal, east, north = grid(49, 96)
    potential = normal[..., 0] * normal[..., 2]
    tangent = np.stack((normal[..., 2], np.zeros_like(potential), normal[..., 0]), axis=-1)
    tangent -= 2 * potential[..., None] * normal
    velocity = (np.cross(np.array([0.2, 0.1, -0.3]), normal)
                + 0.3 * tangent + (1.2 + 0.25 * potential)[..., None] * normal)
    u, v, w = (np.sum(velocity * basis, axis=-1) for basis in (east, north, normal))
    scale = 0.7
    actual = _shell_moments(lat, lon, u, v, w, 1., scale, 8, 1, horizontal=True,
                            kernel_relationship="same")
    directions, values, gradient, gradw = spectral_shell_fields(lat, lon, u, v, w, radius=1., lmax=8)
    targets = directions.reshape(-1, 3)
    for row, col in ((0, 0), (12, 31), (24, 50)):
        origin = directions[row, col]
        moments = mollifier_les_fiber_moments(np.clip(targets @ origin, -1, 1), scale)
        reference = _group_increment_shell(
            origin, values[row, col], targets, values.reshape(-1, 3),
            gradient.reshape(-1, 3, 3), gradw.reshape(-1, 3),
            cc_weights(len(lat), len(lon)).ravel(), radius=1., heat_time=None,
            mollifier_scale=scale, atmosphere="deep", fiber_tolerance=1e-9,
            fiber_moments=moments, decomposition=True,
        )
        for name in ("horizontal_total", "horizontal_isotropic", "horizontal_mixed",
                     "structure_horizontal", "structure_vertical"):
            key = "horizontal" if name == "horizontal_total" else name
            assert actual[name][row, col] == pytest.approx(reference[key], abs=5e-5)
        for name, reference_name in (("flux_normal", "vertical_flux_normal"),
                                     ("flux_mixed", "vertical_flux_mixed")):
            assert actual[name][row, col] == pytest.approx(reference[reference_name], abs=5e-5)
        np.testing.assert_allclose(actual["mixed_moment"][row, col], reference["mixed_moment"],
                                   rtol=0, atol=5e-5)


@pytest.mark.parametrize("relationship", ["same", "matched"])
def test_heat_increment_moments_match_direct_group_quadrature(relationship):
    lat, lon, normal, east, north = grid(49, 96)
    potential = normal[..., 0] * normal[..., 2]
    tangent = np.stack((normal[..., 2], np.zeros_like(potential), normal[..., 0]), axis=-1)
    tangent -= 2 * potential[..., None] * normal
    velocity = (np.cross(np.array([0.2, 0.1, -0.3]), normal)
                + 0.3 * tangent + (1.2 + 0.25 * potential)[..., None] * normal)
    u, v, w = (np.sum(velocity * basis, axis=-1) for basis in (east, north, normal))
    scale = 0.4
    actual = _shell_moments(lat, lon, u, v, w, 1., scale, 8, 1, horizontal=True,
                            kernel_relationship=relationship, kernel="heat")
    directions, values, gradient, gradw = spectral_shell_fields(lat, lon, u, v, w, radius=1., lmax=8)
    targets = directions.reshape(-1, 3)
    time = scale**2 * (2 if relationship == "matched" else 1)
    for row, col in ((12, 31), (24, 50)):
        origin = directions[row, col]
        moments = heat_fiber_moments(np.clip(targets @ origin, -1, 1), time)
        reference = _group_increment_shell(
            origin, values[row, col], targets, values.reshape(-1, 3),
            gradient.reshape(-1, 3, 3), gradw.reshape(-1, 3),
            cc_weights(len(lat), len(lon)).ravel(), radius=1., heat_time=None,
            mollifier_scale=scale, atmosphere="deep", fiber_tolerance=1e-9,
            fiber_moments=moments, decomposition=True,
        )
        for name in ("horizontal_total", "horizontal_isotropic", "horizontal_mixed",
                     "structure_horizontal", "structure_vertical"):
            key = "horizontal" if name == "horizontal_total" else name
            assert actual[name][row, col] == pytest.approx(reference[key], abs=5e-5)


@pytest.mark.parametrize("kernel", ["gaussian", "heat"])
def test_increment_uses_selected_kernel(kernel):
    lat, lon, _, _, _ = grid(17, 32)
    field = np.broadcast_to(np.sin(lat[:, None])**2, (len(lat), len(lon)))
    radial = np.array([0.8, 1., 1.2])[:, None, None] * field
    zero = np.zeros_like(radial)
    args = (lat, lon, [2.4, 2.2, 2.], [150., 200., 250.], [0.24, 0.32, 0.39], 1.1,
            zero, zero, radial, 0.4)
    result = calculate_increment(*args, lmax=8, kernel=kernel)
    mollifier = calculate_increment(*args, lmax=8, kernel="mollifier")
    assert np.isfinite(result).all()
    assert np.max(np.abs(result - mollifier)) > 1e-5


@pytest.mark.parametrize("flow", ["divergence", "rotation", "strain"])
def test_increment_pure_tangent_flows_match_pairwise(flow):
    lat, lon, normal, east, north = grid(49, 96)
    axis = np.array([0.3, -0.5, 0.7])
    if flow == "divergence":
        vector = axis - np.sum(axis * normal, axis=-1)[..., None] * normal
    elif flow == "rotation":
        vector = np.cross(axis, normal)
    else:
        scalar = normal[..., 0] * normal[..., 2]
        vector = np.stack((normal[..., 2], np.zeros_like(scalar), normal[..., 0]), axis=-1)
        vector -= 2 * scalar[..., None] * normal
    u, v = (np.sum(vector * basis, axis=-1) for basis in (east, north))
    w = np.zeros_like(u)
    actual = _shell_moments(lat, lon, u, v, w, 1., 0.7, 8, 1, horizontal=True)
    direction, velocity, grad, gradw = spectral_shell_fields(lat, lon, u, v, w, radius=1., lmax=8)
    for row, col in ((0, 0), (12, 31), (24, 50)):
        reference = group_increment_shell(
            direction[row, col], velocity[row, col], direction.reshape(-1, 3), velocity.reshape(-1, 3),
            grad.reshape(-1, 3, 3), gradw.reshape(-1, 3), cc_weights(len(lat), len(lon)).ravel(),
            radius=1., mollifier_scale=0.7, decomposition=True)
        for name in ("horizontal_total", "horizontal_isotropic", "horizontal_mixed",
                     "structure_horizontal", "structure_vertical"):
            key = "horizontal" if name == "horizontal_total" else name
            assert actual[name][row, col] == pytest.approx(reference[key], abs=5e-5)


def test_increment_cubic_radial_moment_is_dealiased():
    degree = 8
    lat, lon, _, _, _ = grid(degree + 2, 2 * degree + 1)
    coefficient = np.zeros(degree + 1)
    coefficient[-1] = 1
    w = np.broadcast_to(np.polynomial.legendre.legval(np.sin(lat[:, None]), coefficient),
                        (len(lat), len(lon)))
    zero = np.zeros_like(w)
    result = _shell_moments(lat, lon, zero, zero, w, 1., 0.7, degree, 1, horizontal=False)
    square = np.polynomial.legendre.legmul(coefficient, coefficient)
    cube = np.polynomial.legendre.legmul(square, coefficient)
    response = _response(0.7, 3 * degree, "increment")[:degree + 1]
    fw = response[degree] * w
    fw2 = np.polynomial.legendre.legval(np.sin(lat[:, None]), square[:degree + 1] * response)
    fw3 = np.polynomial.legendre.legval(np.sin(lat[:, None]), cube[:degree + 1] * response)
    expected = fw3 - 3 * w * fw2 + 3 * w**2 * fw - w**3
    np.testing.assert_allclose(result["flux_normal"], expected, rtol=0, atol=3e-13)
    naive_fw3 = _filter_spin((w**3)[None], 0, response, lat, lon, degree, 1)[0]
    assert np.max(np.abs(naive_fw3 - fw3)) > 1e-5
    truncated = _shell_moments(lat, lon, zero, zero, w, 1., 0.7, degree, 1,
                               horizontal=False, output_lmax=4)
    low_fw2 = np.polynomial.legendre.legval(np.sin(lat[:, None]), square[:5] * response[:5])
    low_fw3 = np.polynomial.legendre.legval(np.sin(lat[:, None]), cube[:5] * response[:5])
    np.testing.assert_allclose(truncated["flux_normal"], low_fw3 - 3 * w * low_fw2 - w**3,
                               rtol=0, atol=3e-13)


def test_increment_output_bandwidth_is_independent_of_input_projection():
    lat, lon, _, _, _ = grid(17, 32)
    mu = np.sin(lat[:, None])
    coefficient = np.zeros(7)
    coefficient[6] = 1.
    field = np.broadcast_to(np.polynomial.legendre.legval(mu, coefficient), (len(lat), len(lon)))
    factors = np.array([0.8, 1., 1.2])[:, None, None]
    radial = factors * field
    zero = np.zeros_like(radial)
    args = (lat, lon, [2.2, 2.1, 2.], [150., 200., 250.], [1., 1., 1.], 1.,
            zero, zero, radial, 0.7)
    default = calculate_increment(*args, lmax=6)
    explicit = calculate_increment(*args, lmax=6, output_lmax=6)
    narrow = calculate_increment(*args, lmax=6, output_lmax=2)
    np.testing.assert_array_equal(default, explicit)
    assert np.max(np.abs(narrow - default)) > 1e-5
    full_moments = _shell_moments(lat, lon, zero[1], zero[1], radial[1], 2.1, 0.7, 6, 1,
                                  horizontal=False)
    narrow_moments = _shell_moments(lat, lon, zero[1], zero[1], radial[1], 2.1, 0.7, 6, 1,
                                    horizontal=False, output_lmax=2)
    np.testing.assert_array_equal(narrow_moments["velocity"], full_moments["velocity"])
    assert np.max(np.abs(narrow_moments["structure_vertical"] - full_moments["structure_vertical"])) > 1e-5


def test_increment_output_bandwidth_does_not_limit_final_transfer_degree():
    """Compare the degree-18 transfer with the discrete radial polynomial reference."""
    lat, lon, _, _, _ = grid(49, 96)
    coefficient = np.zeros(7)
    coefficient[6] = 1.
    field = np.broadcast_to(np.polynomial.legendre.legval(np.sin(lat[:, None]), coefficient),
                            (len(lat), len(lon)))
    radial = np.array([0.3, 1., 1.8])[:, None, None] * field
    zero = np.zeros_like(radial)
    transfer = calculate_increment(lat, lon, [2.2, 2.1, 2.], [150., 200., 250.], [1., 1., 1.], 1.,
                                   zero, zero, radial, 0.7, lmax=6, output_lmax=2)
    degree_eighteen = np.zeros(19)
    degree_eighteen[18] = 1.
    basis = np.polynomial.legendre.legval(np.sin(lat[:, None]), degree_eighteen)
    actual = 37 * np.sum(cc_weights(len(lat), len(lon)) * transfer[..., 0] * basis) / (4 * np.pi)
    cube = np.polynomial.legendre.legmul(np.polynomial.legendre.legmul(coefficient, coefficient),
                                         coefficient)
    radial_derivative = -(1.8 - 0.3) / 100
    cubic_derivative = -(1.8**3 - 0.3**3) / 100
    expected = (cubic_derivative - 3 * radial_derivative) * cube[18] / 4
    assert abs(expected) > 1e-5
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


def test_paired_benchmark_saves_both_decompositions(tmp_path, monkeypatch):
    lat, lon, _, _, _ = grid(17, 32)
    shape = (1, 3, len(lat), len(lon))
    coordinates = {"time": [np.datetime64("2020-09-01")], "pressure": [150., 200., 250.],
                   "latitude": np.rad2deg(lat), "longitude": np.rad2deg(lon)}
    dimensions = ("time", "pressure", "latitude", "longitude")
    source, reference, output = tmp_path / "input.nc", tmp_path / "reference.nc", tmp_path / "output.nc"
    xr.Dataset({"u": (dimensions, np.zeros(shape)), "v": (dimensions, np.zeros(shape)),
                "w": (dimensions, np.ones(shape))}, coords=coordinates).to_netcdf(source)
    components = ["total", "horizontal_isotropic", "horizontal_deviatoric", "vertical_normal", "mixed"]
    xr.Dataset({"transfer": (("formulation", "latitude", "longitude", "component"),
                             np.zeros((2, len(lat), len(lon), 5)))},
               coords={"formulation": ["increment", "les"], "latitude": coordinates["latitude"] + 1e-14,
                       "longitude": coordinates["longitude"], "component": components},
               attrs={"source": str(source), "time_utc": "2020-09-01", "pressure_pa": 20000.,
                      "g_support_radius_m": 16000000., "normalization": "none"}).to_netcdf(reference)
    monkeypatch.setattr("sys.argv", ["benchmark", "--input", str(source), "--reference", str(reference),
                                    "--output", str(output), "--lmax", "6", "--support-km", "16000"])
    benchmark_paired()
    with xr.open_dataset(output) as result:
        assert result.transfer.shape == (2, len(lat), len(lon), 5)
        assert result.attrs["increment_product_analysis_lmax"] == 18
        np.testing.assert_allclose(result.transfer.values, 0, atol=1e-15, rtol=0)
    assert output.with_suffix(".json").exists()
    with pytest.raises(FileExistsError):
        benchmark_paired()
    validation = tmp_path / "origins.json"
    monkeypatch.setattr("sys.argv", ["validate", "--input", str(source), "--harmonic", str(output),
                                    "--output", str(validation), "--chunk-size", "37"])
    validate_origins()
    report = json.loads(validation.read_text())
    assert len(report["origins"]) == 6
    for origin in report["origins"]:
        np.testing.assert_allclose(origin["pairwise"], 0, atol=1e-14, rtol=0)
    les_validation = tmp_path / "les-origins.json"
    monkeypatch.setattr("sys.argv", ["validate-les", "--input", str(source), "--harmonic", str(output),
                                    "--output", str(les_validation), "--chunk-size", "37"])
    validate_les_origins()
    for origin in json.loads(les_validation.read_text())["origins"]:
        np.testing.assert_allclose(origin["pairwise"], 0, atol=1e-14, rtol=0)
    unreferenced = tmp_path / "unreferenced.nc"
    monkeypatch.setattr("sys.argv", ["benchmark", "--input", str(source), "--output", str(unreferenced),
                                    "--lmax", "6", "--support-km", "16000"])
    benchmark_paired()
    report = json.loads(unreferenced.with_suffix(".json").read_text())
    assert "reference" not in report
    with xr.open_dataset(unreferenced) as result:
        assert result.transfer.shape == (2, len(lat), len(lon), 5)


@pytest.mark.parametrize(("option", "dtype"), [([], np.float32), (["--output-dtype", "float64"], np.float64)])
def test_paired_benchmark_output_precision(tmp_path, monkeypatch, option, dtype):
    lat, lon, _, _, _ = grid(17, 32)
    shape = (1, 3, len(lat), len(lon))
    coordinates = {"time": [np.datetime64("2020-09-01")], "pressure": [150., 200., 250.],
                   "latitude": np.rad2deg(lat), "longitude": np.rad2deg(lon)}
    dimensions = ("time", "pressure", "latitude", "longitude")
    source, reference, output = tmp_path / "input.nc", tmp_path / "reference.nc", tmp_path / "output.nc"
    xr.Dataset({name: (dimensions, np.zeros(shape)) for name in ("u", "v", "w")},
               coords=coordinates).to_netcdf(source)
    result_shape = (len(lat), len(lon), 5)
    value = 1.000000000123
    increment = np.full(result_shape, value)
    les = np.full(result_shape, -value)
    monkeypatch.setattr("experiments.group_filter.benchmark_harmonic_paired.calculate_increment",
                        lambda *args, **kwargs: increment)
    monkeypatch.setattr("experiments.group_filter.benchmark_harmonic_paired.calculate_les",
                        lambda *args, **kwargs: (les, None, None))
    components = ["total", "horizontal_isotropic", "horizontal_deviatoric", "vertical_normal", "mixed"]
    xr.Dataset({"transfer": (("formulation", "latitude", "longitude", "component"),
                             np.zeros((2, *result_shape)))},
               coords={"formulation": ["increment", "les"], "latitude": coordinates["latitude"],
                       "longitude": coordinates["longitude"], "component": components},
               attrs={"source": str(source), "time_utc": "2020-09-01", "pressure_pa": 20000.,
                      "g_support_radius_m": 16000000., "normalization": "none"}).to_netcdf(reference)
    monkeypatch.setattr("sys.argv", ["benchmark", "--input", str(source), "--reference", str(reference),
                                    "--output", str(output), "--lmax", "6", "--support-km", "16000", *option])
    benchmark_paired()
    with xr.open_dataset(output) as saved:
        assert saved.transfer.dtype == dtype
        assert saved.attrs["transfer_output_dtype"] == np.dtype(dtype).name
        np.testing.assert_array_equal(saved.transfer.values, np.stack((increment, les)).astype(dtype))
        np.testing.assert_array_equal(saved.latitude.values, coordinates["latitude"])
        np.testing.assert_array_equal(saved.longitude.values, coordinates["longitude"])
    report = json.loads(output.with_suffix(".json").read_text())
    assert report["transfer_output_dtype"] == np.dtype(dtype).name
    assert report["max_absolute_difference"][0][0] == value


def test_paired_benchmark_rejects_float32_overflow(tmp_path, monkeypatch):
    lat, lon, _, _, _ = grid(17, 32)
    shape = (1, 3, len(lat), len(lon))
    dimensions = ("time", "pressure", "latitude", "longitude")
    coords = {"time": [np.datetime64("2020-09-01")], "pressure": [150., 200., 250.],
              "latitude": np.rad2deg(lat), "longitude": np.rad2deg(lon)}
    source, output = tmp_path / "input.nc", tmp_path / "output.nc"
    xr.Dataset({name: (dimensions, np.zeros(shape)) for name in ("u", "v", "w")},
               coords=coords).to_netcdf(source)
    values = np.full((len(lat), len(lon), 5), float(np.finfo(np.float32).max)*2)
    monkeypatch.setattr("experiments.group_filter.benchmark_harmonic_paired.calculate_increment",
                        lambda *args, **kwargs: values)
    monkeypatch.setattr("experiments.group_filter.benchmark_harmonic_paired.calculate_les",
                        lambda *args, **kwargs: (values, None, None))
    monkeypatch.setattr("sys.argv", ["benchmark", "--input", str(source), "--output", str(output), "--lmax", "6"])
    with pytest.raises(OverflowError, match="float32 range"):
        benchmark_paired()
    assert not output.exists()


def test_matched_benchmark_records_both_methods(tmp_path, monkeypatch):
    lat, lon, _, _, _ = grid(17, 32)
    shape = (1, 3, len(lat), len(lon))
    coordinates = {"time": [np.datetime64("2020-09-01")], "pressure": [150., 200., 250.],
                   "latitude": np.rad2deg(lat), "longitude": np.rad2deg(lon)}
    dimensions = ("time", "pressure", "latitude", "longitude")
    source, output = tmp_path / "input.nc", tmp_path / "comparison.nc"
    xr.Dataset({"u": (dimensions, np.zeros(shape)), "v": (dimensions, np.zeros(shape)),
                "w": (dimensions, np.ones(shape))}, coords=coordinates).to_netcdf(source)
    monkeypatch.setattr("sys.argv", ["benchmark", "--input", str(source), "--output", str(output),
                                    "--lmax", "6", "--support-km", "16000"])
    benchmark_matched()
    with xr.open_dataset(output) as result:
        assert result.harmonic_transfer.shape == result.fft_transfer.shape == (2, len(lat), len(lon), 5)
        assert result.fft_kernel_mass.shape == (2, len(lat), len(lon))
        assert result.attrs["horizontal_derivatives"] == "spectral"
    assert output.with_suffix(".json").exists()


def test_resolution_benchmark_compares_total_and_ring_references(tmp_path, monkeypatch):
    lat, lon, _, _, _ = grid(17, 32)
    shape = (1, 3, len(lat), len(lon))
    coordinates = {"time": [np.datetime64("2020-09-01")], "pressure": [150., 200., 250.],
                   "latitude": np.rad2deg(lat), "longitude": np.rad2deg(lon)}
    dimensions = ("time", "pressure", "latitude", "longitude")
    source, total, rings, output = (tmp_path / name for name in
                                    ("input.nc", "total.nc", "rings.nc", "result.nc"))
    xr.Dataset({"u": (dimensions, np.zeros(shape)), "v": (dimensions, np.zeros(shape)),
                "w": (dimensions, np.ones(shape))}, coords=coordinates).to_netcdf(source)
    components = ["total", "horizontal_isotropic", "horizontal_deviatoric", "vertical_normal", "mixed"]
    total_coords = {"time": coordinates["time"], "pressure": [20000.], "mollifier_scale": [0.6],
                    "formulation": ["increment", "les"], "component": ["total"],
                    "latitude": coordinates["latitude"], "longitude": coordinates["longitude"],
                    "g_support_radius_m": (("pressure", "mollifier_scale"), [[16000000.]])}
    xr.Dataset({"transfer": (("time", "pressure", "mollifier_scale", "formulation", "component",
                              "latitude", "longitude"), np.zeros((1, 1, 1, 2, 1, len(lat), len(lon))))},
               coords=total_coords, attrs={"velocity_source": str(source), "normalization": "none"}).to_netcdf(total)
    rows = np.array([0, 4, 8, 12, 16])
    xr.Dataset({"transfer": (("formulation", "latitude", "longitude", "component"),
                             np.zeros((2, len(rows), len(lon), 5)))},
               coords={"formulation": ["increment", "les"], "latitude": coordinates["latitude"][rows],
                       "longitude": coordinates["longitude"], "component": components},
               attrs={"source": str(source), "g_support_radius_km": 16000}).to_netcdf(rings)
    monkeypatch.setattr("sys.argv", ["benchmark", "--input", str(source), "--total-reference", str(total),
                                    "--ring-reference", str(rings), "--output", str(output),
                                    "--lmax", "6", "--support-km", "16000"])
    benchmark_resolution()
    with xr.open_dataset(output) as result:
        assert result.transfer.shape == (2, len(lat), len(lon), 5)
    report = json.loads(output.with_suffix(".json").read_text())
    assert len(report["ring_latitudes_degrees"]) == len(rows)
    np.testing.assert_allclose(report["ring_component_max_abs_difference"], 0, atol=1e-14, rtol=0)
    region, regional_output = tmp_path / "region.nc", tmp_path / "regional-result.nc"
    cols = np.array([4, 8, 12])
    xr.Dataset({"transfer": (("g_support_radius", "formulation", "latitude", "longitude", "component"),
                             np.zeros((1, 2, len(rows), len(cols), 5)))},
               coords={"g_support_radius": [16000000.], "formulation": ["increment", "les"],
                       "latitude": coordinates["latitude"][rows], "longitude": coordinates["longitude"][cols],
                       "component": components, "time": np.datetime64("2020-09-01")},
               attrs={"source": str(source)}).to_netcdf(region)
    monkeypatch.setattr("sys.argv", ["benchmark", "--input", str(source), "--total-reference", str(total),
                                    "--ring-reference", str(region), "--output", str(regional_output),
                                    "--lmax", "6", "--support-km", "16000"])
    benchmark_resolution()
    report = json.loads(regional_output.with_suffix(".json").read_text())
    assert report["ring_longitude_count"] == len(cols)
    np.testing.assert_allclose(report["ring_component_max_abs_difference"], 0, atol=1e-14, rtol=0)

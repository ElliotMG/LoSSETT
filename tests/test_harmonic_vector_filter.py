from functools import partial
import json

import ducc0
import numpy as np
import pytest
import xarray as xr

from experiments.group_filter.benchmark_harmonic_les import main as benchmark_les
from experiments.group_filter.fft_les_filter import reconstruct_les
from lossett.calc.harmonic_derivatives import spectral_shell_fields
from lossett.calc.harmonic_les_filter import calculate_les
from experiments.group_filter.harmonic_les_grid_refinement import main as grid_refinement
from lossett.calc.harmonic_vector_filter import (
    _gaussian_scalar_multipliers, _response, filter_tensor, filter_velocity, filter_velocity_product,
)
from lossett.calc.group_filter import group_filter_shell
from lossett.filtering.group_kernels import (
    _mollifier_scalar_multipliers, _mollifier_spectral_coefficients, heat_fiber_moments,
)


def grid(nlat=65, nlon=128):
    latitude = np.linspace(-np.pi / 2, np.pi / 2, nlat)
    longitude = 0.37 + np.arange(nlon) * 2 * np.pi / nlon
    lat, lon = np.meshgrid(latitude, longitude, indexing="ij")
    normal = np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)
    east = np.stack((-np.sin(lon), np.cos(lon), np.zeros_like(lon)), axis=-1)
    north = np.stack((-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)), axis=-1)
    return latitude, longitude, normal, east, north


def velocity(normal, east, north):
    field = np.array([0.3, -0.5, 0.4]) + np.cross(np.array([0.2, 0.1, -0.3]), normal)
    return (np.sum(field * east, axis=-1), np.sum(field * north, axis=-1),
            1.2 + np.sum(field * normal, axis=-1))


def cc_weights(nlat, nlon):
    intervals = nlat - 1
    theta = np.pi * np.arange(nlat) / intervals
    weights = np.empty(nlat)
    weights[0] = weights[-1] = 1 / (intervals**2 - 1)
    interior = np.ones(intervals - 1)
    for k in range(1, intervals // 2):
        interior -= 2 * np.cos(2 * k * theta[1:-1]) / (4 * k * k - 1)
    interior -= np.cos(intervals * theta[1:-1]) / (intervals**2 - 1)
    weights[1:-1] = 2 * interior / intervals
    return np.broadcast_to(weights[:, None] * 2 * np.pi / nlon, (nlat, nlon))


@pytest.mark.parametrize("kernel", ["mollifier", "gaussian", "heat"])
def test_harmonic_velocity_and_matched_composition(kernel):
    lat, lon, normal, east, north = grid(33, 64)
    u, v, w = velocity(normal, east, north)
    scale, degree = 0.7, 24
    if kernel == "mollifier":
        multiplier = _mollifier_scalar_multipliers(scale, degree)
        assert np.any(multiplier < 0)
        np.testing.assert_allclose(_mollifier_spectral_coefficients(scale, degree),
                                   (2 * np.arange(degree + 1) + 1) * multiplier**2, rtol=0, atol=0)
    elif kernel == "gaussian":
        multiplier = _gaussian_scalar_multipliers(scale, degree)
    else:
        degrees = np.arange(degree + 1)
        multiplier = np.exp(-scale**2 * degrees * (degrees + 1))
    filtered = filter_velocity(lat, lon, u, v, w, scale, lmax=degree, kernel=kernel)
    np.testing.assert_allclose(filtered[0], multiplier[1] * u, atol=2e-13)
    np.testing.assert_allclose(filtered[1], multiplier[1] * v, atol=2e-13)
    np.testing.assert_allclose(filtered[2], 1.2 + multiplier[1] * (w - 1.2), atol=2e-13)
    twice = filter_velocity(lat, lon, *filtered, scale, lmax=degree, kernel=kernel)
    matched = filter_velocity(lat, lon, u, v, w, scale, lmax=degree, kind="increment", kernel=kernel)
    np.testing.assert_allclose(twice, matched, atol=3e-13)


@pytest.mark.parametrize("kernel", ["gaussian", "heat"])
def test_harmonic_truncated_kernel_response_and_composition(kernel):
    scale, cutoff, degree = 0.4, 2., 20
    nodes, weights = np.polynomial.legendre.leggauss(600)
    theta = scale * cutoff * (nodes + 1)
    profile = (np.exp(-(theta / (2 * scale))**2) if kernel == "gaussian"
               else heat_fiber_moments(np.cos(theta), scale**2)[0])
    weighted = weights * np.sin(theta) * profile
    expected = weighted @ np.polynomial.legendre.legvander(np.cos(theta), degree)
    expected /= expected[0]
    h = _response(scale, degree, "les", kernel, cutoff_multiplier=cutoff)
    g = _response(scale, degree, "increment", kernel, cutoff_multiplier=cutoff)
    np.testing.assert_allclose(h, expected, rtol=0, atol=2e-12)
    np.testing.assert_allclose(g, expected**2, rtol=0, atol=4e-12)
    lat, lon, normal, east, north = grid(33, 64)
    u, v, w = velocity(normal, east, north)
    filtered = filter_velocity(lat, lon, u, v, w, scale, lmax=degree, kernel=kernel,
                               cutoff_multiplier=cutoff)
    twice = filter_velocity(lat, lon, *filtered, scale, lmax=degree, kernel=kernel,
                            cutoff_multiplier=cutoff)
    matched = filter_velocity(lat, lon, u, v, w, scale, lmax=degree, kind="increment",
                              kernel=kernel, cutoff_multiplier=cutoff)
    np.testing.assert_allclose(twice, matched, atol=3e-13)


@pytest.mark.parametrize("scale,cutoff", [(0.02, 2.), (0.2, 0.5), (0.7, 2.)])
def test_truncated_heat_response_matches_endpoint_quadrature(scale, cutoff):
    degree = 160
    upper = min(2 * scale * cutoff, np.pi)
    nodes, weights = np.polynomial.legendre.leggauss(600)
    theta = upper * (nodes + 1) / 2
    profile = heat_fiber_moments(np.cos(theta), scale**2)[0]
    weighted = weights * np.sin(theta) * profile
    expected = weighted @ np.polynomial.legendre.legvander(np.cos(theta), degree)
    expected /= expected[0]
    actual = _response(scale, degree, "les", "heat", cutoff_multiplier=cutoff)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-12)


@pytest.mark.parametrize("scale", [0.02, 0.2, 0.7])
def test_gaussian_response_matches_independent_quadrature(scale):
    degree = 160
    nodes, weights = np.polynomial.legendre.leggauss(600)
    cutoff = min(10 * scale, np.pi)
    theta = cutoff * (nodes + 1) / 2
    weighted = weights * np.sin(theta) * np.exp(-(theta / (2 * scale))**2)
    expected = weighted @ np.polynomial.legendre.legvander(np.cos(theta), degree)
    expected /= expected[0]
    np.testing.assert_allclose(
        _gaussian_scalar_multipliers(scale, degree, cutoff_multiplier=5.), expected, rtol=0, atol=2e-13,
    )


@pytest.mark.parametrize("cutoff_multiplier", [None, 2., 4.])
def test_gaussian_response_uses_requested_full_or_truncated_support(cutoff_multiplier):
    scale, degree = 0.4, 20
    nodes, weights = np.polynomial.legendre.leggauss(600)
    cutoff = np.pi if cutoff_multiplier is None else min(2 * scale * cutoff_multiplier, np.pi)
    theta = cutoff * (nodes + 1) / 2
    weighted = weights * np.sin(theta) * np.exp(-(theta / (2 * scale))**2)
    expected = weighted @ np.polynomial.legendre.legvander(np.cos(theta), degree)
    expected /= expected[0]
    np.testing.assert_allclose(
        _gaussian_scalar_multipliers(scale, degree, cutoff_multiplier=cutoff_multiplier),
        expected, rtol=0, atol=2e-13,
    )


def test_full_sphere_gaussian_response_resolves_narrow_kernel():
    scale, degree = 1e-4, 20
    nodes, weights = np.polynomial.legendre.leggauss(600)
    theta = 12 * scale * (nodes + 1)
    weighted = weights * np.sin(theta) * np.exp(-(theta / (2 * scale))**2)
    expected = weighted @ np.polynomial.legendre.legvander(np.cos(theta), degree)
    expected /= expected[0]
    np.testing.assert_allclose(
        _gaussian_scalar_multipliers(scale, degree, cutoff_multiplier=None),
        expected, rtol=0, atol=2e-13,
    )


def test_gaussian_response_rejects_unresolvable_scale():
    with pytest.raises(ArithmeticError, match="normalization"):
        _gaussian_scalar_multipliers(1e-200, 8)


@pytest.mark.parametrize("cutoff_multiplier", [0., -1., np.nan, np.inf])
def test_gaussian_response_rejects_invalid_cutoff_multiplier(cutoff_multiplier):
    with pytest.raises(ValueError, match="cutoff"):
        _gaussian_scalar_multipliers(0.2, 4, cutoff_multiplier=cutoff_multiplier)


def test_gaussian_velocity_and_tensor_use_the_same_response():
    lat, lon, normal, east, north = grid(33, 64)
    u, v, w = velocity(normal, east, north)
    scale, degree = 0.2, 24
    response = _gaussian_scalar_multipliers(scale, degree, cutoff_multiplier=None)
    filtered = filter_velocity(lat, lon, u, v, w, scale, lmax=degree, kernel="gaussian")
    np.testing.assert_allclose(filtered[0], response[1] * u, atol=2e-13)
    np.testing.assert_allclose(filtered[1], response[1] * v, atol=2e-13)
    np.testing.assert_allclose(filtered[2], 1.2 + response[1] * (w - 1.2), atol=2e-13)
    matrix = np.array([[2., 0.3, -0.5], [0.3, 0.4, 0.2], [-0.5, 0.2, -0.6]])
    tensor = np.broadcast_to(matrix, (len(lat), len(lon), 3, 3))
    expected = np.trace(matrix) / 3 * np.eye(3) + response[2] * (matrix - np.trace(matrix) / 3 * np.eye(3))
    actual = filter_tensor(lat, lon, tensor, scale, lmax=degree, kernel="gaussian")
    np.testing.assert_allclose(actual, np.broadcast_to(expected, actual.shape), rtol=0, atol=2e-13)


@pytest.mark.parametrize("kind", ["les", "increment"])
def test_heat_velocity_uses_group_heat_response(kind):
    lat, lon, normal, east, north = grid(33, 64)
    u, v, w = velocity(normal, east, north)
    scale, degree = 0.4, 24
    response = np.exp(-(scale**2) * 2)
    if kind == "increment":
        response **= 2
    filtered = filter_velocity(lat, lon, u, v, w, scale, lmax=degree, kind=kind, kernel="heat")
    np.testing.assert_allclose(filtered[0], response * u, atol=2e-13)
    np.testing.assert_allclose(filtered[1], response * v, atol=2e-13)
    np.testing.assert_allclose(filtered[2], 1.2 + response * (w - 1.2), atol=2e-13)


@pytest.mark.parametrize("kernel", ["gaussian", "heat"])
def test_noncompact_harmonic_scale_can_exceed_mollifier_limit(kernel):
    lat, lon, normal, east, north = grid(17, 32)
    u, v, w = velocity(normal, east, north)
    result = filter_velocity(lat, lon, u, v, w, 2., lmax=8, kernel=kernel)
    assert np.isfinite(result).all()


@pytest.mark.parametrize("kernel", ["gaussian", "heat"])
def test_harmonic_les_uses_selected_kernel(kernel):
    lat, lon, normal, east, north = grid(17, 32)
    u, v, w = velocity(normal, east, north)
    factors = np.array([0.8, 1., 1.2])[:, None, None]
    scale, degree = 0.25, 8
    _, vectors, _ = calculate_les(
        lat, lon, [2.4, 2.2, 2.], [150., 200., 250.], [0.24, 0.32, 0.39], 1.1,
        factors * u, factors * v, factors * w, scale, lmax=degree, kernel=kernel,
    )
    if kernel == "gaussian":
        response = _gaussian_scalar_multipliers(scale, degree, cutoff_multiplier=None)[1]
    else:
        response = np.exp(-2 * scale**2)
    expected = (response * u[..., None] * east + response * v[..., None] * north
                + (1.2 + response * (w - 1.2))[..., None] * normal)
    np.testing.assert_allclose(vectors, factors[..., None] * expected, rtol=0, atol=3e-13)


def test_harmonic_velocity_agrees_with_pairwise_group_filter():
    lat, lon, normal, east, north = grid()
    u, v, w = velocity(normal, east, north)
    potential = normal[..., 0] * normal[..., 2]
    gradient = np.stack((normal[..., 2], np.zeros_like(potential), normal[..., 0]), axis=-1)
    gradient -= 2 * potential[..., None] * normal
    degree_two = gradient + np.cross(normal, gradient)
    u = u + np.sum(degree_two * east, axis=-1)
    v = v + np.sum(degree_two * north, axis=-1)
    w = w + potential
    original = u[..., None] * east + v[..., None] * north + w[..., None] * normal
    filtered = filter_velocity(lat, lon, u, v, w, 0.7, lmax=30)
    actual = filtered[0][..., None] * east + filtered[1][..., None] * north + filtered[2][..., None] * normal
    tensor = original[..., :, None] * original[..., None, :]
    weights = cc_weights(len(lat), len(lon))
    for row, col in ((0, 0), (12, 31), (32, 90), (64, 0)):
        reference = group_filter_shell(
            normal[row, col], normal.reshape(-1, 3), original.reshape(-1, 3),
            tensor.reshape(-1, 3, 3), weights.ravel(), mollifier_scale=0.7)
        np.testing.assert_allclose(actual[row, col], reference["vector"], rtol=0, atol=2e-5)


def test_harmonic_filter_rejects_nonphysical_polar_data():
    lat, lon, normal, east, north = grid(17, 32)
    u, v, w = velocity(normal, east, north)
    w[0, 0] += 1
    with pytest.raises(ValueError, match="polar velocity"):
        filter_velocity(lat, lon, u, v, w, 0.7, lmax=10)


def test_harmonic_filter_preserves_signed_h_response():
    lat, lon, _, _, _ = grid(33, 64)
    coefficient = np.zeros(6)
    coefficient[-1] = 1
    radial = np.broadcast_to(np.polynomial.legendre.legval(np.sin(lat[:, None]), coefficient),
                             (len(lat), len(lon)))
    zero = np.zeros_like(radial)
    response = _mollifier_scalar_multipliers(0.7, 24)[5]
    assert response < 0
    actual = filter_velocity(lat, lon, zero, zero, radial, 0.7, lmax=24)[2]
    np.testing.assert_allclose(actual, response * radial, rtol=0, atol=1e-13)


@pytest.mark.parametrize("kind", ["les", "increment"])
def test_harmonic_tensor_constant_cartesian_modes(kind):
    lat, lon, _, _, _ = grid(33, 64)
    matrix = np.array([[2., 0.3, -0.5], [0.3, 0.4, 0.2], [-0.5, 0.2, -0.6]])
    tensor = np.broadcast_to(matrix, (len(lat), len(lon), 3, 3))
    response = _mollifier_scalar_multipliers(0.7, 24)[2]
    if kind == "increment":
        response **= 2
    expected = np.trace(matrix) / 3 * np.eye(3) + response * (matrix - np.trace(matrix) / 3 * np.eye(3))
    actual = filter_tensor(lat, lon, tensor, 0.7, lmax=24, kind=kind)
    np.testing.assert_allclose(actual, np.broadcast_to(expected, actual.shape), rtol=0, atol=2e-13)


def test_harmonic_tensor_matches_pairwise_and_composition():
    lat, lon, normal, east, north = grid()
    u, v, w = velocity(normal, east, north)
    original = u[..., None] * east + v[..., None] * north + w[..., None] * normal
    tensor = original[..., :, None] * original[..., None, :]
    filtered = filter_tensor(lat, lon, tensor, 0.7, lmax=30)
    twice = filter_tensor(lat, lon, filtered, 0.7, lmax=30)
    matched = filter_tensor(lat, lon, tensor, 0.7, lmax=30, kind="increment")
    np.testing.assert_allclose(twice, matched, rtol=0, atol=4e-13)
    weights = cc_weights(len(lat), len(lon))
    for row, col in ((0, 0), (12, 31), (32, 90), (64, 0)):
        reference = group_filter_shell(
            normal[row, col], normal.reshape(-1, 3), original.reshape(-1, 3),
            tensor.reshape(-1, 3, 3), weights.ravel(), mollifier_scale=0.7)
        np.testing.assert_allclose(filtered[row, col], reference["tensor"], rtol=0, atol=5e-5)


def test_harmonic_tensor_rejects_nonphysical_inputs():
    lat, lon, _, _, _ = grid(17, 32)
    tensor = np.broadcast_to(np.eye(3), (len(lat), len(lon), 3, 3)).copy()
    tensor[3, 2, 0, 1] = 1
    with pytest.raises(ValueError, match="symmetric"):
        filter_tensor(lat, lon, tensor, 0.7, lmax=10)
    tensor[3, 2, 0, 1] = 0
    tensor[0, 0, 0, 0] = 2
    with pytest.raises(ValueError, match="polar tensor"):
        filter_tensor(lat, lon, tensor, 0.7, lmax=10)


@pytest.mark.parametrize("kind", ["les", "increment"])
@pytest.mark.parametrize("kernel", ["mollifier", "gaussian", "heat"])
def test_velocity_product_dealiases_before_truncating(kind, kernel):
    degree = 8
    lat, lon, normal, _, _ = grid(degree + 2, 2 * degree + 1)
    coefficients = np.zeros(degree + 1)
    coefficients[-1] = 1
    radial = np.broadcast_to(np.polynomial.legendre.legval(np.sin(lat[:, None]), coefficients),
                             (len(lat), len(lon)))
    zero = np.zeros_like(radial)
    product = np.polynomial.legendre.legmul(coefficients, coefficients)[:degree + 1]
    if kernel == "heat":
        orders = np.arange(degree + 1)
        response = np.exp(-0.7**2 * orders * (orders + 1))
    else:
        multiplier = _mollifier_scalar_multipliers if kernel == "mollifier" else _gaussian_scalar_multipliers
        response = multiplier(0.7, 2 * degree)[:degree + 1]
    if kind == "increment":
        response = response**2
    scalar = np.polynomial.legendre.legval(np.sin(lat[:, None]), product * response)
    expected = scalar[..., None, None] * normal[..., :, None] * normal[..., None, :]
    actual = filter_velocity_product(lat, lon, zero, zero, radial, 0.7, lmax=degree, kind=kind, kernel=kernel)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-13)
    direct = filter_tensor(lat, lon, radial[..., None, None]**2 * normal[..., :, None] * normal[..., None, :],
                           0.7, lmax=degree, kind=kind, kernel=kernel)
    assert np.max(np.abs(direct - expected)) > 1e-5


def test_velocity_product_dealiases_azimuthal_spin_two():
    degree = 8
    lat, lon, normal, east, north = grid(degree + 2, 2 * degree + 1)
    alm = np.zeros((2, (degree + 1) * (degree + 2) // 2), dtype=complex)
    index = degree * (2 * degree + 1 - degree) // 2 + degree
    alm[0, index] = 1.
    horizontal = ducc0.sht.synthesis_2d(alm=alm, spin=1, lmax=degree, geometry="CC",
                                        ntheta=len(lat), nphi=len(lon), phi0=lon[0], nthreads=1)[:, ::-1]
    u, v = horizontal[1], -horizontal[0]
    zero = np.zeros_like(u)
    actual = filter_velocity_product(lat, lon, u, v, zero, 0.7, lmax=degree)
    vector = u[..., None] * east + v[..., None] * north
    naive = filter_tensor(lat, lon, vector[..., :, None] * vector[..., None, :], 0.7, lmax=degree)

    def spin_two(tensor):
        nn = np.einsum("...i,...ij,...j->...", north, tensor, north)
        ee = np.einsum("...i,...ij,...j->...", east, tensor, east)
        ne = np.einsum("...i,...ij,...j->...", north, tensor, east)
        return (nn - ee) / 2 - 1j * ne

    spectrum = np.fft.fft(spin_two(actual), axis=1)
    aliased = np.fft.fft(spin_two(naive), axis=1)
    assert np.max(np.abs(spectrum[:, 1])) < 1e-12
    assert np.max(np.abs(aliased[:, 1])) > 1e-5


def test_harmonic_les_matches_pairwise_tensor_and_analytic_velocity():
    lat, lon, normal, east, north = grid()
    u, v, w = velocity(normal, east, north)
    factors = np.array([0.8, 1., 1.2])[:, None, None]
    fields = (factors * u, factors * v, factors * w)
    radii, pressure, density, gravity = np.array([2.4, 2.2, 2.]), np.array([150., 200., 250.]), \
        np.array([0.24, 0.32, 0.39]), 1.1
    scale, degree = 0.7, 30
    transfer, vectors, tensors = calculate_les(lat, lon, radii, pressure, density, gravity,
                                                *fields, scale, lmax=degree)
    response = _mollifier_scalar_multipliers(scale, degree)[1]
    expected_velocity = (response * u[..., None] * east + response * v[..., None] * north
                         + (1.2 + response * (w - 1.2))[..., None] * normal)
    np.testing.assert_allclose(vectors, factors[..., None] * expected_velocity, rtol=0, atol=3e-13)
    original = u[..., None] * east + v[..., None] * north + w[..., None] * normal
    product = original[..., :, None] * original[..., None, :]
    weights = cc_weights(len(lat), len(lon))
    expected_tensors = tensors.copy()
    origins = ((12, 31), (32, 90), (50, 11))
    for row, col in origins:
        reference = group_filter_shell(
            normal[row, col], normal.reshape(-1, 3), original.reshape(-1, 3),
            product.reshape(-1, 3, 3), weights.ravel(), mollifier_scale=scale)
        expected_tensors[row, col] = reference["tensor"]
        np.testing.assert_allclose(tensors[row, col], reference["tensor"], rtol=0, atol=5e-5)
    expected = reconstruct_les(lat, lon, radii, pressure, density, gravity,
                               factors[..., None] * expected_velocity, expected_tensors,
                               shell_fields=partial(spectral_shell_fields, lmax=degree))
    for row, col in origins:
        np.testing.assert_allclose(transfer[row, col], expected[row, col], rtol=0, atol=3e-5)
    finite, _, _ = calculate_les(lat, lon, radii, pressure, density, gravity,
                                 *fields, scale, lmax=degree, derivatives="finite_difference")
    finite_expected = reconstruct_les(lat, lon, radii, pressure, density, gravity, vectors, tensors)
    np.testing.assert_allclose(finite, finite_expected, rtol=0, atol=1e-14)


def test_harmonic_les_fixed_bandwidth_on_nested_grids():
    pressure, radii, density, gravity = np.array([150., 200., 250.]), np.array([2.4, 2.2, 2.]), \
        np.array([0.24, 0.32, 0.39]), 1.1
    results = []
    for nlat, nlon in ((17, 32), (33, 64)):
        lat, lon, normal, east, north = grid(nlat, nlon)
        u, v, w = velocity(normal, east, north)
        factors = np.array([0.8, 1., 1.2])[:, None, None]
        transfer = calculate_les(lat, lon, radii, pressure, density, gravity,
                                 factors * u, factors * v, factors * w, 0.7, lmax=8)[0]
        results.append(transfer)
    np.testing.assert_allclose(results[0], results[1][::2, ::2], rtol=0, atol=2e-12)


def test_harmonic_les_benchmark_writes_results_and_refuses_overwrite(tmp_path, monkeypatch):
    lat, lon, _, _, _ = grid(17, 32)
    shape = (1, 3, len(lat), len(lon))
    coordinates = {"time": [np.datetime64("2020-09-01")], "pressure": [150., 200., 250.],
                   "latitude": np.rad2deg(lat), "longitude": np.rad2deg(lon)}
    dimensions = ("time", "pressure", "latitude", "longitude")
    source, reference, output = tmp_path / "input.nc", tmp_path / "ref.nc", tmp_path / "output.nc"
    xr.Dataset({"u": (dimensions, np.zeros(shape)), "v": (dimensions, np.zeros(shape)),
                "w": (dimensions, np.ones(shape))}, coords=coordinates).to_netcdf(source)
    components = ["total", "horizontal_isotropic", "horizontal_deviatoric", "vertical_normal", "mixed"]
    xr.Dataset({"transfer": (("formulation", "latitude", "longitude", "component"),
                             np.zeros((2, len(lat), len(lon), 5)))},
               coords={"formulation": ["increment", "les"], "latitude": coordinates["latitude"],
                       "longitude": coordinates["longitude"], "component": components},
               attrs={"source": str(source), "time_utc": "2020-09-01", "pressure_pa": 20000.,
                      "g_support_radius_m": 1000000., "normalization": "none"}).to_netcdf(reference)
    monkeypatch.setattr("sys.argv", ["benchmark", "--input", str(source), "--reference", str(reference),
                                    "--output", str(output), "--lmax", "6"])
    benchmark_les()
    with xr.open_dataset(output) as result:
        assert result.transfer.shape == (len(lat), len(lon), 5)
        assert result.filtered_velocity_product.shape == (len(lat), len(lon), 3, 3)
        assert result.attrs["product_analysis_lmax"] == 12
    assert output.with_suffix(".json").exists()
    with pytest.raises(FileExistsError):
        benchmark_les()
    refinement = tmp_path / "refinement.json"
    monkeypatch.setattr("sys.argv", ["refinement", "--input", str(source), "--harmonic", str(output),
                                    "--output", str(refinement)])
    grid_refinement()
    report = json.loads(refinement.read_text())
    assert report["refined_grid_shape"] == [33, 64]
    assert report["metrics"]["transfer"]["max_abs"] < 1e-14

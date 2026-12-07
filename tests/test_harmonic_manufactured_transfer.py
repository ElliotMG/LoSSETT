import numpy as np
import pytest
from scipy.integrate import quad

from experiments.group_filter.harmonic_increment_filter import calculate_increment
from experiments.group_filter.harmonic_les_filter import calculate_les
from experiments.group_filter.harmonic_les_orientation import calculate_les_with_orientation
from lossett.calc.group_filter import group_filter_shell


def mollifier_response(scale, degree):
    def multiplier(degree):
        def integrand(theta):
            profile = np.exp(-1 / (1 - (theta / (2 * scale))**2))
            return profile * np.sin(theta) * np.polynomial.legendre.Legendre.basis(degree)(np.cos(theta))

        return quad(integrand, 0, 2 * scale, epsabs=1e-13)[0]

    h = np.array([multiplier(order) for order in range(degree + 1)])
    return h / h[0]


def radial_flow_reference(latitude, longitude, pressure, density, gravity, amplitudes, radius, scale):
    """Analytic transfers for w=A(p) sin(latitude), u=v=0."""
    mu = np.broadcast_to(np.sin(latitude)[:, None], (len(latitude), len(longitude)))
    h = mollifier_response(scale, 3)
    g = h**2  # The increment kernel is the convolution H * H.
    p2 = (3 * mu**2 - 1) / 2
    p3 = (5 * mu**3 - 3 * mu) / 2

    amplitude = amplitudes[1]
    radial_rate = -density[1] * gravity * (amplitudes[2] - amplitudes[0]) / (pressure[2] - pressure[0])
    log_density_rate = -density[1] * gravity * (
        np.log(density[2]) - np.log(density[0])
    ) / (pressure[2] - pressure[0])

    stress = amplitude**2 * (1 / 3 + 2 * h[2] * p2 / 3 - (h[1] * mu)**2)
    les_normal = -stress * h[1] * mu * radial_rate

    second = 1 / 3 + 2 * g[2] * p2 / 3 - 2 * g[1] * mu**2 + mu**2
    third = (3 * g[1] * mu / 5 + 2 * g[3] * p3 / 5
             - 3 * mu * (1 / 3 + 2 * g[2] * p2 / 3) + 3 * g[1] * mu**3 - mu**3)
    structure = amplitude**2 * second
    flux = amplitude**3 * third
    flux_rate = (-density[1] * gravity * (amplitudes[2]**3 - amplitudes[0]**3)
                 / (pressure[2] - pressure[0]) * third)
    vertical = -0.25 * (flux_rate + 3 * radial_rate * mu * structure + 2 * flux / radius
                        + log_density_rate * (flux + amplitude * mu * structure))
    mixed = -amplitude * mu * structure / (2 * radius)
    zero = np.zeros_like(mu)
    return (np.stack((les_normal, zero, zero, les_normal, zero), axis=-1),
            np.stack((vertical + mixed, zero, zero, vertical, mixed), axis=-1))


@pytest.mark.parametrize("scale", [0.35, 0.7])
@pytest.mark.parametrize("reverse", [False, True])
def test_radial_flow_analytic_transfers_include_poles(scale, reverse):
    latitude = np.linspace(-np.pi / 2, np.pi / 2, 17)
    longitude = 0.37 + np.arange(32) * 2 * np.pi / 32
    pressure = np.array([1., 2., 3.])
    gravity = 0.8
    density = 1.3 * np.exp(0.1 * (pressure - 2))
    radii = 4.2 + (np.exp(-0.1 * (pressure - 2)) - 1) / (1.3 * gravity * 0.1)
    amplitudes = np.array([0.8, 1.0, 1.2])
    if reverse:
        pressure, radii, density, amplitudes = (
            value[::-1] for value in (pressure, radii, density, amplitudes)
        )
    radial = np.broadcast_to(
        amplitudes[:, None, None] * np.sin(latitude)[None, :, None],
        (3, len(latitude), len(longitude)),
    )
    zero = np.zeros_like(radial)
    les = calculate_les(latitude, longitude, radii, pressure, density, gravity,
                        zero, zero, radial, scale, lmax=8)[0]
    increment = calculate_increment(latitude, longitude, radii, pressure, density, gravity,
                                    zero, zero, radial, scale, lmax=8)
    expected_les, expected_increment = radial_flow_reference(
        latitude, longitude, pressure, density, gravity, amplitudes, radii[1], scale,
    )
    assert np.max(np.abs(expected_les)) > 1e-4
    assert np.max(np.abs(expected_increment[..., 3])) > 1e-4
    assert np.max(np.abs(expected_increment[..., 4])) > 1e-4
    # The independent quadrature is more accurate than the degree-8 filter response.
    np.testing.assert_allclose(les, expected_les, rtol=0, atol=1e-10)
    np.testing.assert_allclose(increment, expected_increment, rtol=0, atol=1e-10)


def test_shallow_boussinesq_radial_flow_and_height_pressure_equivalence():
    lat = np.linspace(-np.pi / 2, np.pi / 2, 17)
    lon = np.arange(32) * 2 * np.pi / 32
    z = np.array([-1., 0., 1.])
    radii = 10. + z
    density, gravity = 2., 3.
    pressure = 100. - density * gravity * z
    amplitudes = np.array([0.8, 1., 1.2])
    mu = np.broadcast_to(np.sin(lat)[:, None], (len(lat), len(lon)))
    w = amplitudes[:, None, None] * mu
    zero = np.zeros_like(w)
    scale = 0.35
    h = mollifier_response(scale, 3)
    g = h**2
    p2 = (3 * mu**2 - 1) / 2
    p3 = (5 * mu**3 - 3 * mu) / 2
    second = 1 / 3 + 2 * g[2] * p2 / 3 - 2 * g[1] * mu**2 + mu**2
    third = (3 * g[1] * mu / 5 + 2 * g[3] * p3 / 5
             - 3 * mu * (1 / 3 + 2 * g[2] * p2 / 3) + 3 * g[1] * mu**3 - mu**3)
    rate = (amplitudes[2] - amplitudes[0]) / 2
    flux_rate = (amplitudes[2]**3 - amplitudes[0]**3) / 2 * third
    increment_normal = -0.25 * (flux_rate + 3 * rate * mu * second)
    stress = 1 / 3 + 2 * h[2] * p2 / 3 - (h[1] * mu)**2
    les_normal = -stress * h[1] * mu * rate
    empty = np.zeros_like(mu)
    options = dict(lmax=8, fluid="boussinesq", atmosphere="shallow", shallow_radius=10.)
    for calculate, normal in ((calculate_increment, increment_normal), (calculate_les, les_normal)):
        height_result = calculate(
            lat, lon, radii, z, None, None, zero, zero, w, scale,
            coordinate_type="height", **options,
        )
        pressure_result = calculate(
            lat, lon, radii, pressure, np.full(3, density), gravity, zero, zero, w, scale,
            coordinate_type="pressure", **options,
        )
        if calculate is calculate_les:
            height_result, pressure_result = height_result[0], pressure_result[0]
        expected = np.stack((normal, empty, empty, normal, empty), axis=-1)
        np.testing.assert_allclose(height_result, expected, rtol=0, atol=1e-10)
        np.testing.assert_allclose(pressure_result, height_result, rtol=0, atol=1e-12)


def test_three_dimensional_les_against_pairwise_filter_and_analytic_strain():
    """Compare rotation, degree-two divergent flow and radial flow at four origins."""
    latitude = np.linspace(-np.pi / 2, np.pi / 2, 17)
    longitude = 0.37 + np.arange(32) * 2 * np.pi / 32
    pressure = np.array([1., 2., 3.])
    gravity = 0.8
    density = 1.3 * np.exp(0.1 * (pressure - 2))
    radii = 4.2 + (np.exp(-0.1 * (pressure - 2)) - 1) / (1.3 * gravity * 0.1)
    rotation = np.array([0.6, 0.9, 1.1])
    divergence = np.array([0.2, 0.5, 0.7])
    radial = np.array([0.8, 1.0, 1.2])
    scale = 0.7
    mu = np.sin(latitude)[:, None] * np.ones((1, len(longitude)))
    cosine = np.cos(latitude)[:, None] * np.ones((1, len(longitude)))
    u = rotation[:, None, None] * cosine
    v = divergence[:, None, None] * mu * cosine
    w = radial[:, None, None] * mu
    transfer, vectors, tensors = calculate_les(
        latitude, longitude, radii, pressure, density, gravity, u, v, w, scale, lmax=8,
    )
    np.testing.assert_allclose(transfer, np.broadcast_to(transfer[:, :1], transfer.shape), rtol=0, atol=1e-12)

    nodes, weights = np.polynomial.legendre.leggauss(96)
    target_lon = np.arange(192) * 2 * np.pi / 192
    x, phi = np.meshgrid(nodes, target_lon, indexing="ij")
    sin_phi, cos_phi = np.sin(phi), np.cos(phi)
    c = np.sqrt(1 - x**2)
    normal = np.stack((c * cos_phi, c * sin_phi, x), axis=-1)
    east = np.stack((-sin_phi, cos_phi, np.zeros_like(phi)), axis=-1)
    north = np.stack((-x * cos_phi, -x * sin_phi, c), axis=-1)
    velocity = (rotation[1] * c[..., None] * east
                + divergence[1] * (x * c)[..., None] * north
                + radial[1] * x[..., None] * normal)
    product = velocity[..., :, None] * velocity[..., None, :]
    area = np.broadcast_to(weights[:, None] * (2 * np.pi / len(target_lon)), x.shape)
    h = mollifier_response(scale, 2)
    rates = [-density[1] * gravity * (profile[2] - profile[0]) / (pressure[2] - pressure[0])
             for profile in (rotation, divergence, radial)]

    references = []
    for row, col in ((0, 0), (5, 7), (11, 19), (16, 0)):
        m, c = mu[row, col], cosine[row, col]
        phi = longitude[col]
        n = np.array([c * np.cos(phi), c * np.sin(phi), m])
        e = np.array([-np.sin(phi), np.cos(phi), 0.])
        north = np.cross(n, e)
        basis = np.stack((e, north, n))
        pairwise = group_filter_shell(
            n, normal.reshape(-1, 3), velocity.reshape(-1, 3), product.reshape(-1, 3, 3),
            area.ravel(), mollifier_scale=scale, fiber_tolerance=1e-10,
        )
        mean = np.array([rotation[1] * h[1] * c, divergence[1] * h[2] * m * c, radial[1] * h[1] * m])
        strain = np.array([
            [(radial[1] * h[1] * m - divergence[1] * h[2] * m**2) / radii[1], 0,
             h[1] * c * (rates[0] - rotation[1] / radii[1]) / 2],
            [0, (radial[1] * h[1] * m + divergence[1] * h[2] * (1 - 2 * m**2)) / radii[1],
             c * (h[2] * m * (rates[1] - divergence[1] / radii[1])
                  + radial[1] * h[1] / radii[1]) / 2],
            [h[1] * c * (rates[0] - rotation[1] / radii[1]) / 2,
             c * (h[2] * m * (rates[1] - divergence[1] / radii[1])
                  + radial[1] * h[1] / radii[1]) / 2, rates[2] * h[1] * m],
        ])
        stress = basis @ pairwise["tensor"] @ basis.T - np.outer(mean, mean)
        isotropic = -np.trace(stress[:2, :2]) * np.trace(strain[:2, :2]) / 2
        deviatoric = -(stress[0, 0] - stress[1, 1]) * (strain[0, 0] - strain[1, 1]) / 2
        vertical = -stress[2, 2] * strain[2, 2]
        mixed = -2 * (stress[0, 2] * strain[0, 2] + stress[1, 2] * strain[1, 2])
        parts = np.array([isotropic, deviatoric, vertical, mixed])
        expected = np.r_[parts.sum(), parts]
        references.append(expected)
        np.testing.assert_allclose(basis @ vectors[1, row, col], mean, rtol=0, atol=5e-10)
        np.testing.assert_allclose(tensors[row, col], pairwise["tensor"], rtol=0, atol=5e-8)
        np.testing.assert_allclose(transfer[row, col], expected, rtol=0, atol=5e-8)
    assert np.all(np.max(np.abs(references), axis=0) > 1e-4)


@pytest.mark.parametrize("derivatives", ["spectral", "finite_difference"])
def test_spherical_les_orientation_reconstructs_standard_components(derivatives):
    latitude = np.linspace(-np.pi / 2, np.pi / 2, 17)
    longitude = 0.37 + np.arange(32) * 2 * np.pi / 32
    lat, lon = np.meshgrid(latitude, longitude, indexing="ij")
    pressure = np.array([1., 2., 3.])
    density = np.array([1.2, 1.3, 1.4])
    radii = np.array([4.4, 4.2, 4.0])
    amplitudes = np.array([0.8, 1., 1.2])[:, None, None]
    u = amplitudes * (0.6 * np.cos(lat) - 0.3 * np.sin(lon))
    v = amplitudes * (0.5 * np.sin(lat) * np.cos(lat) - 0.3 * np.sin(lat) * np.cos(lon))
    w = amplitudes * (np.sin(lat) + 0.2 * np.cos(lat) * np.cos(lon))
    options = dict(lmax=8, derivatives=derivatives)
    expected = calculate_les(latitude, longitude, radii, pressure, density, 0.8,
                             u, v, w, 0.7, **options)[0]
    transfer, factors, reconstructed = calculate_les_with_orientation(
        latitude, longitude, radii, pressure, density, 0.8, u, v, w, 0.7, **options)
    np.testing.assert_array_equal(transfer, expected)
    np.testing.assert_allclose(reconstructed, expected, rtol=2e-8, atol=1e-14)
    assert np.all(np.max(np.abs(expected), axis=(0, 1)) > 1e-6)
    assert np.isfinite(factors["cos_twice_principal_angle"]).any()
    assert np.isfinite(factors["cos_mixed_angle"]).any()
    assert "cos_principal_angle" not in factors


def test_spherical_les_orientation_handles_undefined_angles():
    latitude = np.linspace(-np.pi / 2, np.pi / 2, 17)
    longitude = np.arange(32) * 2 * np.pi / 32
    zero = np.zeros((3, len(latitude), len(longitude)))
    transfer, factors, reconstructed = calculate_les_with_orientation(
        latitude, longitude, [4.4, 4.2, 4.0], [1., 2., 3.], [1.2, 1.3, 1.4], 0.8,
        zero, zero, zero, 0.7, lmax=8)
    np.testing.assert_array_equal(reconstructed, transfer)
    assert np.isnan(factors["horizontal_anisotropy"]).all()
    assert np.isnan(factors["cos_twice_principal_angle"]).all()
    assert np.isnan(factors["cos_mixed_angle"]).all()

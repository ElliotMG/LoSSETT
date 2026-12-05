import numpy as np
import pytest
from scipy.integrate import quad

from experiments.group_filter.harmonic_increment_filter import calculate_increment
from experiments.group_filter.harmonic_les_filter import calculate_les


def radial_flow_reference(latitude, longitude, pressure, density, gravity, amplitudes, radius, scale):
    """Analytic transfers for w=A(p) sin(latitude), u=v=0."""
    mu = np.broadcast_to(np.sin(latitude)[:, None], (len(latitude), len(longitude)))

    def multiplier(degree):
        def integrand(theta):
            profile = np.exp(-1 / (1 - (theta / (2 * scale))**2))
            return profile * np.sin(theta) * np.polynomial.legendre.Legendre.basis(degree)(np.cos(theta))

        return quad(integrand, 0, 2 * scale, epsabs=1e-13)[0]

    h = np.array([multiplier(degree) for degree in range(4)])
    h /= h[0]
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

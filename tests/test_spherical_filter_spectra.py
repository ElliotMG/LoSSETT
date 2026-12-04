"""Local group-filter spectrum estimators and their global degree sums."""

import numpy as np

from lossett.calc.group_filter import group_filter_shell


def test_local_group_spectra_average_to_weighted_degree_spectra():
    z, latitude_weights = np.polynomial.legendre.leggauss(8)
    longitude = 2*np.pi*np.arange(16)/16
    z, phi = np.meshgrid(z, longitude, indexing="ij")
    c = np.sqrt(1 - z*z)
    normal = np.stack((c*np.cos(phi), c*np.sin(phi), z), axis=-1)
    east = np.stack((-np.sin(phi), np.cos(phi), np.zeros_like(z)), axis=-1)
    north = np.stack((-z*np.cos(phi), -z*np.sin(phi), c), axis=-1)
    radial = 1.5 + 0.6*z + 0.4*(3*z*z - 1)/2
    velocity = c[..., None]*(1 + 1.5*z)[..., None]*north + 0.25*c[..., None]*east
    velocity += radial[..., None]*normal
    weights = np.broadcast_to(latitude_weights[:, None]*2*np.pi/len(longitude), z.shape)
    targets = normal.reshape(-1, 3)
    vectors = velocity.reshape(-1, 3)
    tensor = vectors[..., :, None]*vectors[..., None, :]
    kappa, step = 1.2, 1e-4

    def energies(scale):
        result = np.empty((3,) + z.shape)
        for index in np.ndindex(z.shape):
            filtered = group_filter_shell(
                normal[index], targets, vectors, tensor, weights.ravel(),
                heat_time=1/(2*scale**2), quadrature_tolerance=1e-9,
            )
            U = filtered["vector"]
            u = velocity[index]
            result[:, index[0], index[1]] = (
                U@U/2, np.trace(filtered["tensor"]) - 2*u@U + u@u,
                (U - u)@(U - u)/2,
            )
        return result

    derivative = (energies(kappa + step) - energies(kappa - step))/(2*step)
    estimators = derivative*np.array([1., -0.25, -1.])[:, None, None]
    means = np.sum(estimators*weights[None], axis=(1, 2))/(4*np.pi)
    degree = np.arange(3)
    energy = np.array([1.5**2/2, ((1 + 0.25**2)*2/3 + 0.6**2/3)/2,
                       (0.25*6/5 + 0.4**2/5)/2])
    eigenvalue = degree*(degree + 1)
    multiplier = np.exp(-eigenvalue/(2*kappa**2))
    derivative_m = multiplier*eigenvalue/kappa**3
    expected = (np.sum(energy*2*multiplier*derivative_m),
                np.sum(energy*derivative_m),
                np.sum(energy*2*(1 - multiplier)*derivative_m))
    np.testing.assert_allclose(means, expected, rtol=2e-7, atol=1e-9)
    assert np.ptp(estimators[0]) > 1e-2
    assert np.ptp(estimators[1]) > 1e-2
    assert np.ptp(estimators[2]) > 1e-2

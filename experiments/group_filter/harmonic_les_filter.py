"""Experimental three-level LES transfer using spherical-harmonic filtering."""

import numpy as np

from experiments.group_filter.fft_les_filter import reconstruct_les
from experiments.group_filter.harmonic_vector_filter import _basis, filter_velocity, filter_velocity_product


def calculate_les(latitude, longitude, radii, pressure, density, gravity,
                  eastward, northward, radial, scale, *, lmax, threads=1):
    """Return decomposed transfer, filtered Cartesian velocities and central tensor.

    The three input velocities are first projected onto degrees through lmax.
    Their central-level product is formed on an oversampled grid, filtered with
    H, and projected back to lmax. Radial and horizontal derivatives use the
    same pressure-level reconstruction as the FFT LES prototype.
    """
    lat, lon = np.asarray(latitude, dtype=float), np.asarray(longitude, dtype=float)
    if lat.ndim != 1 or lon.ndim != 1:
        raise ValueError("latitude and longitude must be one-dimensional")
    values = [np.asarray(value, dtype=float) for value in (eastward, northward, radial)]
    if any(value.shape != (3, len(lat), len(lon)) for value in values):
        raise ValueError("velocity fields must contain exactly three matching grid levels")
    theta, phi, normal = _basis(lat, lon)
    vectors = []
    for level in range(3):
        u, v, w = filter_velocity(lat, lon, *(value[level] for value in values),
                                  scale, lmax=lmax, threads=threads)
        vectors.append(-v[..., None] * theta + u[..., None] * phi + w[..., None] * normal)
    tensor = filter_velocity_product(lat, lon, *(value[1] for value in values),
                                     scale, lmax=lmax, threads=threads)
    vectors = np.stack(vectors)
    transfer = reconstruct_les(lat, lon, radii, pressure, density, gravity, vectors, tensor)
    if not np.isfinite(transfer).all():
        raise ArithmeticError("nonfinite harmonic LES transfer")
    np.testing.assert_allclose(transfer[..., 0], transfer[..., 1:].sum(axis=-1), rtol=2e-8, atol=1e-14)
    return transfer, vectors, tensor

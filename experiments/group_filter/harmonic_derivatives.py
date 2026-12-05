"""Spectral angular derivatives of scalar and Cartesian vector fields."""

import ducc0
import numpy as np

from experiments.group_filter.harmonic_vector_filter import _basis, _filter_spin, _validate_grid, _validate_velocity


def _scalar_derivatives(latitude, longitude, scalar, lmax, threads):
    options = dict(lmax=lmax, geometry="CC", nthreads=threads, phi0=float(longitude[0]))
    coefficients = ducc0.sht.analysis_2d(map=scalar[None, ::-1], spin=0, **options)
    return ducc0.sht.synthesis_2d(alm=coefficients, spin=1, mode="DERIV1",
                                   ntheta=len(latitude), nphi=len(longitude), **options)[:, ::-1]


def spectral_scalar_gradient(latitude, longitude, scalar, *, lmax, radius=1., threads=1):
    """Return the Cartesian surface gradient of a band-limited scalar."""
    lat, lon = _validate_grid(latitude, longitude, lmax, threads, 1)
    scalar = np.asarray(scalar, dtype=float)
    if (scalar.shape != (len(lat), len(lon)) or not np.isfinite(scalar).all()
            or not np.isfinite(radius) or radius <= 0):
        raise ValueError("invalid scalar field, grid or radius")
    for row in (0, -1):
        if np.max(np.abs(scalar[row] - scalar[row].mean())) > 1e-10 + 1e-7 * np.max(np.abs(scalar[row])):
            raise ValueError("polar scalar must be constant across longitudes")
    theta, phi, _ = _basis(lat, lon)
    dtheta, dphi = _scalar_derivatives(lat, lon, scalar, lmax, threads)
    return (dtheta[..., None] * theta + dphi[..., None] * phi) / radius


def spectral_shell_fields(latitude, longitude, eastward, northward, radial, *, radius, lmax, threads=1):
    """Return projected Cartesian velocity and its intrinsic spectral derivatives.

    Cartesian components contain degrees through lmax+1 even when the radial
    and spin-one velocity components stop at lmax, so the grid is oversampled
    before differentiation when it cannot resolve that extra degree.
    """
    lat, lon = _validate_grid(latitude, longitude, lmax, threads, 1)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be positive and finite")
    u, v, w = _validate_velocity(lat, lon, eastward, northward, radial)
    factor = 1 if lmax + 1 <= min(len(lat) - 2, (len(lon) - 1) // 2) else 2
    fine_lat = np.linspace(-np.pi / 2, np.pi / 2, factor * (len(lat) - 1) + 1)
    fine_lon = lon[0] + np.arange(factor * len(lon)) * 2 * np.pi / (factor * len(lon))
    fine_grid = (fine_lat, fine_lon)
    unity = np.ones(lmax + 1)
    tangent = _filter_spin(np.stack((-v, u)), 1, unity, lat, lon, lmax, threads, output_grid=fine_grid)
    radial_fine = _filter_spin(w[None], 0, unity, lat, lon, lmax, threads, output_grid=fine_grid)[0]
    theta_fine, phi_fine, normal_fine = _basis(*fine_grid)
    velocity_fine = (tangent[0, ..., None] * theta_fine + tangent[1, ..., None] * phi_fine
                     + radial_fine[..., None] * normal_fine)
    derivatives = np.stack([
        _scalar_derivatives(fine_lat, fine_lon, velocity_fine[..., axis], lmax + 1, threads)[:, ::factor, ::factor]
        for axis in range(3)
    ], axis=-1)
    theta, phi, normal = _basis(lat, lon)
    velocity = velocity_fine[::factor, ::factor]
    tangential_derivative = (
        derivatives[0, ..., :, None] * theta[..., None, :]
        + derivatives[1, ..., :, None] * phi[..., None, :]
    ) / radius
    projection = np.eye(3) - normal[..., :, None] * normal[..., None, :]
    radial_velocity = np.sum(velocity * normal, axis=-1)
    horizontal = (np.einsum("...ij,...jk->...ik", projection, tangential_derivative)
                  - radial_velocity[..., None, None] * projection / radius)
    tangential_velocity = velocity - radial_velocity[..., None] * normal
    gradw = (np.einsum("...i,...ij->...j", normal, tangential_derivative)
             + tangential_velocity / radius)
    return normal, velocity, horizontal, gradw

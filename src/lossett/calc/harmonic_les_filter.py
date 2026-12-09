"""Three-level LES transfer using spherical-harmonic filtering."""

from functools import partial

import numpy as np

from lossett.calc.harmonic_derivatives import spectral_shell_fields
from lossett.calc.harmonic_vector_filter import _basis, filter_velocity, filter_velocity_product
from lossett.calc.spherical_les_reconstruction import reconstruct_les


def calculate_les(latitude, longitude, radii, pressure, density, gravity,
                  eastward, northward, radial, scale, *, lmax, threads=1, derivatives="spectral",
                  coordinate_type="pressure", fluid="anelastic", atmosphere="deep",
                  shallow_radius=None, kernel="mollifier", cutoff_multiplier=None):
    """Calculate the middle-level LES transfer on a full sphere.

    Latitude and longitude are radians on a regular global pole-inclusive
    grid. Eastward, northward and physical radial velocities are in m/s, with
    shape (3, latitude, longitude). Radii, pressure and reference density
    contain three corresponding levels in metres, Pa and kg/m3; gravity is
    in m/s2. The caller must supply a consistent hydrostatic reference profile.
    For the mollifier, ``scale`` is half the angular H support.
    For the Gaussian, 2*scale is the angular 1/e radius; for the heat
    kernel, 2*scale is the angular diffusion length. Both have full support
    by default; ``cutoff_multiplier`` clips H's scalar endpoint profile.

    The three input velocities are projected through ``lmax``. Their
    central-level product is formed on an oversampled grid, filtered with H,
    and projected back to lmax. Radial derivatives use the pressure-level
    stencil; horizontal derivatives are spectral by default. The finite
    difference option is retained for comparison with the FFT prototype.

    Returns the transfer (latitude, longitude, 5) in m2/s3, three filtered
    Cartesian velocity fields, and the central filtered Cartesian tensor.
    Transfer components are total, horizontal isotropic, horizontal
    deviatoric, vertical normal and mixed; positive is downscale. Increment
    and LES components are not generally termwise equivalent.

    The defaults are pressure coordinates, anelastic fluid and deep geometry.
    With ``coordinate_type="height"``, ``pressure`` instead contains heights
    in metres; Boussinesq height coordinates do not require density or gravity.
    Shallow geometry requires ``shallow_radius``, the fixed metric radius.
    """
    lat, lon = np.asarray(latitude, dtype=float), np.asarray(longitude, dtype=float)
    if lat.ndim != 1 or lon.ndim != 1:
        raise ValueError("latitude and longitude must be one-dimensional")
    values = [np.asarray(value, dtype=float) for value in (eastward, northward, radial)]
    if any(value.shape != (3, len(lat), len(lon)) for value in values):
        raise ValueError("velocity fields must contain exactly three matching grid levels")
    if derivatives not in ("spectral", "finite_difference"):
        raise ValueError("derivatives must be 'spectral' or 'finite_difference'")
    theta, phi, normal = _basis(lat, lon)
    vectors = []
    for level in range(3):
        u, v, w = filter_velocity(lat, lon, *(value[level] for value in values),
                                  scale, lmax=lmax, threads=threads, kernel=kernel,
                                  cutoff_multiplier=cutoff_multiplier)
        vectors.append(-v[..., None] * theta + u[..., None] * phi + w[..., None] * normal)
    tensor = filter_velocity_product(lat, lon, *(value[1] for value in values),
                                     scale, lmax=lmax, threads=threads, kernel=kernel,
                                     cutoff_multiplier=cutoff_multiplier)
    vectors = np.stack(vectors)
    options = ({"shell_fields": partial(spectral_shell_fields, lmax=lmax, threads=threads)}
               if derivatives == "spectral" else {})
    transfer = reconstruct_les(
        lat, lon, radii, pressure, density, gravity, vectors, tensor,
        coordinate_type=coordinate_type, fluid=fluid, atmosphere=atmosphere,
        shallow_radius=shallow_radius, **options,
    )
    if not np.isfinite(transfer).all():
        raise ArithmeticError("nonfinite harmonic LES transfer")
    np.testing.assert_allclose(transfer[..., 0], transfer[..., 1:].sum(axis=-1), rtol=2e-8, atol=1e-14)
    return transfer, vectors, tensor

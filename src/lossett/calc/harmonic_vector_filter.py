"""Full-sphere harmonic filtering of vectors and symmetric tensors.

The finite-degree spherical-harmonic result is not the same discrete quadrature
as the pairwise implementation. Products supplied on the grid can alias unless
the product is resolved; filtering does not undo aliasing.
"""

from typing import Optional

import ducc0
import numpy as np

from lossett.filtering.group_kernels import _heat_scalar_density, _mollifier_scalar_multipliers


def _validate_grid(latitude, longitude, lmax, threads, minimum_degree):
    lat, lon = np.asarray(latitude, dtype=float), np.asarray(longitude, dtype=float)
    if lat.ndim != 1 or lon.ndim != 1 or len(lat) < 3 or len(lon) < 4:
        raise ValueError("latitude and longitude must be one-dimensional global coordinates")
    if (not np.isfinite(lat).all() or not np.isfinite(lon).all()
            or not np.allclose(lat, np.linspace(-np.pi / 2, np.pi / 2, len(lat)), rtol=0, atol=1e-10)
            or not np.allclose(np.diff(lon), 2 * np.pi / len(lon), rtol=1e-8, atol=1e-12)):
        raise ValueError("expected a uniform south-to-north pole-to-pole grid and periodic longitude")
    if (isinstance(lmax, bool) or not isinstance(lmax, int) or lmax < minimum_degree
            or lmax > min(len(lat) - 2, (len(lon) - 1) // 2)):
        raise ValueError("lmax must be a positive integer within the grid's safe bandlimit")
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("threads must be a positive integer")
    return lat, lon


def _validate_filter(latitude, longitude, scale, lmax, kind, threads, minimum_degree, *,
                     kernel="mollifier", cutoff_multiplier=None):
    lat, lon = _validate_grid(latitude, longitude, lmax, threads, minimum_degree)
    if kernel not in ("mollifier", "gaussian", "heat"):
        raise ValueError("kernel must be 'mollifier', 'gaussian', or 'heat'")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be positive and finite")
    if kernel == "mollifier" and scale >= np.pi / 2:
        raise ValueError("mollifier scale must be between 0 and pi/2")
    if kind not in ("les", "increment"):
        raise ValueError("kind must be 'les' or 'increment'")
    _validate_cutoff(kernel, cutoff_multiplier)
    return lat, lon


def _validate_cutoff(kernel, cutoff_multiplier):
    if cutoff_multiplier is not None:
        if kernel == "mollifier":
            raise ValueError("cutoff multiplier applies only to Gaussian and heat kernels")
        if not np.isfinite(cutoff_multiplier) or cutoff_multiplier <= 0:
            raise ValueError("cutoff multiplier must be positive and finite")


def _response(scale, lmax, kind, kernel="mollifier", *, cutoff_multiplier=None):
    _validate_cutoff(kernel, cutoff_multiplier)
    if kernel == "mollifier":
        response = _mollifier_scalar_multipliers(float(scale), lmax)
    elif kernel == "gaussian":
        response = _gaussian_scalar_multipliers(float(scale), lmax, cutoff_multiplier=cutoff_multiplier)
    elif kernel == "heat":
        if cutoff_multiplier is None or 2 * scale * cutoff_multiplier >= np.pi:
            degrees = np.arange(lmax + 1, dtype=float)
            with np.errstate(over="ignore"):
                response = np.exp(-(scale * np.sqrt(degrees * (degrees + 1)))**2)
        else:
            response = _endpoint_scalar_multipliers(
                scale, lmax, cutoff_multiplier,
                lambda theta: _heat_scalar_density(np.cos(theta), scale**2),
            )
    else:
        raise ValueError("kernel must be 'mollifier', 'gaussian', or 'heat'")
    return response**2 if kind == "increment" else response


def _gaussian_scalar_multipliers(scale, degree, *, cutoff_multiplier: Optional[float] = None):
    """Scalar response for a Gaussian, using full support or a width cutoff."""
    return _endpoint_scalar_multipliers(
        scale, degree, cutoff_multiplier, lambda theta: np.exp(-(theta / (2 * scale))**2),
    )


def _endpoint_scalar_multipliers(scale, degree, cutoff_multiplier, profile):
    _validate_cutoff("gaussian", cutoff_multiplier)
    nodes, weights = np.polynomial.legendre.leggauss(32)
    cutoff = np.pi if cutoff_multiplier is None else min(2 * scale * cutoff_multiplier, np.pi)
    # Resolve the narrow peak independently of the size of the full sphere.
    peak_end = min(16 * scale, cutoff)
    segments = [(0., peak_end)]
    if peak_end < cutoff:
        segments.append((peak_end, cutoff))
    theta_parts, weight_parts = [], []
    for lower, upper in segments:
        panels = max(1, int(np.ceil((2 * degree + 2) * (upper - lower) / (32 * np.pi))))
        width = (upper - lower) / panels
        starts = lower + width * np.arange(panels)
        theta_parts.append((starts[:, None] + width * (nodes[None, :] + 1) / 2).ravel())
        weight_parts.append(np.tile(weights * width / 2, panels))
    theta = np.concatenate(theta_parts)
    x = np.cos(theta)
    with np.errstate(over="ignore"):
        weighted = np.concatenate(weight_parts) * np.sin(theta) * profile(theta)
    response = np.empty(degree + 1)
    previous = np.ones_like(x)
    response[0] = weighted @ previous
    if not np.isfinite(response[0]) or response[0] <= 0:
        raise ArithmeticError("kernel response normalization could not be resolved")
    if degree:
        current = x.copy()
        response[1] = weighted @ current
        for order in range(1, degree):
            following = ((2 * order + 1) * x * current - order * previous) / (order + 1)
            previous, current = current, following
            response[order + 1] = weighted @ current
    response /= response[0]
    return response


def _filter_spin(values, spin, response, lat, lon, lmax, threads, *, output_grid=None, output_lmax=None):
    transform = dict(lmax=lmax, geometry="CC", nthreads=threads, phi0=float(lon[0]))
    coefficients = ducc0.sht.analysis_2d(map=values[:, ::-1], spin=spin, **transform)
    for m in range(lmax + 1):
        degrees = np.arange(m, lmax + 1)
        indices = m * (2 * lmax + 1 - m) // 2 + degrees
        coefficients[:, indices] *= response[degrees]
    if output_lmax is not None and output_lmax < lmax:
        selected = []
        for m in range(output_lmax + 1):
            degrees = np.arange(m, output_lmax + 1)
            selected.extend(m * (2 * lmax + 1 - m) // 2 + degrees)
        coefficients = coefficients[:, selected]
        transform["lmax"] = output_lmax
    out_lat, out_lon = (lat, lon) if output_grid is None else output_grid
    return ducc0.sht.synthesis_2d(
        alm=coefficients, spin=spin, ntheta=len(out_lat), nphi=len(out_lon), **transform
    )[:, ::-1]


def _validate_velocity(lat, lon, eastward, northward, radial):
    arrays = [np.asarray(value, dtype=float) for value in (eastward, northward, radial)]
    if any(value.shape != (len(lat), len(lon)) or not np.isfinite(value).all() for value in arrays):
        raise ValueError("velocity fields must be finite and match the grid")
    u, v, w = arrays
    c, s = np.cos(lon), np.sin(lon)
    for row, pole in ((0, -1), (-1, 1)):
        cartesian = np.stack((-u[row] * s - pole * v[row] * c,
                              u[row] * c - pole * v[row] * s, pole * w[row]), axis=-1)
        mean = cartesian.mean(axis=0)
        if np.max(np.abs(cartesian - mean)) > 1e-10 + 1e-7 * np.max(np.abs(cartesian)):
            raise ValueError("polar velocity must represent one Cartesian vector at all longitudes")
    return u, v, w


def filter_velocity(latitude, longitude, eastward, northward, radial, scale, *,
                    lmax, kind="les", threads=1, kernel="mollifier", cutoff_multiplier=None):
    """Apply a group filter to vector harmonics.

    The Gaussian profile is exp(-(theta/(2*scale))**2).
    For the heat kernel, ``scale**2`` is the dimensionless diffusion time.
    Gaussian and heat use full support unless a cutoff multiplier is supplied.
    """
    lat, lon = _validate_filter(latitude, longitude, scale, lmax, kind, threads, 1, kernel=kernel,
                                cutoff_multiplier=cutoff_multiplier)
    u, v, w = _validate_velocity(lat, lon, eastward, northward, radial)
    response = _response(scale, lmax, kind, kernel, cutoff_multiplier=cutoff_multiplier)
    horizontal = _filter_spin(np.stack((-v, u)), 1, response, lat, lon, lmax, threads)
    vertical = _filter_spin(w[None], 0, response, lat, lon, lmax, threads)
    return horizontal[1], -horizontal[0], vertical[0]


def _basis(lat, lon):
    latitude_grid, longitude_grid = np.meshgrid(lat, lon, indexing="ij")
    theta = np.stack((np.sin(latitude_grid) * np.cos(longitude_grid),
                      np.sin(latitude_grid) * np.sin(longitude_grid),
                      -np.cos(latitude_grid)), axis=-1)
    phi = np.stack((-np.sin(longitude_grid), np.cos(longitude_grid),
                    np.zeros_like(longitude_grid)), axis=-1)
    radial = np.stack((np.cos(latitude_grid) * np.cos(longitude_grid),
                       np.cos(latitude_grid) * np.sin(longitude_grid),
                       np.sin(latitude_grid)), axis=-1)
    return theta, phi, radial


def filter_tensor(latitude, longitude, tensor, scale, *, lmax, kind="les", threads=1, kernel="mollifier",
                  cutoff_multiplier=None):
    """Filter a symmetric Cartesian tensor via its spin-0, spin-1 and spin-2 parts.

    The input is sampled on the original grid. The caller must ensure that any
    nonlinear products were formed on a grid resolving their full bandwidth.
    The Gaussian kernel has the same scale and cutoff as ``filter_velocity``.
    """
    lat, lon = _validate_filter(latitude, longitude, scale, lmax, kind, threads, 2, kernel=kernel,
                                cutoff_multiplier=cutoff_multiplier)
    return _filter_tensor(lat, lon, tensor, scale, lmax, kind, threads, kernel=kernel,
                          cutoff_multiplier=cutoff_multiplier)


def _filter_tensor(lat, lon, tensor, scale, lmax, kind, threads, *, output_grid=None, output_lmax=None,
                   kernel="mollifier", cutoff_multiplier=None):
    tensor = np.asarray(tensor, dtype=float)
    if tensor.shape != (len(lat), len(lon), 3, 3) or not np.isfinite(tensor).all():
        raise ValueError("tensor must be finite and match the grid")
    if not np.allclose(tensor, np.swapaxes(tensor, -1, -2), rtol=1e-12, atol=1e-12):
        raise ValueError("tensor must be symmetric")
    for row in (0, -1):
        pole = tensor[row]
        if np.max(np.abs(pole - pole.mean(axis=0))) > 1e-10 + 1e-7 * np.max(np.abs(pole)):
            raise ValueError("polar tensor must represent one Cartesian tensor at all longitudes")
    theta, phi, radial = _basis(lat, lon)

    def component(left, right):
        return np.einsum("...i,...ij,...j->...", left, tensor, right)

    tt, pp = component(theta, theta), component(phi, phi)
    response = _response(scale, lmax, kind, kernel, cutoff_multiplier=cutoff_multiplier)
    options = dict(output_grid=output_grid, output_lmax=output_lmax)
    trace = _filter_spin(((tt + pp) / 2)[None], 0, response, lat, lon, lmax, threads, **options)[0]
    rr = _filter_spin(component(radial, radial)[None], 0, response, lat, lon, lmax, threads, **options)[0]
    mixed = _filter_spin(np.stack((component(theta, radial), component(phi, radial))),
                         1, response, lat, lon, lmax, threads, **options)
    deviatoric = _filter_spin(np.stack(((tt - pp) / 2, component(theta, phi))),
                              2, response, lat, lon, lmax, threads, **options)
    if output_grid is not None:
        theta, phi, radial = _basis(*output_grid)
    result = np.zeros((*trace.shape, 3, 3))
    for weight, left, right in (
        (trace + deviatoric[0], theta, theta), (trace - deviatoric[0], phi, phi),
        (rr, radial, radial), (mixed[0], theta, radial), (mixed[1], phi, radial),
        (deviatoric[1], theta, phi),
    ):
        term = weight[..., None, None] * left[..., :, None] * right[..., None, :]
        result += term if left is right else term + np.swapaxes(term, -1, -2)
    return result


def filter_velocity_product(latitude, longitude, eastward, northward, radial, scale, *,
                            lmax, kind="les", threads=1, kernel="mollifier", cutoff_multiplier=None):
    """Filter the outer product of the degree-lmax projection of velocity.

    The product is formed on a grid resolving degree 2*lmax, then filtered and
    truncated to lmax before synthesis back on the input grid.
    The Gaussian kernel has the same scale and cutoff as ``filter_velocity``.
    """
    lat, lon = _validate_filter(latitude, longitude, scale, lmax, kind, threads, 2, kernel=kernel,
                                cutoff_multiplier=cutoff_multiplier)
    u, v, w = _validate_velocity(lat, lon, eastward, northward, radial)
    fine_lat = np.linspace(-np.pi / 2, np.pi / 2, 2 * lmax + 2)
    fine_lon = lon[0] + np.arange(4 * lmax + 1) * (2 * np.pi / (4 * lmax + 1))
    fine_grid = (fine_lat, fine_lon)
    unity = np.ones(lmax + 1)
    horizontal = _filter_spin(np.stack((-v, u)), 1, unity, lat, lon, lmax, threads, output_grid=fine_grid)
    vertical = _filter_spin(w[None], 0, unity, lat, lon, lmax, threads, output_grid=fine_grid)[0]
    theta, phi, normal = _basis(*fine_grid)
    vector = horizontal[0, ..., None] * theta + horizontal[1, ..., None] * phi + vertical[..., None] * normal
    tensor = vector[..., :, None] * vector[..., None, :]
    return _filter_tensor(fine_lat, fine_lon, tensor, scale, 2 * lmax, kind, threads,
                          output_grid=(lat, lon), output_lmax=lmax, kernel=kernel,
                          cutoff_multiplier=cutoff_multiplier)

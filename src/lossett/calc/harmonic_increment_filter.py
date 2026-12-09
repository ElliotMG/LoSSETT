"""Three-level, decomposed harmonic group-increment transfer."""

import numpy as np

from lossett.calc.harmonic_derivatives import spectral_shell_fields
from lossett.calc.harmonic_vector_filter import (
    _basis, _filter_spin, _filter_tensor, _response, _validate_filter, _validate_velocity,
)
from lossett.calc.spherical_vertical_reference import validate_vertical_reference


def _dot(left, right):
    return np.sum(left * right, axis=-1)


def _shell_moments(lat, lon, u, v, w, radius, scale, lmax, threads, *, horizontal,
                   atmosphere="deep", output_lmax=None, kernel_relationship="matched", kernel="mollifier",
                   cutoff_multiplier=None):
    """Filter the scalar, vector and tensor moments needed at one pressure level."""
    u, v, w = _validate_velocity(lat, lon, u, v, w)
    fine_lmax = 3 * lmax
    fine_lat = np.linspace(-np.pi / 2, np.pi / 2, fine_lmax + 2)
    fine_lon = lon[0] + np.arange(2 * fine_lmax + 1) * (2 * np.pi / (2 * fine_lmax + 1))
    fine_grid, output_grid = (fine_lat, fine_lon), (lat, lon)
    unity = np.ones(lmax + 1)
    tangent = _filter_spin(np.stack((-v, u)), 1, unity, lat, lon, lmax, threads, output_grid=fine_grid)
    radial = _filter_spin(w[None], 0, unity, lat, lon, lmax, threads, output_grid=fine_grid)[0]
    theta, east, normal = _basis(lat, lon)
    input_tangent = _filter_spin(np.stack((-v, u)), 1, unity, lat, lon, lmax, threads)
    input_w = _filter_spin(w[None], 0, unity, lat, lon, lmax, threads)[0]
    origin_v = input_tangent[0, ..., None] * theta + input_tangent[1, ..., None] * east
    origin_velocity = origin_v + input_w[..., None] * normal
    fine_theta, fine_east, fine_normal = _basis(*fine_grid)
    fine_v = tangent[0, ..., None] * fine_theta + tangent[1, ..., None] * fine_east
    kind = "increment" if kernel_relationship == "matched" else "les"
    response = _response(scale, fine_lmax, kind, kernel, cutoff_multiplier=cutoff_multiplier)
    options = dict(output_grid=output_grid, output_lmax=lmax if output_lmax is None else output_lmax)

    def scalar(value):
        return _filter_spin(value[None], 0, response, *fine_grid, fine_lmax, threads, **options)[0]

    def vector(value):
        components = np.stack((_dot(value, fine_theta), _dot(value, fine_east)))
        filtered = _filter_spin(components, 1, response, *fine_grid, fine_lmax, threads, **options)
        return filtered[0, ..., None] * theta + filtered[1, ..., None] * east

    v2 = _dot(fine_v, fine_v)
    fw, fw2 = scalar(radial), scalar(radial**2)
    fv2, fw3, fwv2 = scalar(v2), scalar(radial**3), scalar(radial * v2)
    fv, fwv = vector(fine_v), vector(radial[..., None] * fine_v)
    pp, dot, dotw = _dot(origin_v, origin_v), _dot(origin_v, fv), _dot(origin_v, fwv)
    sh = fv2 + pp - 2 * dot
    sv = fw2 - 2 * input_w * fw + input_w**2
    fn = fw3 - 3 * input_w * fw2 + 3 * input_w**2 * fw - input_w**3
    fm = (fwv2 - input_w * fv2 + pp * (fw - input_w)
          - 2 * (dotw - input_w * dot))
    moment = (fwv - input_w[..., None] * fv - origin_v * (fw - input_w)[..., None]
              + normal * sv[..., None])
    result = {"velocity": origin_velocity, "structure_horizontal": sh, "structure_vertical": sv,
              "flux_normal": fn, "flux_mixed": fm, "mixed_moment": moment}
    if not horizontal:
        return result

    _, _, grad, gradw = spectral_shell_fields(
        fine_lat, fine_lon, tangent[1], -tangent[0], radial, radius=radius, lmax=lmax, threads=threads)
    projector = np.eye(3) - fine_normal[..., :, None] * fine_normal[..., None, :]
    curvature = 1 / radius if atmosphere == "deep" else 0.
    strain = (grad + np.swapaxes(grad, -1, -2)) / 2 + curvature * radial[..., None, None] * projector
    divergence = np.trace(grad, axis1=-2, axis2=-1)
    strain_v = np.einsum("...ij,...j->...i", strain, fine_v)
    v_gradw = _dot(fine_v, gradw)
    fdiv, fdivw = scalar(divergence), scalar(divergence * radial)
    fdivw2, fdivv2 = scalar(divergence * radial**2), scalar(divergence * v2)
    fdivv = vector(divergence[..., None] * fine_v)
    fstrainv, fvev = vector(strain_v), scalar(_dot(fine_v, strain_v))
    fstrain = _filter_tensor(fine_lat, fine_lon, strain, scale, fine_lmax, kind, threads,
                             kernel=kernel, cutoff_multiplier=cutoff_multiplier, **options)
    ae = (fvev - 2 * _dot(origin_v, fstrainv)
          + np.einsum("...i,...ij,...j->...", origin_v, fstrain, origin_v))
    div_qh = fdivv2 + pp * fdiv - 2 * _dot(origin_v, fdivv)
    div_qv = fdivw2 - 2 * input_w * fdivw + input_w**2 * fdiv
    fg = vector(gradw)
    fwg = vector(radial[..., None] * gradw)
    radial_gradient = (scalar(radial * v_gradw) - input_w * scalar(v_gradw)
                       - _dot(origin_v, fwg - input_w[..., None] * fg))
    iso = -0.25 * (div_qh / 2 + ae + curvature * (input_w * sh - fm))
    mixed = -0.25 * (div_qv + 2 * curvature * input_w * sv
                     - 2 * curvature * (dotw - input_w * dot - pp * (fw - input_w))
                     + 2 * radial_gradient)
    b = radial_gradient - curvature * (fwv2 - input_w * fv2 - dotw + input_w * dot)
    total = -0.25 * (div_qh + div_qv + 2 * curvature * input_w * (sh + sv) + 2 * ae + 2 * b)
    result.update(horizontal_total=total, horizontal_isotropic=iso, horizontal_mixed=mixed)
    return result


def calculate_increment(latitude, longitude, radii, pressure, density, gravity,
                        eastward, northward, radial, scale, *, lmax, threads=1, output_lmax=None,
                        coordinate_type="pressure", fluid="anelastic", atmosphere="deep",
                        shallow_radius=None, kernel_relationship="matched", kernel="mollifier",
                        cutoff_multiplier=None):
    """Calculate the middle-level group-increment transfer on a full sphere.

    Latitude and longitude are radians on a regular global pole-inclusive
    grid. Eastward, northward and physical radial velocities are in m/s, with
    shape (3, latitude, longitude). Radii, pressure and reference density
    contain three corresponding levels in metres, Pa and kg/m3; gravity is
    in m/s2. The caller must supply a consistent hydrostatic reference profile.
    For the mollifier, ``scale`` is half the angular H support.
    For the Gaussian, 2*scale is the angular 1/e radius; for the heat
    kernel, 2*scale is the angular diffusion length. Both have full support
    by default; ``cutoff_multiplier`` clips H's scalar endpoint profile.
    With ``kernel_relationship="matched"``, G is the convolution H * H;
    with ``"same"``, G = H.

    Inputs are projected to degree ``lmax`` before products are formed on a
    grid resolving degree 3*lmax. Filtered moments are truncated to
    ``output_lmax``, which defaults to lmax and cannot exceed it. Horizontal
    derivatives are spectral; radial derivatives use pressure.

    Returns an array of shape (latitude, longitude, 5), in m2/s3, ordered as
    total, horizontal isotropic, horizontal deviatoric, vertical normal and
    mixed. Positive transfer is downscale. The increment and LES components
    are not generally termwise equivalent.

    The defaults are pressure coordinates, anelastic fluid and deep geometry.
    With ``coordinate_type="height"``, ``pressure`` instead contains heights
    in metres; Boussinesq height coordinates do not require density or gravity.
    Shallow geometry requires ``shallow_radius``, the fixed metric radius.
    """
    lat, lon = _validate_filter(latitude, longitude, scale, lmax, "increment", threads, 2, kernel=kernel,
                                cutoff_multiplier=cutoff_multiplier)
    if kernel_relationship not in ("matched", "same"):
        raise ValueError("kernel_relationship must be 'matched' or 'same'")
    if output_lmax is not None and (isinstance(output_lmax, bool) or not isinstance(output_lmax, int)
                                    or output_lmax < 2 or output_lmax > lmax):
        raise ValueError("output_lmax must be an integer between 2 and lmax")
    pressure, density, metric_radii, factor = validate_vertical_reference(
        radii, pressure, density, gravity, coordinate_type=coordinate_type, fluid=fluid,
        atmosphere=atmosphere, shallow_radius=shallow_radius,
    )
    arrays = [np.asarray(value, dtype=float) for value in (eastward, northward, radial)]
    if (any(value.shape != (3, len(lat), len(lon)) for value in arrays)
            or not all(np.isfinite(value).all() for value in arrays)):
        raise ValueError("invalid three-level increment fields")
    levels = [_shell_moments(lat, lon, *(value[level] for value in arrays), metric_radii[level],
                             scale, lmax, threads, horizontal=level == 1, atmosphere=atmosphere,
                             output_lmax=output_lmax, kernel_relationship=kernel_relationship, kernel=kernel,
                             cutoff_multiplier=cutoff_multiplier)
              for level in range(3)]
    _, _, normal = _basis(lat, lon)
    velocity = np.stack([level["velocity"] for level in levels])
    sh, sv, fn, fm, moment = (
        np.stack([level[key] for level in levels])
        for key in ("structure_horizontal", "structure_vertical", "flux_normal", "flux_mixed", "mixed_moment")
    )
    def derivative(value):
        return np.gradient(value, pressure, axis=0, edge_order=2)[1] * factor

    radial_derivative = derivative(velocity)
    radial_w = _dot(radial_derivative, normal)
    w = _dot(velocity[1], normal)
    log_density_gradient = derivative(np.log(density)) if fluid == "anelastic" else 0.
    curvature = 1 / metric_radii[1] if atmosphere == "deep" else 0.

    def vertical(structure, flux, mixed):
        return -0.25 * (derivative(flux) + radial_w * structure[1]
                        + 2 * _dot(mixed[1], radial_derivative) + 2 * curvature * flux[1]
                        + log_density_gradient * (flux[1] + w * structure[1]))

    normal_moment = sv[..., None] * normal
    vertical_normal = vertical(sv, fn, normal_moment)
    vertical_mixed = vertical(sh, fm, moment - normal_moment)
    central = levels[1]
    total = central["horizontal_total"] + vertical(sh + sv, fn + fm, moment)
    transfer = np.stack((total, central["horizontal_isotropic"], central["horizontal_isotropic"],
                         vertical_normal, central["horizontal_mixed"] + vertical_mixed), axis=-1)
    if not np.isfinite(transfer).all():
        raise ArithmeticError("nonfinite harmonic increment transfer")
    np.testing.assert_allclose(transfer[..., 0], transfer[..., 1:].sum(axis=-1), rtol=2e-8, atol=1e-14)
    return transfer

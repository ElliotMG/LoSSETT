"""Longitude-FFT increment decomposition on three spherical shells."""

import numpy as np

from lossett.calc.spherical_fft_kernels import PAIRS, build_kernels, evaluate, prepare_fields
from lossett.calc.group_increments import (
    reconstruct_group_vertical,
    reconstruct_group_vertical_decomposition,
)
from lossett.filtering.group_kernels import spherical_spatial_fiber_kernel


def prepare_split_fields(latitude, longitude, velocity, grad, gradw, weights, radius, *, atmosphere="deep"):
    fields = prepare_fields(latitude, longitude, velocity, grad, gradw, weights, radius, atmosphere=atmosphere)
    rotation, w, v = fields["rotation"], fields["w"], fields["v"]
    local_grad = np.einsum("lpi,ylpq,lqj->ylij", rotation, grad, rotation)
    local_gradw = np.einsum("lpi,ylp->yli", rotation, gradw)
    divergence = np.trace(local_grad, axis1=-2, axis2=-1)
    v_gradw = np.sum(v * local_gradw, axis=-1)
    extra = {"w3": w**3, "div_w2": divergence * w**2,
             "v_gradw": v_gradw, "w_v_gradw": w * v_gradw}
    for j in range(3):
        extra[f"gradw{j}"] = local_gradw[..., j]
        extra[f"w_gradw{j}"] = w * local_gradw[..., j]
    fields["spectra"].update({name: np.fft.rfft(weights * value, axis=1)
                              for name, value in extra.items()})
    return fields


def evaluate_split(fields, row, target_rows, kernels):
    spectra = fields["spectra"]
    nlon = fields["w"].shape[1]

    def correlate(kernel, field):
        return np.fft.irfft(np.sum(np.conj(kernel) * spectra[field][target_rows], axis=0), n=nlon)

    g, k = kernels[:2]
    wx, vx = fields["w"][row], fields["v"][row]
    pp = np.sum(vx**2, axis=1)
    c0, c2 = correlate(g, "one"), correlate(g, "speed2")
    cw, cw2, cw3 = correlate(g, "w"), correlate(g, "w2"), correlate(g, "w3")
    cw_speed2 = correlate(g, "w_speed2")
    d = np.zeros((nlon, 3))
    dw, div_d, strain_d = np.zeros_like(d), np.zeros_like(d), np.zeros_like(d)
    gradw_d, gradw_w_d = np.zeros_like(d), np.zeros_like(d)
    index = 2
    for a in range(3):
        for b in range(3):
            hk = kernels[index]
            index += 1
            for value, name in ((d, f"v{b}"), (dw, f"wv{b}"),
                                (div_d, f"div_v{b}"), (strain_d, f"ev{b}"),
                                (gradw_d, f"gradw{b}"), (gradw_w_d, f"w_gradw{b}")):
                value[:, a] += correlate(hk, name)
    quadratic = np.zeros(nlon)
    for a, aa in PAIRS:
        for b, bb in PAIRS:
            factor = 1 if a == aa else 2
            quadratic += factor * vx[:, a] * vx[:, aa] * correlate(kernels[index], f"strain{b}{bb}")
            index += 1
    dot, dotw = np.sum(vx * d, axis=1), np.sum(vx * dw, axis=1)
    cv2, cw_v2 = c2 - cw2, cw_speed2 - cw3
    sh = cv2 + pp * c0 - 2 * dot
    sv = cw2 - 2 * wx * cw + wx**2 * c0
    fn = cw3 - 3 * wx * cw2 + 3 * wx**2 * cw - wx**3 * c0
    fm = cw_v2 - wx * cv2 + pp * (cw - wx * c0) - 2 * (dotw - wx * dot)
    div0 = correlate(g, "div")
    divw, divw2 = correlate(g, "div_w"), correlate(g, "div_w2")
    div_qh = (correlate(g, "div_speed2") - divw2 + pp * div0
              - 2 * np.sum(vx * div_d, axis=1))
    div_qv = divw2 - 2 * wx * divw + wx**2 * div0
    ae = (correlate(g, "vev") - 2 * np.sum(vx * strain_d, axis=1)
          + quadratic + pp / 2 * correlate(g - k, "trace"))
    curvature = fields["curvature"]
    # The existing strain correlation uses target w; the split uses origin w.
    iso = -0.25 * (div_qh / 2 + ae + curvature * (wx * sh - fm))
    radial_gradient = (correlate(g, "w_v_gradw") - wx * correlate(g, "v_gradw")
                       - np.sum(vx * (gradw_w_d - wx[:, None] * gradw_d), axis=1))
    mixed = -0.25 * (div_qv + 2 * curvature * wx * sv
                     - 2 * curvature * (dotw - wx * dot - pp * (cw - wx * c0))
                     + 2 * radial_gradient)
    return np.column_stack((iso, mixed, sh, sv, fn, fm))


def reconstruct_increment(origin, velocities, coordinate, radii, raw, split, **options):
    """Reconstruct total and four components using the reference radial stencil."""
    vertical = reconstruct_group_vertical(coordinate, radii, origin, velocities,
                                          raw[:, 1], raw[:, 2], raw[:, 3:6], **options)
    parts = reconstruct_group_vertical_decomposition(
        coordinate, radii, origin, velocities, split[:, 2], split[:, 3],
        split[:, 4], split[:, 5], raw[:, 3:6], **options)
    return np.array([raw[1, 0] + vertical[1], split[1, 0], split[1, 0],
                     parts["vertical_normal"][1], split[1, 1] + parts["vertical_mixed"][1]])


def evaluate_row(fields, row, target_rows, kernels):
    return evaluate(fields, row, target_rows, kernels), evaluate_split(fields, row, target_rows, kernels)


def calculate_increment(latitude, longitude, radii, coordinate, density, gravity,
                        eastward, northward, radial, scale, *, coordinate_type, fluid,
                        atmosphere, shallow_radius=None, quadrature_tolerance=0.01,
                        kernel_relationship="matched", kernel="mollifier",
                        cutoff_multiplier=None, full_support=False):
    """Calculate spherical increment transfer and unnormalized G-kernel mass.

    Gaussian and heat kernels require either ``full_support=True`` or a
    ``cutoff_multiplier`` of H's effective radius.
    """
    from lossett.calc.compute_group_increments import _solid_angles
    from lossett.calc.group_increments import latlon_shell_fields
    from lossett.calc.spherical_vertical_reference import validate_vertical_reference

    lat, lon = np.asarray(latitude, dtype=float), np.asarray(longitude, dtype=float)
    if kernel_relationship not in ("matched", "same"):
        raise ValueError("kernel relationship must be 'matched' or 'same'")
    support = 4 if kernel_relationship == "matched" else 2
    if kernel == "mollifier" and (not np.isfinite(scale) or not 0 < support * scale < np.pi):
        raise ValueError("mollifier G support angle must be between zero and pi")
    spherical_spatial_fiber_kernel(scale, kernel=kernel, filter_kind="les",
                                   cutoff_multiplier=cutoff_multiplier, full_support=full_support)
    if not np.isfinite(quadrature_tolerance) or quadrature_tolerance <= 0:
        raise ValueError("quadrature tolerance must be positive and finite")
    _, _, metric_radii, _ = validate_vertical_reference(
        radii, coordinate, density, gravity, coordinate_type=coordinate_type,
        fluid=fluid, atmosphere=atmosphere, shallow_radius=shallow_radius,
    )
    weights = _solid_angles(lat, lon)
    arrays = [np.asarray(value, dtype=float) for value in (eastward, northward, radial)]
    if any(a.shape != (3, len(lat), len(lon)) or not np.isfinite(a).all() for a in arrays):
        raise ValueError("velocity fields must contain three finite latitude-longitude levels")
    shells = [
        latlon_shell_fields(lat, lon, *(a[level] for a in arrays), radius=metric_radii[level])
        for level in range(3)
    ]
    fields = [
        prepare_split_fields(lat, lon, velocity, grad, gradw, weights, radius, atmosphere=atmosphere)
        for (_, velocity, grad, gradw), radius in zip(shells, metric_radii)
    ]
    directions = shells[0][0]
    velocities = np.stack([shell[1] for shell in shells])
    transfer = np.empty((len(lat), len(lon), 5))
    masses = np.empty((len(lat), len(lon)))
    options = dict(coordinate_type=coordinate_type, fluid=fluid, atmosphere=atmosphere,
                   reference_density=density, gravity=gravity)
    for row in range(len(lat)):
        targets, kernels = build_kernels(
            lat, len(lon), row, scale, filter_kind="increment" if kernel_relationship == "matched" else "les",
            kernel=kernel, cutoff_multiplier=cutoff_multiplier, full_support=full_support,
        )
        increments = [evaluate_row(field, row, targets, kernels) for field in fields]
        masses[row] = increments[1][0][:, 6]
        for col in range(len(lon)):
            raw = np.stack([item[0][col] for item in increments])
            split = np.stack([item[1][col] for item in increments])
            transfer[row, col] = reconstruct_increment(
                directions[row, col], velocities[:, row, col], coordinate, radii, raw, split, **options
            )
    if not np.isfinite(masses).all() or np.max(np.abs(masses - 1)) > quadrature_tolerance:
        raise ArithmeticError(
            "G kernel mass differs from unity by more than the quadrature tolerance; "
            "refine the grid or increase the support"
        )
    for row in (0, len(lat) - 1):
        if np.isclose(abs(lat[row]), np.pi / 2, rtol=0, atol=1e-14):
            transfer[row, 1:] = transfer[row, :1]
            masses[row, 1:] = masses[row, :1]
    if not np.isfinite(transfer).all():
        raise ArithmeticError("nonfinite spherical FFT increment transfer")
    return transfer, masses

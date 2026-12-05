"""Experimental longitude-FFT increment decomposition on three spherical shells."""

import numpy as np

from experiments.group_filter.disk_group_fft import PAIRS, evaluate, prepare_fields
from lossett.calc.group_increments import (
    reconstruct_group_vertical,
    reconstruct_group_vertical_decomposition,
)


def prepare_split_fields(latitude, longitude, velocity, grad, gradw, weights, radius):
    fields = prepare_fields(latitude, longitude, velocity, grad, gradw, weights, radius)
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
    curvature = 1 / fields["radius"]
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

"""Fused pairwise accumulation for the coherent group shell diagnostic."""

import math

import numpy as np
from numba import njit


@njit(inline="always")
def _transport(v0, v1, v2, s0, s1, s2, t0, t1, t2):
    cosine = min(1., max(-1., s0 * t0 + s1 * t1 + s2 * t2))
    a0 = s1 * t2 - s2 * t1
    a1 = s2 * t0 - s0 * t2
    a2 = s0 * t1 - s1 * t0
    sine = math.sqrt(a0 * a0 + a1 * a1 + a2 * a2)
    if sine <= 1e-14:
        if cosine >= 0:
            return cosine * v0, cosine * v1, cosine * v2
        if abs(s0) <= abs(s1) and abs(s0) <= abs(s2):
            a0, a1, a2 = 0., s2, -s1
        elif abs(s1) <= abs(s2):
            a0, a1, a2 = -s2, 0., s0
        else:
            a0, a1, a2 = s1, -s0, 0.
        norm = math.sqrt(a0 * a0 + a1 * a1 + a2 * a2)
        a0, a1, a2 = a0 / norm, a1 / norm, a2 / norm
        dot = 2 * (a0 * v0 + a1 * v1 + a2 * v2)
        return dot * a0 - v0, dot * a1 - v1, dot * a2 - v2
    a0, a1, a2 = a0 / sine, a1 / sine, a2 / sine
    dot = (1 - cosine) * (a0 * v0 + a1 * v1 + a2 * v2)
    return (
        cosine * v0 + sine * (a1 * v2 - a2 * v1) + dot * a0,
        cosine * v1 + sine * (a2 * v0 - a0 * v2) + dot * a1,
        cosine * v2 + sine * (a0 * v1 - a1 * v0) + dot * a2,
    )


@njit(cache=True)
def accumulate_group_pairs(x, u, directions, velocity, grad, gradw, weights, g, h, k, curvature, indices):
    wx = x[0] * u[0] + x[1] * u[1] + x[2] * u[2]
    vx = (u[0] - wx * x[0], u[1] - wx * x[1], u[2] - wx * x[2])
    pp = vx[0] * vx[0] + vx[1] * vx[1] + vx[2] * vx[2]
    horizontal = structure = vertical_flux = mass = 0.
    m0 = m1 = m2 = 0.
    for j in range(len(g)):
        target = j if indices is None else indices[j]
        y = directions[target]
        uy = velocity[target]
        wy = y[0] * uy[0] + y[1] * uy[1] + y[2] * uy[2]
        vy = (uy[0] - wy * y[0], uy[1] - wy * y[1], uy[2] - wy * y[2])
        p = _transport(vx[0], vx[1], vx[2], x[0], x[1], x[2], y[0], y[1], y[2])
        back = _transport(vy[0], vy[1], vy[2], y[0], y[1], y[2], x[0], x[1], x[2])
        dw = wy - wx
        vv = vy[0] * vy[0] + vy[1] * vy[1] + vy[2] * vy[2]
        vp = vy[0] * p[0] + vy[1] * p[1] + vy[2] * p[2]
        gj, hj, kj = g[j], h[j], k[j]
        q = gj * (vv + pp + dw * dw) - 2 * hj * vp
        divergence = grad[target, 0, 0] + grad[target, 1, 1] + grad[target, 2, 2]
        integrand = (divergence + 2 * curvature * wx) * q
        for a in range(3):
            b = gradw[target, a] - curvature * vy[a]
            integrand += 2 * dw * (gj * vy[a] - hj * p[a]) * b
            for bidx in range(3):
                projection = (1. if a == bidx else 0.) - y[a] * y[bidx]
                strain = (grad[target, a, bidx] + grad[target, bidx, a]) / 2
                strain += curvature * wy * projection
                tensor = (
                    gj * vy[a] * vy[bidx]
                    - hj * (vy[a] * p[bidx] + p[a] * vy[bidx])
                    + kj * p[a] * p[bidx]
                    + (gj - kj) * pp * projection / 2
                )
                integrand += 2 * tensor * strain
        weight = weights[target]
        horizontal += weight * integrand
        structure += weight * q
        vertical_flux += weight * dw * q
        m0 += weight * dw * (hj * back[0] - gj * vx[0] + gj * dw * x[0])
        m1 += weight * dw * (hj * back[1] - gj * vx[1] + gj * dw * x[1])
        m2 += weight * dw * (hj * back[2] - gj * vx[2] + gj * dw * x[2])
        mass += weight * gj
    return -0.25 * horizontal, structure, vertical_flux, m0, m1, m2, mass


@njit(cache=True)
def accumulate_fused(x, u, directions, velocity, grad, gradw, weights, g, h, k, curvature, indices):
    wx = x[0] * u[0] + x[1] * u[1] + x[2] * u[2]
    vx = (u[0] - wx * x[0], u[1] - wx * x[1], u[2] - wx * x[2])
    pp = vx[0] * vx[0] + vx[1] * vx[1] + vx[2] * vx[2]
    horizontal = structure = flux = mass = 0.
    m0 = m1 = m2 = 0.
    iso = mixed = sh = sv = fn = fm = 0.
    for j in range(len(g)):
        target = j if indices is None else indices[j]
        y, uy = directions[target], velocity[target]
        wy = y[0] * uy[0] + y[1] * uy[1] + y[2] * uy[2]
        vy = (uy[0] - wy * y[0], uy[1] - wy * y[1], uy[2] - wy * y[2])
        p = _transport(vx[0], vx[1], vx[2], x[0], x[1], x[2], y[0], y[1], y[2])
        back = _transport(vy[0], vy[1], vy[2], y[0], y[1], y[2], x[0], x[1], x[2])
        dw = wy - wx
        vv = vy[0] * vy[0] + vy[1] * vy[1] + vy[2] * vy[2]
        vp = vy[0] * p[0] + vy[1] * p[1] + vy[2] * p[2]
        gj, hj, kj = g[j], h[j], k[j]
        q = gj * (vv + pp + dw * dw) - 2 * hj * vp
        qh = gj * (vv + pp) - 2 * hj * vp
        qv = gj * dw * dw
        divergence = grad[target, 0, 0] + grad[target, 1, 1] + grad[target, 2, 2]
        hd = divergence + 2 * curvature * wx
        integrand = hd * q
        iv = hd * qh / 2
        mv = hd * qv - 2 * curvature * dw * (hj * vp - gj * pp)
        for a in range(3):
            integrand += 2 * dw * (gj * vy[a] - hj * p[a]) * (gradw[target, a] - curvature * vy[a])
            mv += 2 * dw * (gj * vy[a] - hj * p[a]) * gradw[target, a]
            for b in range(3):
                projection = (1. if a == b else 0.) - y[a] * y[b]
                strain = (grad[target, a, b] + grad[target, b, a]) / 2
                tensor = (gj * vy[a] * vy[b] - hj * (vy[a] * p[b] + p[a] * vy[b])
                          + kj * p[a] * p[b] + (gj - kj) * pp * projection / 2)
                integrand += 2 * tensor * (strain + curvature * wy * projection)
                iv += tensor * (strain + curvature * wx * projection)
        weight = weights[target]
        horizontal += weight * integrand
        structure += weight * q
        flux += weight * dw * q
        m0 += weight * dw * (hj * back[0] - gj * vx[0] + gj * dw * x[0])
        m1 += weight * dw * (hj * back[1] - gj * vx[1] + gj * dw * x[1])
        m2 += weight * dw * (hj * back[2] - gj * vx[2] + gj * dw * x[2])
        mass += weight * gj
        iso += weight * iv
        mixed += weight * mv
        sh += weight * qh
        sv += weight * qv
        fn += weight * dw * qv
        fm += weight * dw * qh
    return (-0.25 * horizontal, structure, flux, m0, m1, m2, mass,
            -0.25 * iso, -0.25 * mixed, sh, sv, fn, fm)


@njit(inline="always")
def _transport_scalar(v, y, x):
    cosine = min(1., max(-1., y[0] * x[0] + y[1] * x[1] + y[2] * x[2]))
    # Avoid cancellation in 1 + cosine for nearly antipodal directions.
    if cosine < -0.5:
        return _transport(v[0], v[1], v[2], y[0], y[1], y[2], x[0], x[1], x[2])
    a0 = y[1] * x[2] - y[2] * x[1]
    a1 = y[2] * x[0] - y[0] * x[2]
    a2 = y[0] * x[1] - y[1] * x[0]
    b0 = a1 * v[2] - a2 * v[1]
    b1 = a2 * v[0] - a0 * v[2]
    b2 = a0 * v[1] - a1 * v[0]
    factor = 1. / (1. + cosine)
    return (v[0] + b0 + (a1 * b2 - a2 * b1) * factor,
            v[1] + b1 + (a2 * b0 - a0 * b2) * factor,
            v[2] + b2 + (a0 * b1 - a1 * b0) * factor)


@njit(cache=True)
def filter_velocity_tensor(x, directions, velocity, weights, g, h, k, indices):
    vector = np.zeros(3)
    tensor = np.zeros((3, 3))
    mass = 0.
    for j in range(len(indices)):
        target = indices[j]
        y, v = directions[target], velocity[target]
        transported = _transport_scalar(v, y, x)
        vr = transported[0] * x[0] + transported[1] * x[1] + transported[2] * x[2]
        vh = (transported[0] - vr * x[0], transported[1] - vr * x[1], transported[2] - vr * x[2])
        hh = vh[0]**2 + vh[1]**2 + vh[2]**2
        gj, hj, kj = g[j], h[j], k[j]
        weight = weights[target]
        mass += weight * gj
        for a in range(3):
            vector[a] += weight * (hj * vh[a] + gj * vr * x[a])
            for b in range(3):
                projection = (1. if a == b else 0.) - x[a] * x[b]
                tensor[a, b] += weight * (
                    kj * vh[a] * vh[b] + (gj - kj) * hh * projection / 2
                    + hj * vr * (vh[a] * x[b] + x[a] * vh[b])
                    + gj * vr * vr * x[a] * x[b]
                )
    return vector, tensor, mass


@njit(cache=True)
def filter_velocity_only(x, directions, velocity, weights, g, h, indices):
    vector = np.zeros(3)
    mass = 0.
    for j in range(len(indices)):
        target = indices[j]
        y, v = directions[target], velocity[target]
        transported = _transport_scalar(v, y, x)
        vr = transported[0] * x[0] + transported[1] * x[1] + transported[2] * x[2]
        weight = weights[target]
        mass += weight * g[j]
        for a in range(3):
            vector[a] += weight * (h[j] * (transported[a] - vr * x[a]) + g[j] * vr * x[a])
    return vector, mass

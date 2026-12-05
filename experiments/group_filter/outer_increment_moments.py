"""Experimental moment-only increment accumulator for radial-stencil levels."""

from numba import njit

from lossett.calc._group_numba import _transport


@njit(cache=True)
def accumulate_outer_moments(x, u, directions, velocity, weights, g, h, indices):
    """Return structure, flux, mixed vector and four split radial moments."""
    wx = x[0] * u[0] + x[1] * u[1] + x[2] * u[2]
    vx = (u[0] - wx * x[0], u[1] - wx * x[1], u[2] - wx * x[2])
    pp = vx[0] * vx[0] + vx[1] * vx[1] + vx[2] * vx[2]
    structure = flux = m0 = m1 = m2 = sh = sv = fn = fm = 0.
    for j in range(len(indices)):
        target = indices[j]
        y, uy = directions[target], velocity[target]
        wy = y[0] * uy[0] + y[1] * uy[1] + y[2] * uy[2]
        vy = (uy[0] - wy * y[0], uy[1] - wy * y[1], uy[2] - wy * y[2])
        p = _transport(vx[0], vx[1], vx[2], x[0], x[1], x[2], y[0], y[1], y[2])
        back = _transport(vy[0], vy[1], vy[2], y[0], y[1], y[2], x[0], x[1], x[2])
        dw = wy - wx
        vv = vy[0] * vy[0] + vy[1] * vy[1] + vy[2] * vy[2]
        vp = vy[0] * p[0] + vy[1] * p[1] + vy[2] * p[2]
        gj, hj = g[j], h[j]
        q = gj * (vv + pp + dw * dw) - 2 * hj * vp
        qh = gj * (vv + pp) - 2 * hj * vp
        qv = gj * dw * dw
        weight = weights[target]
        structure += weight * q
        flux += weight * dw * q
        m0 += weight * dw * (hj * back[0] - gj * vx[0] + gj * dw * x[0])
        m1 += weight * dw * (hj * back[1] - gj * vx[1] + gj * dw * x[1])
        m2 += weight * dw * (hj * back[2] - gj * vx[2] + gj * dw * x[2])
        sh += weight * qh
        sv += weight * qv
        fn += weight * dw * qv
        fm += weight * dw * qh
    return structure, flux, m0, m1, m2, sh, sv, fn, fm

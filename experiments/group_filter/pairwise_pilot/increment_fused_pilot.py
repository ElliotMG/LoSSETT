"""Experimental fused total and decomposed increment pair accumulation."""

import numpy as np
from numba import njit

from .les_row_cache_pilot import CachedLESMapCalculator
from lossett.calc._group_numba import _transport
from lossett.calc.group_increments import (
    reconstruct_group_vertical,
    reconstruct_group_vertical_decomposition,
)


@njit(cache=True)
def accumulate_fused(x, u, directions, velocity, grad, gradw, weights, g, h, k, curvature, indices):
    wx = x[0] * u[0] + x[1] * u[1] + x[2] * u[2]
    vx = (u[0] - wx * x[0], u[1] - wx * x[1], u[2] - wx * x[2])
    pp = vx[0] * vx[0] + vx[1] * vx[1] + vx[2] * vx[2]
    horizontal = structure = flux = mass = 0.
    m0 = m1 = m2 = 0.
    iso = mixed = sh = sv = fn = fm = 0.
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


class FusedIncrementMapCalculator(CachedLESMapCalculator):
    def increment_at(self, row, col, *, decomposition=True):
        if not decomposition:
            return super().increment_at(row, col, decomposition=False)
        self._origin_is_pole(row, col)
        origin = self.points[row, col]
        index = row * self.nlon + col
        indices, (g, h, k) = self.shifted_ring(row, col, "G")
        raw, split = [], []
        for level in range(3):
            result = accumulate_fused(
                origin, self.velocities[level][index], self.directions, self.velocities[level],
                self.gradients[level], self.gradw[level], self.weights, g, h, k,
                1 / self.radii[level], indices)
            raw.append(result[:7])
            split.append(result[7:])
        raw, split = np.asarray(raw), np.asarray(split)
        velocities = np.stack([v[index] for v in self.velocities])
        coordinate, options = self.vertical_coordinate_and_options()
        vertical = reconstruct_group_vertical(
            coordinate, self.radii, origin, velocities, raw[:, 1], raw[:, 2], raw[:, 3:6], **options)
        vertical_split = reconstruct_group_vertical_decomposition(
            coordinate, self.radii, origin, velocities, split[:, 2], split[:, 3],
            split[:, 4], split[:, 5], raw[:, 3:6], **options)
        result = np.array([raw[1, 0] + vertical[1], split[1, 0], split[1, 0],
                           vertical_split["vertical_normal"][1],
                           split[1, 1] + vertical_split["vertical_mixed"][1]])
        return result, raw[1, 6]

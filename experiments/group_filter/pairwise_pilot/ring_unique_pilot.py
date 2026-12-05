"""Experimental exact-value deduplication of ring moment arguments."""

import time

import numpy as np

from .les_row_cache_pilot import CachedLESMapCalculator
from lossett.filtering.group_kernels import mollifier_fiber_moments, mollifier_les_fiber_moments


class UniqueMomentMapCalculator(CachedLESMapCalculator):
    def ring(self, row, kind):
        key = row, kind
        if key not in self.rings:
            start = time.perf_counter()
            mu = np.clip(self.directions @ self.points[row, 0], -1, 1)
            radius = 4 if kind == "G" else 2
            indices = np.flatnonzero(mu >= np.cos(radius * self.scale) - 64 * np.finfo(float).eps)
            unique, inverse = np.unique(mu[indices], return_inverse=True)
            unique_moments = (mollifier_fiber_moments if kind == "G" else mollifier_les_fiber_moments)(
                unique, self.scale
            )
            moments = tuple(moment[inverse] for moment in unique_moments)
            mass = self.weights[indices] @ moments[0]
            if abs(mass - 1) > self.quadrature_tolerance:
                raise ValueError(f"{kind} kernel mass at latitude row {row} is {mass}")
            self.rings[key] = indices, moments
            self.ring_builds += 1
            self.ring_build_wall += time.perf_counter() - start
        return self.rings[key]

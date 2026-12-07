"""Experimental fused total and decomposed increment pair accumulation."""

import numpy as np

from .les_row_cache_pilot import CachedLESMapCalculator
from lossett.calc._group_numba import accumulate_fused
from lossett.calc.group_increments import (
    reconstruct_group_vertical,
    reconstruct_group_vertical_decomposition,
)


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

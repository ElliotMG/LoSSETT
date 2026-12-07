"""Experimental vector-only outer-level filters for the cached LES calculation."""

import time

from .les_row_cache_pilot import CachedLESMapCalculator
from lossett.calc._group_numba import filter_velocity_only


class VectorOuterLESMapCalculator(CachedLESMapCalculator):
    """Use vector-only filtering at the two radial-stencil levels during LES."""

    def __init__(self, *args, **kwargs):
        self._in_les = False
        self.vector_only_calls = 0
        super().__init__(*args, **kwargs)

    def les_at(self, row, col, *, decomposition=True):
        if self._in_les:
            raise RuntimeError("recursive LES calculation is not supported")
        self._in_les = True
        try:
            return super().les_at(row, col, decomposition=decomposition)
        finally:
            self._in_les = False

    def filter_at(self, level, row, col):
        if not self._in_les or level == 1:
            return super().filter_at(level, row, col)
        self.filter_calls += 1
        self.vector_only_calls += 1
        start = time.perf_counter()
        indices, (g, h, _) = self.shifted_ring(row, col, "H")
        vector, mass = filter_velocity_only(self.points[row, col], self.directions, self.velocities[level],
                                            self.weights, g, h, indices)
        self.filter_wall += time.perf_counter() - start
        return vector, None, mass

"""Experimental bounded cache for the DYAMOND map calculator's middle shell."""

from collections import OrderedDict
import time

from .dyamond_fast_maps import MapCalculator


class MeasuredMapCalculator(MapCalculator):
    def __init__(self, *args, **kwargs):
        self.filter_calls = 0
        self.filter_wall = 0.
        self.ring_builds = 0
        self.ring_build_wall = 0.
        super().__init__(*args, **kwargs)

    def ring(self, row, kind):
        missing = (row, kind) not in self.rings
        start = time.perf_counter()
        result = super().ring(row, kind)
        if missing:
            self.ring_builds += 1
            self.ring_build_wall += time.perf_counter() - start
        return result

    def filter_at(self, level, row, col):
        self.filter_calls += 1
        start = time.perf_counter()
        result = super().filter_at(level, row, col)
        self.filter_wall += time.perf_counter() - start
        return result


class CachedLESMapCalculator(MeasuredMapCalculator):
    """Keep up to three middle-shell rows of complete filter results."""

    def __init__(self, *args, **kwargs):
        self.filtered_rows = OrderedDict()
        self.cache_hits = 0
        super().__init__(*args, **kwargs)

    def filter_at(self, level, row, col):
        if level != 1:
            return super().filter_at(level, row, col)
        if row not in self.filtered_rows:
            if len(self.filtered_rows) == 3:
                self.filtered_rows.popitem(last=False)
            self.filtered_rows[row] = {}
        self.filtered_rows.move_to_end(row)
        cached = self.filtered_rows[row]
        if col not in cached:
            cached[col] = super().filter_at(level, row, col)
        else:
            self.cache_hits += 1
        return cached[col]

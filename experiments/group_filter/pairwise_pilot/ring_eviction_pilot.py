"""Experimental bounded least-recently-used cache for spherical ring geometry."""

from collections import OrderedDict

from .les_row_cache_pilot import CachedLESMapCalculator


class BoundedRingMapCalculator(CachedLESMapCalculator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rings = OrderedDict()
        self.ring_evictions = 0

    def ring(self, row, kind):
        key = row, kind
        result = super().ring(row, kind)
        self.rings.move_to_end(key)
        if len(self.rings) > 6:
            self.rings.popitem(last=False)
            self.ring_evictions += 1
        return result

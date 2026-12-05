"""Combine independently tested map optimizations for a full-map pilot."""

from .increment_fused_pilot import FusedIncrementMapCalculator
from .les_vector_filter_pilot import VectorOuterLESMapCalculator
from .ring_eviction_pilot import BoundedRingMapCalculator
from .ring_unique_pilot import UniqueMomentMapCalculator


class CombinedMapCalculator(FusedIncrementMapCalculator, VectorOuterLESMapCalculator,
                            BoundedRingMapCalculator, UniqueMomentMapCalculator):
    """Combine fused increments, LES reuse, exact moment reuse and bounded rings."""

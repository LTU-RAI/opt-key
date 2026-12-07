"""The keyframe samplers the paper compares MSA against."""
from optkey.baselines.entropy import Entropy, EntropyOnline
from optkey.baselines.fixed_distance import FixedDistance, FixedDistanceOnline
from optkey.baselines.spaciousness import Spaciousness, SpaciousnessOnline

__all__ = ["Entropy", "EntropyOnline", "FixedDistance", "FixedDistanceOnline",
           "Spaciousness", "SpaciousnessOnline"]

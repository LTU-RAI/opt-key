"""opt-key: the Minimal Subset Approach (MSA) for informed keyframe sampling.

``RMIP_Online`` is MSA's online sampler: give it candidates with :meth:`RMIP_Online.update`
(index, pose, descriptor) and it returns the ones it accepts. The baselines the paper compares
against are in :mod:`optkey.baselines`.
"""
from optkey.keyframe import Keyframe, Keyframes
from optkey.rmip import RMIP_Online
from optkey.version import __version__

__all__ = ["RMIP_Online", "Keyframe", "Keyframes", "__version__"]

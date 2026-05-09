"""specgamma: Adaptive speculation-length controller for speculative decoding."""

from .profiles import AcceptanceProfile, ConstantProfile, MixedProfile, NoisyProfile
from .bandit import ThompsonSamplingBandit
from .simulator import SpeculativeDecodingSimulator
from .controller import AdaptiveGammaController

__version__ = "0.1.0"
__all__ = [
    "AcceptanceProfile",
    "ConstantProfile",
    "MixedProfile",
    "NoisyProfile",
    "ThompsonSamplingBandit",
    "SpeculativeDecodingSimulator",
    "AdaptiveGammaController",
]

"""Acceptance probability profiles for speculative decoding simulation.

In speculative decoding, the draft model proposes gamma tokens. Each draft
token at position i is accepted with probability p(i), independent of other
positions (conditioned on reaching position i). These profiles model how
p(i) varies across draft positions and across different phases of generation.
"""

import numpy as np
from abc import ABC, abstractmethod


class AcceptanceProfile(ABC):
    """Base class for token acceptance probability profiles."""

    @abstractmethod
    def get_probability(self, position: int, tokens_so_far: int) -> float:
        """Return acceptance probability for a draft token.

        Args:
            position: Index within the current draft (0-indexed).
            tokens_so_far: Total tokens generated before this step.
        """
        pass


class ConstantProfile(AcceptanceProfile):
    """Constant acceptance probability at all draft positions.

    This is the standard model used in most speculative decoding analysis.
    Each draft token is accepted with probability `rate` regardless of its
    position in the draft sequence.
    """

    def __init__(self, rate: float = 0.8):
        if not 0.0 < rate < 1.0:
            raise ValueError("rate must be in (0, 1)")
        self.rate = rate

    def get_probability(self, position: int, tokens_so_far: int) -> float:
        return self.rate

    def __repr__(self) -> str:
        return f"ConstantProfile(rate={self.rate})"


class MixedProfile(AcceptanceProfile):
    """Profile that switches acceptance rates at token boundaries.

    Models realistic generation where different output regions have different
    predictability. For example, a model generating a code block followed by
    a natural language explanation followed by mathematical reasoning will
    have high, medium, and low acceptance rates respectively.

    Segments are defined as (token_count, acceptance_rate) tuples. The profile
    switches to the next segment's rate once the cumulative token count crosses
    the segment boundary.
    """

    def __init__(self, segments: list):
        """
        Args:
            segments: List of (token_count, acceptance_rate) tuples.
                      Each segment covers token_count tokens at the given rate.
        """
        self.segments = segments
        self._boundaries = []
        cumulative = 0
        for count, rate in segments:
            cumulative += count
            self._boundaries.append((cumulative, rate))

    def get_probability(self, position: int, tokens_so_far: int) -> float:
        for boundary, rate in self._boundaries:
            if tokens_so_far < boundary:
                return rate
        return self._boundaries[-1][1]

    def get_regime_label(self, tokens_so_far: int) -> int:
        """Return the index of the current regime."""
        for i, (boundary, _) in enumerate(self._boundaries):
            if tokens_so_far < boundary:
                return i
        return len(self._boundaries) - 1

    def __repr__(self) -> str:
        segs = ", ".join(f"({c}, {r})" for c, r in self.segments)
        return f"MixedProfile([{segs}])"


class NoisyProfile(AcceptanceProfile):
    """Wraps another profile and adds Gaussian noise to acceptance probabilities.

    Simulates the natural variance in acceptance rates that occurs in real
    speculative decoding, where token-level acceptance is not perfectly
    deterministic even within a regime.
    """

    def __init__(self, base_profile: AcceptanceProfile, noise_std: float = 0.03,
                 seed: int = 42):
        self.base_profile = base_profile
        self.noise_std = noise_std
        self.rng = np.random.RandomState(seed)

    def get_probability(self, position: int, tokens_so_far: int) -> float:
        p = self.base_profile.get_probability(position, tokens_so_far)
        p += self.rng.normal(0, self.noise_std)
        return float(np.clip(p, 0.01, 0.99))

    def get_regime_label(self, tokens_so_far: int) -> int:
        if hasattr(self.base_profile, "get_regime_label"):
            return self.base_profile.get_regime_label(tokens_so_far)
        return 0

    def __repr__(self) -> str:
        return f"NoisyProfile({self.base_profile}, noise_std={self.noise_std})"

"""Speculative decoding simulation engine.

Simulates the token-level dynamics of speculative decoding without requiring
actual model inference. Uses acceptance probability profiles to model the
draft-target agreement and computes throughput metrics.

Key formula:
    E[tokens_per_step] = sum_{k=0}^{gamma} prod_{j=0}^{k-1} p[j]
                       = 1 + p[0] + p[0]*p[1] + ... + p[0]*...*p[gamma-1]

    cost_per_step = gamma * draft_cost + verify_cost

    throughput = E[tokens_per_step] / cost_per_step
"""

import numpy as np
from .profiles import AcceptanceProfile


class SpeculativeDecodingSimulator:
    """Simulates speculative decoding with configurable parameters.

    The simulator models the core loop of speculative decoding:
    1. Draft model proposes gamma tokens
    2. Target model verifies all gamma tokens in one pass
    3. Tokens accepted up to first rejection; recovery token always produced
    """

    def __init__(self, draft_cost_ratio: float = 0.1, seed: int = 42):
        """
        Args:
            draft_cost_ratio: Cost of one draft forward pass relative to
                one target verification pass. Typical range: 0.05 to 0.2,
                reflecting draft models that are 5x to 20x smaller.
        """
        self.draft_cost_ratio = draft_cost_ratio
        self.rng = np.random.RandomState(seed)

    def step_cost(self, gamma: int) -> float:
        """Wall-clock cost of one speculative decoding step (normalized)."""
        return gamma * self.draft_cost_ratio + 1.0

    def simulate_step(self, gamma: int, profile: AcceptanceProfile,
                      tokens_so_far: int) -> int:
        """Simulate one step, returning the number of tokens produced.

        Tokens produced = (accepted draft tokens) + 1 (recovery/bonus token).
        Minimum is 1 (all drafts rejected, recovery token produced).
        Maximum is gamma + 1 (all drafts accepted, bonus token produced).
        """
        accepted = 0
        for i in range(gamma):
            p = profile.get_probability(i, tokens_so_far + accepted)
            if self.rng.random() < p:
                accepted += 1
            else:
                break
        return accepted + 1

    def simulate_generation(self, total_tokens: int, gamma: int,
                            profile: AcceptanceProfile) -> dict:
        """Generate total_tokens using fixed gamma.

        Returns:
            Dictionary with throughput, cost, and per-step trace.
        """
        tokens_generated = 0
        total_cost = 0.0
        num_steps = 0
        gamma_trace = []

        while tokens_generated < total_tokens:
            produced = self.simulate_step(gamma, profile, tokens_generated)
            cost = self.step_cost(gamma)
            tokens_generated += produced
            total_cost += cost
            num_steps += 1
            gamma_trace.append(gamma)

        return {
            "tokens": tokens_generated,
            "cost": total_cost,
            "throughput": tokens_generated / total_cost,
            "steps": num_steps,
            "tokens_per_step": tokens_generated / num_steps,
            "gamma_trace": gamma_trace,
        }

    def theoretical_throughput(self, gamma: int, acceptance_rate: float) -> float:
        """Compute theoretical throughput for constant acceptance rate.

        E[tokens] = (1 - alpha^(gamma+1)) / (1 - alpha)
        throughput = E[tokens] / (gamma * c_d + 1)
        """
        alpha = acceptance_rate
        expected = (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)
        return expected / self.step_cost(gamma)

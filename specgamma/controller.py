"""Adaptive gamma controller: rate-tracking speculation length selection.

Uses maximum likelihood estimation of the per-token acceptance rate from a
sliding window of recent observations, then computes the theoretically
optimal gamma for that rate. Adapts within ~15 steps of a regime change.
"""

from collections import deque
from .simulator import SpeculativeDecodingSimulator
from .profiles import AcceptanceProfile


class AdaptiveGammaController:
    """Selects speculation length by tracking the acceptance rate online.

    Instead of treating gamma selection as a bandit problem (which requires
    expensive exploration across all arms), this controller:
    1. Maintains a sliding window of (accepted, rejected) counts
    2. Computes the MLE of the acceptance rate from the window
    3. Evaluates all candidate gamma values analytically and picks the optimum

    The MLE for sequential acceptance trials with early stopping is:
        alpha_hat = total_accepted / (total_accepted + total_rejections)
    where a rejection event occurs at most once per step (at the first
    rejected draft position).
    """

    def __init__(self, max_gamma: int = 10, draft_cost_ratio: float = 0.1,
                 window_size: int = 15, seed: int = 42):
        """
        Args:
            max_gamma: Maximum speculation length to consider (1 to max_gamma).
            draft_cost_ratio: Draft-to-target cost ratio.
            window_size: Number of recent steps used for rate estimation.
                Smaller values adapt faster but produce noisier estimates.
            seed: Random seed for reproducibility.
        """
        self.max_gamma = max_gamma
        self.draft_cost_ratio = draft_cost_ratio
        self.simulator = SpeculativeDecodingSimulator(draft_cost_ratio, seed=seed)
        self.window = deque(maxlen=window_size)

    @property
    def alpha_estimate(self) -> float:
        """MLE of acceptance rate from the sliding window."""
        if not self.window:
            return 0.7  # uninformative initial guess
        total_accepted = sum(a for a, _ in self.window)
        total_rejected = sum(r for _, r in self.window)
        denom = total_accepted + total_rejected
        if denom == 0:
            return 0.7
        return total_accepted / denom

    def _optimal_gamma(self, alpha: float) -> int:
        """Find gamma that maximizes throughput for a given acceptance rate.

        throughput(gamma) = E[tokens] / cost
        E[tokens] = (1 - alpha^(gamma+1)) / (1 - alpha)
        cost = gamma * draft_cost_ratio + 1
        """
        alpha = max(0.05, min(0.99, alpha))
        best_gamma = 1
        best_throughput = 0.0
        for g in range(1, self.max_gamma + 1):
            expected_tokens = (1.0 - alpha ** (g + 1)) / (1.0 - alpha)
            cost = g * self.draft_cost_ratio + 1.0
            throughput = expected_tokens / cost
            if throughput > best_throughput:
                best_throughput = throughput
                best_gamma = g
        return best_gamma

    def simulate_generation(self, total_tokens: int,
                            profile: AcceptanceProfile) -> dict:
        """Generate tokens with adaptive gamma selection.

        Returns dict with throughput, gamma history, alpha history, and step count.
        """
        tokens_generated = 0
        total_cost = 0.0
        num_steps = 0
        gamma_trace = []
        alpha_trace = []

        while tokens_generated < total_tokens:
            alpha = self.alpha_estimate
            gamma = self._optimal_gamma(alpha)

            produced = self.simulator.simulate_step(
                gamma, profile, tokens_generated
            )
            cost = self.simulator.step_cost(gamma)

            # Update sliding window with MLE-compatible statistics:
            # accepted = number of draft tokens accepted
            # rejected = 1 if a rejection occurred, 0 if all drafts passed
            accepted = produced - 1
            if produced <= gamma:
                # Draft token at position `accepted` was rejected
                self.window.append((accepted, 1))
            else:
                # All gamma drafts accepted (plus bonus token)
                self.window.append((gamma, 0))

            tokens_generated += produced
            total_cost += cost
            num_steps += 1
            gamma_trace.append(gamma)
            alpha_trace.append(alpha)

        return {
            "tokens": tokens_generated,
            "cost": total_cost,
            "throughput": tokens_generated / total_cost,
            "steps": num_steps,
            "tokens_per_step": tokens_generated / num_steps,
            "gamma_trace": gamma_trace,
            "alpha_trace": alpha_trace,
        }

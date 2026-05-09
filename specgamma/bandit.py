"""Thompson Sampling multi-armed bandit for speculation length selection.

Each arm corresponds to a gamma value (1 through max_gamma). The bandit
maintains Bayesian posteriors over the throughput reward for each arm
and selects arms by sampling from these posteriors.
"""

import numpy as np


class ThompsonSamplingBandit:
    """Normal-reward Thompson Sampling bandit.

    Maintains running statistics (mean, variance) for each arm and samples
    from the posterior Normal distribution to select the arm with the
    highest sampled mean.
    """

    def __init__(self, n_arms: int, prior_mean: float = 1.5,
                 prior_std: float = 1.0, seed: int = 42):
        self.n_arms = n_arms
        self.rng = np.random.RandomState(seed)

        self.counts = np.zeros(n_arms)
        self.sum_rewards = np.zeros(n_arms)
        self.sum_sq_rewards = np.zeros(n_arms)

        self.prior_mean = prior_mean
        self.prior_std = prior_std

    def select_arm(self) -> int:
        """Select an arm by sampling from posterior distributions."""
        sampled_means = np.zeros(self.n_arms)

        for i in range(self.n_arms):
            if self.counts[i] < 3:
                sampled_means[i] = self.rng.normal(self.prior_mean, self.prior_std)
            else:
                n = self.counts[i]
                mean = self.sum_rewards[i] / n
                var = max((self.sum_sq_rewards[i] / n) - mean ** 2, 1e-8)
                posterior_std = np.sqrt(var / n)
                sampled_means[i] = self.rng.normal(mean, posterior_std)

        return int(np.argmax(sampled_means))

    def update(self, arm: int, reward: float):
        """Record an observed reward for the given arm."""
        self.counts[arm] += 1
        self.sum_rewards[arm] += reward
        self.sum_sq_rewards[arm] += reward ** 2

    def decay(self, factor: float = 0.5):
        """Multiplicatively decay all statistics to allow adaptation."""
        self.counts *= factor
        self.sum_rewards *= factor
        self.sum_sq_rewards *= factor

    def mean_reward(self, arm: int) -> float:
        if self.counts[arm] == 0:
            return 0.0
        return self.sum_rewards[arm] / self.counts[arm]

    def get_stats(self) -> dict:
        """Return current statistics for all arms."""
        stats = {}
        for i in range(self.n_arms):
            stats[i + 1] = {
                "pulls": int(self.counts[i]),
                "mean_reward": round(self.mean_reward(i), 4),
            }
        return stats

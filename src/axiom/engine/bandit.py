"""Bandit models for best-arm identification in noisy environments.

Useful for A/B testing scenarios where the goal is to find the best
option among many with noisy measurements, without building a full
surrogate model.
"""

from __future__ import annotations

import numpy as np


class UCB1Bandit:
    """UCB1 bandit for best-arm identification.

    Tracks empirical means and confidence bounds for each arm.
    Selects the arm with the highest upper confidence bound.
    """

    def __init__(self, n_arms: int, c: float = 2.0):
        self.n_arms = n_arms
        self.c = c
        self.counts = np.zeros(n_arms, dtype=int)
        self.values = np.zeros(n_arms, dtype=float)
        self.total_pulls = 0

    def select(self) -> int:
        """Select the next arm to pull."""
        self.total_pulls += 1

        # Pull each untried arm first
        for i in range(self.n_arms):
            if self.counts[i] == 0:
                return i

        # UCB1: value + c * sqrt(ln(t) / n_i)
        ucb = self.values + self.c * np.sqrt(np.log(self.total_pulls) / self.counts)
        return int(np.argmax(ucb))

    def update(self, arm: int, reward: float) -> None:
        """Update the bandit with an observed reward."""
        self.counts[arm] += 1
        n = self.counts[arm]
        self.values[arm] = ((n - 1) / n) * self.values[arm] + (1 / n) * reward

    @property
    def best_arm(self) -> int:
        """Get the arm with the highest empirical mean."""
        if self.total_pulls == 0:
            return 0
        return int(np.argmax(self.values))

    @property
    def best_value(self) -> float:
        """Get the value of the best arm."""
        if self.total_pulls == 0:
            return 0.0
        return float(self.values[self.best_arm])


class ThompsonSamplingBandit:
    """Thompson sampling bandit for binary rewards.

    Uses Beta priors for each arm. Suitable for binary (success/failure)
    outcomes.
    """

    def __init__(self, n_arms: int, alpha: float = 1.0, beta: float = 1.0):
        self.n_arms = n_arms
        self.alphas = np.full(n_arms, alpha, dtype=float)
        self.betas = np.full(n_arms, beta, dtype=float)
        self.rng = np.random.default_rng()

    def select(self) -> int:
        """Select the next arm to pull via Thompson sampling."""
        samples = self.rng.beta(self.alphas, self.betas)
        return int(np.argmax(samples))

    def update(self, arm: int, reward: float) -> None:
        """Update the bandit with an observed reward (0 or 1)."""
        if reward > 0.5:
            self.alphas[arm] += 1
        else:
            self.betas[arm] += 1

    @property
    def best_arm(self) -> int:
        """Get the arm with the highest posterior mean."""
        means = self.alphas / (self.alphas + self.betas)
        return int(np.argmax(means))

    @property
    def best_value(self) -> float:
        """Get the posterior mean of the best arm."""
        means = self.alphas / (self.alphas + self.betas)
        return float(means[self.best_arm])


class GaussianThompsonBandit:
    """Thompson sampling bandit for Gaussian (continuous) rewards.

    Uses Normal-Gamma priors for each arm. Suitable for continuous
    noisy measurements.
    """

    def __init__(
        self,
        n_arms: int,
        prior_mean: float = 0.0,
        prior_var: float = 1e6,
        noise_var: float = 1.0,
    ):
        self.n_arms = n_arms
        self.means = np.full(n_arms, prior_mean, dtype=float)
        self.variances = np.full(n_arms, prior_var, dtype=float)
        self.counts = np.zeros(n_arms, dtype=int)
        self.noise_var = noise_var
        self.rng = np.random.default_rng()

    def select(self) -> int:
        """Select the next arm via Thompson sampling from posterior."""
        samples = self.rng.normal(self.means, np.sqrt(self.variances))
        return int(np.argmax(samples))

    def update(self, arm: int, reward: float) -> None:
        """Update the posterior for the given arm."""
        prior_var = self.variances[arm]
        prior_mean = self.means[arm]

        new_var = 1.0 / (1.0 / prior_var + 1.0 / self.noise_var)
        new_mean = new_var * (prior_mean / prior_var + reward / self.noise_var)

        self.variances[arm] = new_var
        self.means[arm] = new_mean
        self.counts[arm] += 1

    @property
    def best_arm(self) -> int:
        return int(np.argmax(self.means))

    @property
    def best_value(self) -> float:
        return float(self.means[self.best_arm])

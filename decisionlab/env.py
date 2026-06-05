"""Synthetic marketing environment with known potential outcomes."""
from typing import Callable

import numpy as np
from scipy.special import expit

from .exceptions import ConfigError, PolicyShapeError

# A policy maps a batch of contexts (n, d) to action probabilities (n, K).
Policy = Callable[[np.ndarray], np.ndarray]

_N_CONTINUOUS = 4
_N_BINARY = 2


class MarketingEnv:
    """A simulated next-best-action world with known potential outcomes.

    The ground truth (``theta``, ``costs``, ``value``) is fixed and
    deterministic; randomness lives only in the sampling methods, which take an
    explicit ``numpy`` ``Generator`` so results are reproducible.
    """

    def __init__(
        self,
        value: float = 1.0,
        costs: np.ndarray | None = None,
        theta: np.ndarray | None = None,
    ) -> None:
        self.d = _N_CONTINUOUS + _N_BINARY
        self.value = float(value)

        # theta has shape (K, d + 1); column 0 is the bias weight.
        # Baseline theta_0 is driven mainly by x_0 (with a binary-feature bump),
        # so p*(x, 0) ranges from near-0 (lost-causes) to near-1 (sure-things).
        # Each real action adds a feature-dependent effect with mixed sign, so
        # uplift is large-positive for some contexts and negative for others.
        if theta is None:
            theta_0 = np.array([0.0, 1.6, 0.0, 0.0, 0.0, 0.4, 0.0])
            delta_1 = np.array([0.4, 0.0, 1.4, 0.0, 0.0, 0.0, 0.0])
            delta_2 = np.array([0.6, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
            delta_3 = np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 1.2])
            theta = np.vstack(
                [theta_0, theta_0 + delta_1, theta_0 + delta_2, theta_0 + delta_3]
            )
        self.theta = np.asarray(theta, dtype=float)
        if self.theta.shape[1] != self.d + 1:
            raise ConfigError(
                f"theta must have {self.d + 1} columns (bias + {self.d} features)"
            )
        self.K = self.theta.shape[0]

        if costs is None:
            costs = np.array([0.0, 0.05, 0.08, 0.12])
        self.costs = np.asarray(costs, dtype=float)
        if self.costs.shape != (self.K,):
            raise ConfigError(f"costs must have shape ({self.K},)")
        if self.costs[0] != 0.0:
            raise ConfigError("cost of the control action (a=0) must be 0")

    # -- contexts ---------------------------------------------------------

    def sample_contexts(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw ``n`` contexts: 4 standard-normal + 2 Bernoulli(1/2) features."""
        continuous = rng.standard_normal((n, _N_CONTINUOUS))
        binary = rng.integers(0, 2, size=(n, _N_BINARY)).astype(float)
        return np.hstack([continuous, binary])

    def _phi(self, X: np.ndarray) -> np.ndarray:
        """Feature map: prepend a bias column of ones."""
        return np.hstack([np.ones((X.shape[0], 1)), X])

    # -- ground truth -----------------------------------------------------

    def p_true(self, X: np.ndarray) -> np.ndarray:
        """True conversion probability ``p*(x, a)``; shape ``(n, K)``."""
        return expit(self._phi(X) @ self.theta.T)

    def expected_reward(self, X: np.ndarray) -> np.ndarray:
        """Expected net reward ``value * p*(x, a) - cost(a)``; shape ``(n, K)``."""
        return self.value * self.p_true(X) - self.costs[None, :]

    def uplift(self, X: np.ndarray) -> np.ndarray:
        """True uplift ``u(x, a) = p*(x, a) - p*(x, 0)``; column 0 is zero."""
        p = self.p_true(X)
        return p - p[:, [0]]

    def optimal_action(self, X: np.ndarray) -> np.ndarray:
        """True optimal action ``a*(x) = argmax_a expected_reward``; shape ``(n,)``."""
        return np.argmax(self.expected_reward(X), axis=1)

    # -- policy values ----------------------------------------------------

    def policy_value(self, policy: Policy, X: np.ndarray) -> float:
        """Closed-form value V(pi) = mean_i sum_a pi(a|x_i) * expected_reward(x_i, a).

        Exact in the reward randomness (uses the known expected reward); the mean over
        X approximates E_x[...], so a large X gives the true value to high precision.
        """
        P = np.asarray(policy(X), dtype=float)
        if P.shape != (X.shape[0], self.K):
            raise PolicyShapeError(f"policy must return probabilities of shape (n, {self.K})")
        return float(np.mean(np.sum(P * self.expected_reward(X), axis=1)))

    def sample_actions(self, policy: Policy, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Sample one action per context from ``policy`` via inverse-CDF sampling."""
        P = np.asarray(policy(X), dtype=float)
        cdf = np.cumsum(P, axis=1)
        u = rng.random((X.shape[0], 1))
        return (u < cdf).argmax(axis=1)

    def sample_conversions(
        self, X: np.ndarray, actions: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Sample binary conversions (1/0) for the chosen actions from p*(x, a).

        The raw causal signal uplift models learn from, before we turn it into money
        via the conversion value and action cost."""
        rows = np.arange(X.shape[0])
        p = self.p_true(X)[rows, actions]
        return (rng.random(X.shape[0]) < p).astype(int)

    def sample_rewards(
        self, X: np.ndarray, actions: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Sample realized net rewards ``value * Bernoulli(p*) - cost`` for the
        chosen ``actions``; shape ``(n,)``."""
        rows = np.arange(X.shape[0])
        p = self.p_true(X)[rows, actions]
        converted = rng.random(X.shape[0]) < p
        return self.value * converted - self.costs[actions]

    def monte_carlo_value(
        self, policy: Policy, X: np.ndarray, rng: np.random.Generator
    ) -> float:
        """Monte-Carlo estimate of ``V(pi)``: sample actions from ``policy``,
        observe realized rewards, and average. Used to cross-check the
        closed-form value."""
        actions = self.sample_actions(policy, X, rng)
        return float(np.mean(self.sample_rewards(X, actions, rng)))

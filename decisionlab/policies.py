"""Decision policies: logging policies and online contextual bandits."""
from typing import Callable, Optional

import numpy as np

from .exceptions import ConfigError

# Type alias documenting the policy contract: contexts (n, d) -> probs (n, K).
Policy = Callable[[np.ndarray], np.ndarray]


def uniform_policy(n_actions: int) -> Policy:
    """Policy that picks every action with equal probability 1/K.

    Handy as a logging policy: uniform exploration makes IPS provably unbiased.
    """

    def policy(X: np.ndarray) -> np.ndarray:
        # Every row is the same: 1/K spread evenly across the K actions.
        return np.full((X.shape[0], n_actions), 1.0 / n_actions)

    return policy


def deterministic_policy(action_fn: Callable[[np.ndarray], np.ndarray], n_actions: int) -> Policy:
    """Wrap a pick-one-action function into a one-hot policy.

    ``action_fn(X)`` returns an integer action per row; we put all the mass on it
    (pi(a|x) = 1 for the chosen a, 0 elsewhere). This is how greedy/argmax policies
    (optimal, uplift-greedy, bandit-greedy) fit the common (n, K) contract.
    """

    def policy(X: np.ndarray) -> np.ndarray:
        chosen = np.asarray(action_fn(X))
        probs = np.zeros((X.shape[0], n_actions))
        # Set a 1.0 in the column of the chosen action, for every row.
        probs[np.arange(X.shape[0]), chosen] = 1.0
        return probs

    return policy


class SoftmaxPolicy:
    """Stochastic logging policy: softmax over action scores, with an epsilon floor.

    temperature sets greediness (low -> almost argmax, high -> near uniform). epsilon
    mixes in uniform mass so every action keeps probability >= epsilon/K — the
    overlap/positivity OPE needs. Models a decent-but-still-exploring historical mu.
    """

    def __init__(
        self,
        score_fn: Callable[[np.ndarray], np.ndarray],
        temperature: float = 1.0,
        epsilon: float = 0.0,
    ) -> None:
        if temperature <= 0:
            raise ConfigError("temperature must be > 0")
        if not (0.0 <= epsilon < 1.0):
            raise ConfigError("epsilon must be in [0, 1)")
        self.score_fn = score_fn
        self.temperature = float(temperature)
        self.epsilon = float(epsilon)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        scores = np.asarray(self.score_fn(X), dtype=float)  # shape (n, K)
        n_actions = scores.shape[1]

        # Scale by temperature: dividing by a small number sharpens the contrast
        # between actions (greedier); dividing by a large number flattens it.
        logits = scores / self.temperature

        # Numerical-stability trick: subtract each row's max before exponentiating
        # so we never call exp() on a large number and overflow. This does not
        # change the result, because softmax is invariant to a per-row constant.
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        softmax = exp / exp.sum(axis=1, keepdims=True)

        # Mix with the uniform distribution so no probability is ever exactly 0.
        # Result still sums to 1 per row: (1-eps)*softmax sums to (1-eps), plus
        # eps spread over K actions sums to eps.
        return (1.0 - self.epsilon) * softmax + self.epsilon / n_actions


# ===========================================================================
# Online contextual bandits (Phase 4)
#
# Unlike the policies above (which are fixed and evaluated offline), these
# *learn while acting*. Each round they see a context, choose an action, observe
# the reward, and update their model — trading off exploration (try uncertain
# actions to learn) against exploitation (take the action that looks best now).
# Both LinUCB and Thompson sampling assume the reward is roughly linear in a
# feature vector z (here z = [1, x]) and keep a per-action linear model.
# ===========================================================================


class _LinearArm:
    """Per-action ridge state for a linear bandit.

    Maintains A^{-1} (where A = lambda*I + sum_t z_t z_t^T) and b = sum_t r_t z_t, so
    the weight estimate is theta = A^{-1} b and z^T A^{-1} z measures uncertainty in
    direction z. Updated in place by Sherman-Morrison (rank-1) — we never re-invert.
    """

    def __init__(self, dim: int, lam: float = 1.0) -> None:
        # A starts at lambda*I, so A^{-1} starts at (1/lambda)*I.
        self.A_inv = np.eye(dim) / lam
        self.b = np.zeros(dim)

    @property
    def theta(self) -> np.ndarray:
        """Current reward-weight estimate, theta = A^{-1} b."""
        return self.A_inv @ self.b

    def update(self, z: np.ndarray, reward: float) -> None:
        """Fold one observation (features z, reward) into the model."""
        # Sherman-Morrison: how A^{-1} changes when we add z z^T to A.
        A_inv_z = self.A_inv @ z
        denominator = 1.0 + z @ A_inv_z
        self.A_inv -= np.outer(A_inv_z, A_inv_z) / denominator
        self.b += reward * z


class LinUCB:
    """Linear UCB bandit: pick argmax_a [ theta_a . z + alpha * sqrt(z^T A_a^{-1} z) ].

    The first term is the expected reward, the second an uncertainty bonus that
    shrinks as evidence accumulates — so under-tried actions get explored. alpha sets
    how aggressively to explore.
    """

    def __init__(self, n_actions: int, dim: int, alpha: float = 1.0, lam: float = 1.0) -> None:
        self.arms = [_LinearArm(dim, lam) for _ in range(n_actions)]
        self.alpha = float(alpha)

    def select(self, z: np.ndarray) -> int:
        scores = []
        for arm in self.arms:
            mean = arm.theta @ z
            uncertainty_bonus = self.alpha * np.sqrt(z @ (arm.A_inv @ z))
            scores.append(mean + uncertainty_bonus)
        return int(np.argmax(scores))

    def update(self, action: int, z: np.ndarray, reward: float) -> None:
        self.arms[action].update(z, reward)


class LinearThompsonSampling:
    """Linear Thompson sampling: a Gaussian posterior per action.

    Each round draw theta_tilde_a ~ Normal(theta_a, sigma^2 A_a^{-1}) and pick
    argmax_a theta_tilde_a . z. Exploration is automatic (wide posterior -> sometimes
    optimistic draws), and the randomization copes better with delayed/batched
    feedback than a deterministic rule, which repeats one choice while it waits.
    """

    def __init__(self, n_actions: int, dim: int, sigma: float = 1.0, lam: float = 1.0,
                 rng: Optional[np.random.Generator] = None) -> None:
        self.arms = [_LinearArm(dim, lam) for _ in range(n_actions)]
        self.sigma = float(sigma)
        self.dim = dim
        self.rng = rng if rng is not None else np.random.default_rng()

    def select(self, z: np.ndarray) -> int:
        scores = []
        for arm in self.arms:
            # Sample theta_tilde = mean + sigma * L @ standard_normal, where L is
            # the Cholesky factor of A^{-1} (so L L^T = A^{-1}). This draws from
            # Normal(mean, sigma^2 A^{-1}) without forming the full covariance.
            chol = np.linalg.cholesky(arm.A_inv)
            theta_tilde = arm.theta + self.sigma * (chol @ self.rng.standard_normal(self.dim))
            scores.append(theta_tilde @ z)
        return int(np.argmax(scores))

    def update(self, action: int, z: np.ndarray, reward: float) -> None:
        self.arms[action].update(z, reward)


class RandomBandit:
    """Baseline that ignores the context and picks an action uniformly at random.

    It never learns, so its regret grows linearly — the line the real algorithms
    must beat.
    """

    def __init__(self, n_actions: int, rng: Optional[np.random.Generator] = None) -> None:
        self.n_actions = n_actions
        self.rng = rng if rng is not None else np.random.default_rng()

    def select(self, z: np.ndarray) -> int:
        return int(self.rng.integers(0, self.n_actions))

    def update(self, action: int, z: np.ndarray, reward: float) -> None:
        pass  # learns nothing

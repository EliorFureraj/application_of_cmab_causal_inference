"""Generate logged bandit datasets and randomized experiments."""
import numpy as np

from .policies import Policy


class BanditLog:
    """A logged bandit dataset: aligned arrays of tuples (x_i, a_i, r_i, p_i)."""

    def __init__(self, contexts, actions, rewards, propensities, n_actions) -> None:
        self.contexts = contexts          # (n, d): the context we observed
        self.actions = actions            # (n,): the action the logging policy took
        self.rewards = rewards            # (n,): the realized net reward
        self.propensities = propensities  # (n,): p_i = mu(a_i|x_i), every weight's denominator
        self.n_actions = n_actions        # K, the number of possible actions

    def __len__(self) -> int:
        return len(self.actions)


def _sample_actions_from_probs(probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw one action per row from each row's probability distribution.

    We use inverse-CDF sampling: build the running (cumulative) sum across the
    row, draw a uniform number u in [0, 1), and pick the first action whose
    cumulative probability exceeds u. Vectorized over all rows at once.
    """
    cdf = np.cumsum(probs, axis=1)
    u = rng.random((probs.shape[0], 1))
    # argmax on the boolean (u < cdf) returns the index of the first True, which
    # is exactly the inverse-CDF action.
    return (u < cdf).argmax(axis=1)


def generate_logs(env, behavior_policy: Policy, n: int, rng: np.random.Generator) -> BanditLog:
    """Run behavior_policy (the logging policy mu) in env for n rows: sample
    contexts, draw one action per row from mu, observe the net reward, and record the
    propensity mu(a_i|x_i) of the action actually taken.
    """
    X = env.sample_contexts(n, rng)

    # The full (n, K) probability matrix the logging policy assigns. We compute
    # it once and reuse it for both sampling and recording propensities, so the
    # recorded propensity is guaranteed to match the distribution we sampled from.
    probs = np.asarray(behavior_policy(X), dtype=float)

    actions = _sample_actions_from_probs(probs, rng)
    rewards = env.sample_rewards(X, actions, rng)

    rows = np.arange(n)
    propensities = probs[rows, actions]  # mu(a_i | x_i)

    return BanditLog(
        contexts=X,
        actions=actions,
        rewards=rewards,
        propensities=propensities,
        n_actions=env.K,
    )


def generate_experiment(env, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a randomized experiment for uplift modeling.

    Assign each unit a uniformly random action and observe whether it converted.
    Random assignment makes treatment and control comparable, so uplift is
    identifiable rather than confounded. Returns (contexts, actions, conversions).
    """
    X = env.sample_contexts(n, rng)
    actions = rng.integers(0, env.K, size=n)  # uniform random assignment
    conversions = env.sample_conversions(X, actions, rng)
    return X, actions, conversions

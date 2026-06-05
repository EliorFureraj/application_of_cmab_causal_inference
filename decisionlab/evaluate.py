"""Evaluation harness: grade OPE estimators and run bandits against ground truth."""
from typing import Callable, Optional

import numpy as np

from . import ope
from .policies import Policy, deterministic_policy
from .simulate import generate_logs


def true_value(env, policy: Policy, n: int = 200_000, seed: int = 0) -> float:
    """Closed-form value of policy (our ground truth): average the exact per-context
    expected reward over a large context sample, precise to ~3-4 decimals.
    """
    X = env.sample_contexts(n, np.random.default_rng(seed))
    return env.policy_value(policy, X)


def optimal_value(env, n: int = 200_000, seed: int = 0) -> float:
    """The value of the best possible policy — the ceiling no policy can beat."""
    optimal = deterministic_policy(env.optimal_action, env.K)
    return true_value(env, optimal, n=n, seed=seed)


def regret(env, policy: Policy, n: int = 200_000, seed: int = 0) -> float:
    """How much value ``policy`` leaves on the table vs. the optimal policy.

    Regret = value(optimal) - value(policy). Zero for the optimal policy,
    positive for everything else.
    """
    return optimal_value(env, n=n, seed=seed) - true_value(env, policy, n=n, seed=seed)


def ope_validation(
    env,
    behavior_policy: Policy,
    target_policy: Policy,
    n_log: int = 5000,
    n_seeds: int = 50,
    reward_estimator: Optional[Callable[[], object]] = None,
    base_seed: int = 0,
) -> tuple[float, dict[str, np.ndarray]]:
    """Run every OPE estimator over n_seeds random logs and collect the estimates.

    Per seed: fit the reward model on a training log, then estimate V(target) on a
    *separate* evaluation log (no leakage) with DM/IPS/SNIPS/DR and the naive average.
    Returns (truth, results): truth is the env's closed-form V(target), results maps
    each method to its array of per-seed estimates — the spread is the bias/variance
    story we plot.
    """
    truth = true_value(env, target_policy)
    results: dict[str, list[float]] = {"DM": [], "IPS": [], "SNIPS": [], "DR": [], "naive": []}

    for s in range(n_seeds):
        # Two independent logs per seed: one to learn the reward model, one to
        # evaluate on. Keeping them separate is what makes DR's reward model an
        # honest, leakage-free control variate.
        train = generate_logs(env, behavior_policy, n_log, np.random.default_rng(base_seed + s))
        evaluation = generate_logs(
            env, behavior_policy, n_log, np.random.default_rng(base_seed + 10_000 + s)
        )
        reward_model = ope.fit_reward_model(train, estimator_factory=reward_estimator)

        results["DM"].append(ope.direct_method(target_policy, evaluation.contexts, reward_model))
        results["IPS"].append(ope.ips(target_policy, evaluation))
        results["SNIPS"].append(ope.snips(target_policy, evaluation))
        results["DR"].append(ope.doubly_robust(target_policy, evaluation, reward_model))
        # The naive baseline: just average the logged rewards, ignoring that they
        # were collected under a different policy. This is the trap OPE avoids.
        results["naive"].append(float(evaluation.rewards.mean()))

    return truth, {name: np.array(vals) for name, vals in results.items()}


def run_bandit(env, bandit, n_rounds: int, rng: np.random.Generator, feature_fn=None) -> np.ndarray:
    """Run an online bandit for n_rounds and return its cumulative regret.

    Each round the bandit sees a context, picks an action, gets the realized reward,
    and updates. Regret uses the env's *expected* reward (ground truth), not the noisy
    realized one, so the curve is clean:

        instant_regret_t = max_a E[reward(x_t, a)] - E[reward(x_t, a_t)]

    A good bandit's cumulative regret grows sublinearly as it makes fewer mistakes.
    """
    # Default feature map z = [1, x] (a leading bias term, matching the env).
    if feature_fn is None:
        feature_fn = lambda Xb: np.hstack([np.ones((Xb.shape[0], 1)), Xb])

    # Pre-sample the whole context stream and its ground-truth quantities up front.
    X = env.sample_contexts(n_rounds, rng)
    Z = feature_fn(X)
    expected = env.expected_reward(X)  # (n_rounds, K) — used for regret
    p = env.p_true(X)  # (n_rounds, K) — used to draw the chosen action's reward
    best = expected.max(axis=1)

    cumulative_regret = np.empty(n_rounds)
    running = 0.0
    for t in range(n_rounds):
        z = Z[t]
        a = bandit.select(z)
        # Draw the realized reward only for the action actually taken.
        converted = rng.random() < p[t, a]
        reward = env.value * converted - env.costs[a]
        bandit.update(a, z, reward)

        running += best[t] - expected[t, a]
        cumulative_regret[t] = running

    return cumulative_regret

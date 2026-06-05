"""Off-policy evaluation: Direct Method, IPS, SNIPS, Doubly-Robust."""
from typing import Callable, Optional

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .policies import Policy
from .simulate import BanditLog  # re-exported so callers can use ope.BanditLog


def _target_probs_for_logged_actions(target_policy: Policy, log: BanditLog) -> np.ndarray:
    """Compute ``pi(a_i | x_i)``: the target policy's probability of the action
    that was actually logged, for each row."""
    # Ask the target policy for its full (n, K) probability matrix at the logged
    # contexts, then pick out the column matching each row's logged action.
    target_matrix = np.asarray(target_policy(log.contexts), dtype=float)
    rows = np.arange(len(log))
    return target_matrix[rows, log.actions]


def importance_weights(
    target_policy: Policy, log: BanditLog, clip: Optional[float] = None
) -> np.ndarray:
    """Per-row importance weights w_i = pi(a_i|x_i) / mu(a_i|x_i).

    clip caps each weight at a maximum: a little bias (we under-count
    rare-but-important rows) for a big drop in variance (no row can dominate).
    """
    pi = _target_probs_for_logged_actions(target_policy, log)
    weights = pi / log.propensities  # element-wise pi/mu
    if clip is not None:
        weights = np.minimum(weights, clip)
    return weights


def ips(target_policy: Policy, log: BanditLog, clip: Optional[float] = None) -> float:
    """IPS estimate of V(pi) = (1/n) sum_i (pi/mu) * r_i.

    Unbiased under overlap, but can be high-variance (see the module docstring).
    """
    weights = importance_weights(target_policy, log, clip=clip)
    return float(np.mean(weights * log.rewards))


def snips(target_policy: Policy, log: BanditLog, clip: Optional[float] = None) -> float:
    """Self-normalized IPS: sum(w*r) / sum(w), w = pi/mu.

    The weights should average to 1, so dividing by their actual sum corrects for
    random over/under-weighting. Slightly biased vs IPS but usually much lower
    variance, and it can never leave the observed-reward range.
    """
    weights = importance_weights(target_policy, log, clip=clip)
    return float(np.sum(weights * log.rewards) / np.sum(weights))


class RewardModel:
    """Estimate r_hat(x, a) of expected reward, one regressor per action.

    predict_all(X) returns the predicted reward of every action for every context,
    the (n, K) matrix the Direct Method and Doubly-Robust estimators need.
    """

    def __init__(self, models: list, n_actions: int, fallback: np.ndarray) -> None:
        self.models = models  # one fitted regressor (or None) per action
        self.n_actions = n_actions
        self.fallback = fallback  # mean reward per action, used when a model is missing

    def predict_all(self, X: np.ndarray) -> np.ndarray:
        """Predict ``r_hat(x, a)`` for all actions; returns shape ``(n, K)``."""
        out = np.empty((X.shape[0], self.n_actions))
        for a in range(self.n_actions):
            model = self.models[a]
            if model is None:
                # Too few logged examples of this action to fit a model: fall back
                # to the average reward we did see for it (a constant prediction).
                out[:, a] = self.fallback[a]
            else:
                out[:, a] = model.predict(X)
        return out


def fit_reward_model(
    log: BanditLog,
    estimator_factory: Optional[Callable[[], object]] = None,
    min_samples: int = 10,
) -> RewardModel:
    """Fit a per-action reward model r_hat(x, a): one fresh regressor per action
    (default gradient boosting, so no assumption about the sigmoid reward shape).

    Fit on a *separate* log from the one you evaluate, or the model is optimistic on
    its own rows; DR stays unbiased either way since we feed it the true propensities.
    """
    if estimator_factory is None:
        estimator_factory = lambda: HistGradientBoostingRegressor(random_state=0)

    models: list = [None] * log.n_actions
    fallback = np.zeros(log.n_actions)
    global_mean = float(log.rewards.mean()) if len(log) else 0.0

    for a in range(log.n_actions):
        taken = log.actions == a  # rows where the logging policy chose action a
        if taken.sum() > 0:
            fallback[a] = float(log.rewards[taken].mean())
        else:
            fallback[a] = global_mean
        # Only fit a real model if we have enough examples of this action.
        if taken.sum() >= min_samples:
            model = estimator_factory()
            model.fit(log.contexts[taken], log.rewards[taken])
            models[a] = model

    return RewardModel(models, log.n_actions, fallback)


def direct_method(target_policy: Policy, contexts: np.ndarray, reward_model: RewardModel) -> float:
    """Direct Method: V_DM = (1/n) sum_i sum_a pi(a|x_i) r_hat(x_i, a).

    Average the reward model under the target policy, ignoring logged actions and
    rewards. Low variance, but biased if the model is wrong — and the data can't
    tell you it is.
    """
    target_matrix = np.asarray(target_policy(contexts), dtype=float)  # (n, K)
    r_hat = reward_model.predict_all(contexts)  # (n, K)
    # For each row, take the policy-weighted average of predicted rewards, then
    # average across rows.
    return float(np.mean(np.sum(target_matrix * r_hat, axis=1)))


def doubly_robust(
    target_policy: Policy,
    log: BanditLog,
    reward_model: RewardModel,
    clip: Optional[float] = None,
) -> float:
    """Doubly-Robust: the DM term plus an importance-weighted residual correction.

        V_DR = (1/n) sum_i [ sum_a pi(a|x_i) r_hat(x_i,a) + w_i (r_i - r_hat(x_i,a_i)) ]
        w_i = pi(a_i|x_i) / mu(a_i|x_i)

    Unbiased if *either* the model or the propensities are right. Here mu is exact, so
    DR is unbiased for any r_hat and the model just acts as a variance-reducing
    control variate: the better r_hat, the smaller the correction's variance.
    """
    target_matrix = np.asarray(target_policy(log.contexts), dtype=float)  # (n, K)
    r_hat = reward_model.predict_all(log.contexts)  # (n, K)

    # DM term: the model's expected reward under the target policy, per row.
    dm_term = np.sum(target_matrix * r_hat, axis=1)

    # IPS correction term: reweighted residual on the action that was logged.
    rows = np.arange(len(log))
    pi = target_matrix[rows, log.actions]
    weights = pi / log.propensities
    if clip is not None:
        weights = np.minimum(weights, clip)
    r_hat_logged = r_hat[rows, log.actions]
    correction = weights * (log.rewards - r_hat_logged)

    return float(np.mean(dm_term + correction))

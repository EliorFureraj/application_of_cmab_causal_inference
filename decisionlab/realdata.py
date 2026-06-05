"""Loaders for the real-data validation arms (Open Bandit Dataset, Hillstrom)."""
import os

import numpy as np
import pandas as pd

from .ope import RewardModel
from .policies import Policy
from .simulate import BanditLog


# ===========================================================================
# Open Bandit Dataset
# ===========================================================================

class OBDArm:
    """One OBD logging policy, parsed into the pieces OPE needs."""

    def __init__(self, log, action_dist, on_policy_value) -> None:
        self.log = log                         # action = item shown, reward = click, true pscore
        self.action_dist = action_dist         # pi(a): empirical item-selection frequencies
        self.on_policy_value = on_policy_value  # mean click in this arm's own logs (the truth)


def _obd_dir() -> str:
    """Locate the OBD sample that ships inside the installed ``obp`` package."""
    import obp.dataset  # type: ignore  # lazy: only needed for the real-data arm

    return os.path.join(os.path.dirname(obp.dataset.__file__), "obd")


def load_obd(behavior_policy: str, campaign: str = "all") -> OBDArm:
    """Load one OBD logging policy ('random' or 'bts') for one campaign.

    Reads the packaged CSV directly (see the module docstring) and assembles a
    ``BanditLog``. ``n_actions`` is taken from the campaign's item catalogue
    (``item_context.csv``), the authoritative action-space size.
    """
    base = os.path.join(_obd_dir(), behavior_policy, campaign)
    df = pd.read_csv(os.path.join(base, f"{campaign}.csv"))
    n_actions = len(pd.read_csv(os.path.join(base, "item_context.csv")))

    actions = df["item_id"].to_numpy()
    rewards = df["click"].to_numpy(dtype=float)
    propensities = df["propensity_score"].to_numpy(dtype=float)
    # Context = the numeric user-item affinity block. Our context-free estimators
    # do not actually read it, but a BanditLog should carry the real features.
    affinity_cols = [c for c in df.columns if c.startswith("user-item_affinity_")]
    contexts = df[affinity_cols].to_numpy(dtype=float)

    log = BanditLog(
        contexts=contexts,
        actions=actions,
        rewards=rewards,
        propensities=propensities,
        n_actions=n_actions,
    )
    action_dist = np.bincount(actions, minlength=n_actions) / len(df)
    return OBDArm(log=log, action_dist=action_dist, on_policy_value=float(rewards.mean()))


def context_free_target(action_dist: np.ndarray) -> Policy:
    """A target policy that ignores context: every row gets the same ``pi(a)``."""
    return lambda X: np.tile(action_dist, (X.shape[0], 1))


def per_item_mean_reward_model(log: BanditLog) -> RewardModel:
    """Context-free reward model ``r_hat(a) = mean reward of action a in the log``.

    Built from our own ``RewardModel`` with no per-action regressors: the
    ``models=[None]`` fallback path returns exactly these per-item means. This is
    the natural Direct-Method model when the policy is context-free, and reusing
    ``RewardModel`` keeps the Direct-Method / Doubly-Robust code identical to the
    synthetic arm.
    """
    sums = np.bincount(log.actions, weights=log.rewards, minlength=log.n_actions)
    counts = np.bincount(log.actions, minlength=log.n_actions)
    means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    return RewardModel(models=[None] * log.n_actions, n_actions=log.n_actions, fallback=means)


def obp_reference_estimates(action_dist: np.ndarray, log: BanditLog, reward_model: RewardModel) -> dict[str, float]:
    """The same four OPE estimates computed by ``obp``'s reference implementations.

    obp wants an ``action_dist`` of shape ``(n, K, len_list)`` and per-action reward
    predictions of the same shape; with a context-free policy both are just the
    single distribution / per-item means broadcast across rounds and the one
    position we model. Returns a dict keyed ``DM / IPS / SNIPS / DR`` so it lines up
    with our own estimators for a direct comparison.
    """
    from obp.ope import (  # type: ignore  # lazy
        DirectMethod,
        DoublyRobust,
        InverseProbabilityWeighting,
        OffPolicyEvaluation,
        SelfNormalizedInverseProbabilityWeighting,
    )

    n = len(log)
    ad = np.tile(action_dist, (n, 1))[:, :, None]  # (n, K, 1)
    r_hat = reward_model.predict_all(log.contexts)[:, :, None]  # (n, K, 1)
    feedback = dict(
        action=log.actions,
        reward=log.rewards,
        pscore=log.propensities,
        position=np.zeros(n, dtype=int),
    )
    evaluator = OffPolicyEvaluation(
        bandit_feedback=feedback,
        ope_estimators=[
            DirectMethod(),
            InverseProbabilityWeighting(),
            SelfNormalizedInverseProbabilityWeighting(),
            DoublyRobust(),
        ],
    )
    res = evaluator.estimate_policy_values(action_dist=ad, estimated_rewards_by_reg_model=r_hat)
    return {"DM": res["dm"], "IPS": res["ipw"], "SNIPS": res["snipw"], "DR": res["dr"]}


# ===========================================================================
# Hillstrom MineThatData
# ===========================================================================

# The three randomized arms; "No E-Mail" is the control.
HILLSTROM_CONTROL = "No E-Mail"
# Categorical columns we one-hot encode; the rest are already numeric.
_HILLSTROM_CATEGORICAL = ["history_segment", "zip_code", "channel"]


class HillstromData:
    """A binary-treatment slice of Hillstrom, ready for an uplift model."""

    def __init__(self, X, treatment, y, feature_names) -> None:
        self.X = X                          # encoded features (categoricals one-hot expanded)
        self.treatment = treatment          # 1 for the email arm, 0 for "No E-Mail" (control)
        self.y = y                          # the binary outcome (default: visit)
        self.feature_names = feature_names  # column names of X, for inspection


def load_hillstrom(
    treatment_arm: str = "Womens E-Mail", target_col: str = "visit"
) -> HillstromData:
    """Load Hillstrom as a binary treatment-vs-control uplift dataset.

    Keeps only the ``treatment_arm`` and the control group, one-hot encodes the
    categorical features, and returns numeric arrays. The data is a *randomized*
    experiment, so treatment and control are comparable and uplift is identifiable
    without any propensity adjustment.

    Downloads ~440 KB on first use (then ``scikit-uplift`` caches it locally).
    """
    from sklift.datasets import fetch_hillstrom  # type: ignore  # lazy

    bunch = fetch_hillstrom(target_col=target_col)
    X, y, treatment = bunch["data"], bunch["target"], bunch["treatment"]

    keep = treatment.isin([treatment_arm, HILLSTROM_CONTROL])
    X, y, treatment = X[keep], y[keep], treatment[keep]

    X_encoded = pd.get_dummies(X, columns=_HILLSTROM_CATEGORICAL, dtype=float)
    return HillstromData(
        X=X_encoded.to_numpy(dtype=float),
        treatment=(treatment.to_numpy() == treatment_arm).astype(int),
        y=np.asarray(y, dtype=int),
        feature_names=list(X_encoded.columns),
    )

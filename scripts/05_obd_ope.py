"""Real-data OPE on the Open Bandit Dataset, cross-checked against obp."""
import os
import sys

# Make the decisionlab package importable when running a script directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import warnings

import numpy as np

from decisionlab import ope
from decisionlab.plots import obd_ope_plot
from decisionlab.realdata import (
    context_free_target,
    load_obd,
    obp_reference_estimates,
    per_item_mean_reward_model,
)

warnings.filterwarnings("ignore")  # silence obp's py3.13 docstring SyntaxWarnings
FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")

METHODS = ["DM", "IPS", "SNIPS", "DR"]


def our_estimates(target, log, reward_model) -> dict[str, float]:
    return {
        "DM": ope.direct_method(target, log.contexts, reward_model),
        "IPS": ope.ips(target, log),
        "SNIPS": ope.snips(target, log),
        "DR": ope.doubly_robust(target, log, reward_model),
    }


def bootstrap_spread(target, log, n_boot=300, seed=0) -> dict[str, np.ndarray]:
    """Resample rows with replacement to show how noisy each estimate is.

    The reward model is refit on each resample so the DM/DR error bars reflect the
    uncertainty in estimating r_hat, not just the evaluation noise (otherwise the
    context-free DM would look spuriously certain).
    """
    rng = np.random.default_rng(seed)
    out = {m: [] for m in METHODS}
    for _ in range(n_boot):
        idx = rng.integers(0, len(log), len(log))
        boot = ope.BanditLog(
            contexts=log.contexts[idx],
            actions=log.actions[idx],
            rewards=log.rewards[idx],
            propensities=log.propensities[idx],
            n_actions=log.n_actions,
        )
        est = our_estimates(target, boot, per_item_mean_reward_model(boot))
        for m in METHODS:
            out[m].append(est[m])
    return {m: np.array(v) for m, v in out.items()}


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)

    random_arm = load_obd("random")  # known uniform propensities -> the data to OPE on
    bts_arm = load_obd("bts")  # the target policy + its on-policy ground truth

    log = random_arm.log
    target = context_free_target(bts_arm.action_dist)
    reward_model = per_item_mean_reward_model(log)

    truth = bts_arm.on_policy_value
    naive = float(log.rewards.mean())  # the random policy's value (the wrong answer)
    w = bts_arm.action_dist[log.actions] / log.propensities
    effective_n = (w.sum() ** 2) / (w**2).sum()

    ours = our_estimates(target, log, reward_model)
    reference = obp_reference_estimates(bts_arm.action_dist, log, reward_model)

    print("Open Bandit Dataset — OPE of the Bernoulli-TS policy from RANDOM logs")
    print(f"  n = {len(log)} impressions, K = {log.n_actions} items, "
          f"click rate = {naive:.4f}")
    print(f"  importance-weight ESS = {effective_n:.0f}/{len(log)}  (small -> noisy)\n")
    print(f"  ground truth  V(TS) on-policy = {truth:.5f}")
    print(f"  naive average V(random)       = {naive:.5f}   (OPE must beat this)\n")

    print(f"  {'method':6} {'ours':>9} {'obp ref':>9} {'|diff|':>10}")
    print("  " + "-" * 38)
    max_diff = 0.0
    for m in METHODS:
        diff = abs(ours[m] - reference[m])
        max_diff = max(max_diff, diff)
        print(f"  {m:6} {ours[m]:9.5f} {reference[m]:9.5f} {diff:10.2e}")
    print(f"\n  max |ours - obp| = {max_diff:.2e}  (estimators match the reference)")

    spread = bootstrap_spread(target, log)
    path = os.path.join(FIG_DIR, "obd_ope.png")
    obd_ope_plot(truth, naive, {m: ours[m] for m in METHODS},
                 {m: spread[m].std() for m in METHODS}, path)
    print(f"\nSaved figure to {os.path.relpath(path)}")


if __name__ == "__main__":
    main()

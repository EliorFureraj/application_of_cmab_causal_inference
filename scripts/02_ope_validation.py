"""Validate the OPE estimators against ground truth over many random logs."""
import os
import sys

# Make the decisionlab package importable when running a script directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from decisionlab.env import MarketingEnv
from decisionlab.evaluate import ope_validation
from decisionlab.plots import ope_validation_plot
from decisionlab.policies import SoftmaxPolicy, deterministic_policy

FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    env = MarketingEnv()

    mu = SoftmaxPolicy(env.expected_reward, temperature=0.7, epsilon=0.1)  # logging policy
    target = deterministic_policy(env.optimal_action, env.K)  # the policy we evaluate

    truth, results = ope_validation(
        env, mu, target, n_log=5000, n_seeds=50, base_seed=0
    )

    print(f"true V(pi*) = {truth:.4f}\n")
    print(f"{'method':8} {'mean':>9} {'std':>9} {'bias':>9}")
    print("-" * 38)
    for method in ["DM", "IPS", "SNIPS", "DR", "naive"]:
        arr = results[method]
        print(f"{method:8} {arr.mean():9.4f} {arr.std():9.4f} {arr.mean() - truth:+9.4f}")

    path = os.path.join(FIG_DIR, "ope_validation.png")
    ope_validation_plot(truth, results, path)
    print(f"\nSaved figure to {os.path.relpath(path)}")


if __name__ == "__main__":
    main()

"""Run LinUCB and Thompson sampling online and plot cumulative regret."""
import os
import sys

# Make the decisionlab package importable when running a script directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from decisionlab.env import MarketingEnv
from decisionlab.evaluate import run_bandit
from decisionlab.plots import regret_plot
from decisionlab.policies import LinUCB, LinearThompsonSampling, RandomBandit

FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    env = MarketingEnv()
    horizon = 20_000
    dim = env.d + 1  # feature map z = [1, x]

    # Run each algorithm on the *same* context stream (same seed) for a fair race.
    curves = {
        "LinUCB": run_bandit(env, LinUCB(env.K, dim, alpha=0.5), horizon, np.random.default_rng(0)),
        "Thompson sampling": run_bandit(
            env,
            LinearThompsonSampling(env.K, dim, sigma=0.3, rng=np.random.default_rng(1)),
            horizon,
            np.random.default_rng(0),
        ),
        "random (baseline)": run_bandit(
            env, RandomBandit(env.K, np.random.default_rng(2)), horizon, np.random.default_rng(0)
        ),
    }

    print(f"Cumulative regret after {horizon} rounds (lower is better):\n")
    for label, regret in curves.items():
        print(f"  {label:20} {regret[-1]:8.1f}")

    path = os.path.join(FIG_DIR, "regret_curve.png")
    regret_plot(curves, path)
    print(f"\nSaved figure to {os.path.relpath(path)}")


if __name__ == "__main__":
    main()

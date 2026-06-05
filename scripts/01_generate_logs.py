"""Generate a logged bandit dataset from a softmax logging policy."""
import os
import sys

# Make the decisionlab package importable when running a script directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from decisionlab.env import MarketingEnv
from decisionlab.policies import SoftmaxPolicy
from decisionlab.simulate import generate_logs

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    env = MarketingEnv()

    # Logging policy mu: prefers higher-reward actions (softmax over expected
    # reward), but the epsilon floor keeps every action's probability above zero
    # so the overlap assumption needed for OPE holds.
    mu = SoftmaxPolicy(env.expected_reward, temperature=0.7, epsilon=0.1)

    log = generate_logs(env, mu, n=20_000, rng=np.random.default_rng(0))

    path = os.path.join(DATA_DIR, "logs.npz")
    np.savez(
        path,
        contexts=log.contexts,
        actions=log.actions,
        rewards=log.rewards,
        propensities=log.propensities,
        n_actions=log.n_actions,
    )

    print(f"Saved {len(log)} logged rows to {os.path.relpath(path)}")
    print(f"  action counts  : {np.bincount(log.actions, minlength=env.K)}")
    print(f"  mean reward    : {log.rewards.mean():+.4f}   (this is V(logging policy))")
    print(f"  min propensity : {log.propensities.min():.4f}   (> 0 means overlap holds)")


if __name__ == "__main__":
    main()

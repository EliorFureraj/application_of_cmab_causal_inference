"""Train uplift meta-learners and compare uplift-greedy vs response-greedy."""
import os
import sys

# Make the decisionlab package importable when running a script directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sklearn.linear_model import LogisticRegression

from decisionlab import ope
from decisionlab.env import MarketingEnv
from decisionlab.evaluate import optimal_value, true_value
from decisionlab.plots import qini_plot
from decisionlab.policies import SoftmaxPolicy, deterministic_policy
from decisionlab.simulate import generate_experiment, generate_logs
from decisionlab.uplift import (
    MultiActionUplift,
    ResponseModel,
    TLearner,
    auuc,
    qini_curve,
    response_greedy_policy,
    uplift_greedy_policy,
)

FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")


def logistic_regression():
    return LogisticRegression(max_iter=1000)


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    env = MarketingEnv()

    # 1) Train uplift + response models on a randomized experiment.
    X, actions, conversions = generate_experiment(env, 60_000, np.random.default_rng(0))
    uplift_model = MultiActionUplift(TLearner, logistic_regression).fit(X, actions, conversions)
    response_model = ResponseModel(logistic_regression).fit(X, actions, conversions)

    pi_uplift = uplift_greedy_policy(uplift_model, env.value, env.costs, env.K)
    pi_response = response_greedy_policy(response_model, env.K)
    pi_control = deterministic_policy(lambda Xb: np.zeros(Xb.shape[0], dtype=int), env.K)

    # 2) Compare true values (ground truth from the env).
    v_opt = optimal_value(env)
    rows = {
        "optimal (ceiling)": true_value(env, lambda Xb: _onehot(env.optimal_action(Xb), env.K)),
        "uplift-greedy": true_value(env, pi_uplift),
        "response-greedy": true_value(env, pi_response),
        "do-nothing": true_value(env, pi_control),
    }
    print("True policy values (higher is better):\n")
    print(f"{'policy':20} {'value':>8} {'regret':>8}")
    print("-" * 38)
    for name, v in rows.items():
        print(f"{name:20} {v:8.4f} {v_opt - v:8.4f}")
    print(
        "\n-> Uplift-greedy beats response-greedy: targeting incremental effect, "
        "not raw conversion,\n   avoids wasting spend on sure-things."
    )

    # 3) Validate the uplift-greedy policy offline via OPE.
    mu = SoftmaxPolicy(env.expected_reward, temperature=0.7, epsilon=0.1)
    train = generate_logs(env, mu, 20_000, np.random.default_rng(1))
    reward_model = ope.fit_reward_model(train)
    evaluation = generate_logs(env, mu, 20_000, np.random.default_rng(2))
    truth = rows["uplift-greedy"]

    print(f"\nOffline OPE of the uplift-greedy policy  (true value = {truth:.4f}):\n")
    estimates = {
        "DM": ope.direct_method(pi_uplift, evaluation.contexts, reward_model),
        "IPS": ope.ips(pi_uplift, evaluation),
        "SNIPS": ope.snips(pi_uplift, evaluation),
        "DR": ope.doubly_robust(pi_uplift, evaluation, reward_model),
        "naive": float(evaluation.rewards.mean()),
    }
    print(f"{'method':8} {'estimate':>9} {'error':>9}")
    print("-" * 28)
    for name, est in estimates.items():
        print(f"{name:8} {est:9.4f} {est - truth:+9.4f}")

    # 4) Qini curve: uplift ranking vs response ranking on an action-1 experiment.
    rng = np.random.default_rng(10)
    Xq = env.sample_contexts(40_000, rng)
    treatment = rng.integers(0, 2, Xq.shape[0])  # 1 = action 1, 0 = control
    yq = env.sample_conversions(Xq, treatment, rng)
    t_learner = TLearner(logistic_regression).fit(Xq, treatment, yq)
    resp = ResponseModel(logistic_regression).fit(Xq, treatment, yq)

    # Evaluate both rankings on a fresh experiment.
    Xe = env.sample_contexts(40_000, np.random.default_rng(11))
    te = np.random.default_rng(12).integers(0, 2, Xe.shape[0])
    ye = env.sample_conversions(Xe, te, np.random.default_rng(13))
    uplift_scores = t_learner.predict(Xe)
    response_scores = resp.predict_proba_all(Xe)[:, 1]

    curves = {
        f"uplift (AUUC={auuc(uplift_scores, te, ye):.0f})": qini_curve(uplift_scores, te, ye),
        f"response (AUUC={auuc(response_scores, te, ye):.0f})": qini_curve(response_scores, te, ye),
    }
    path = os.path.join(FIG_DIR, "qini_curve.png")
    qini_plot(curves, path)
    print(f"\nSaved figure to {os.path.relpath(path)}")


def _onehot(actions, n_actions):
    P = np.zeros((len(actions), n_actions))
    P[np.arange(len(actions)), actions] = 1.0
    return P


if __name__ == "__main__":
    main()

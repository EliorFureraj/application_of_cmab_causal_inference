"""Uplift / causal-effect modeling: S/T/X-learners, Qini/AUUC."""
from typing import Callable

import numpy as np
from sklearn.linear_model import Ridge

from .policies import Policy, deterministic_policy

Estimator = Callable[[], object]


def _prob_positive(model, X: np.ndarray) -> np.ndarray:
    """Return P(y = 1 | X) from a fitted classifier, robust to a model that only
    ever saw one class (then the positive-class probability is just 0)."""
    proba = model.predict_proba(X)
    classes = list(model.classes_)
    if 1 in classes:
        return proba[:, classes.index(1)]
    return np.zeros(X.shape[0])


# ---------------------------------------------------------------------------
# Meta-learners: estimate uplift for a single binary treatment (a vs control).
# Each takes (X, treatment, y) where treatment is 0/1 and y is the binary outcome.
# ---------------------------------------------------------------------------

class SLearner:
    """S-learner (single model): treatment is just another input feature.

    uplift(x) = model(x, treatment=1) - model(x, treatment=0). Simple, but the
    treatment feature can get washed out among the rest, so it often underestimates.
    """

    def __init__(self, estimator_factory: Estimator) -> None:
        self.estimator_factory = estimator_factory

    def fit(self, X: np.ndarray, treatment: np.ndarray, y: np.ndarray) -> "SLearner":
        self.model = self.estimator_factory()
        # Append the treatment indicator as an extra column of X.
        self.model.fit(np.column_stack([X, treatment]), y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        ones = np.column_stack([X, np.ones(X.shape[0])])
        zeros = np.column_stack([X, np.zeros(X.shape[0])])
        return _prob_positive(self.model, ones) - _prob_positive(self.model, zeros)


class TLearner:
    """T-learner (two models): one per arm, then subtract.

    uplift(x) = model_treated(x) - model_control(x). Each arm gets its own shape, but
    a small arm gives a noisy model and that noise flows straight into the uplift.
    """

    def __init__(self, estimator_factory: Estimator) -> None:
        self.estimator_factory = estimator_factory

    def fit(self, X: np.ndarray, treatment: np.ndarray, y: np.ndarray) -> "TLearner":
        self.model_treated = self.estimator_factory()
        self.model_control = self.estimator_factory()
        self.model_treated.fit(X[treatment == 1], y[treatment == 1])
        self.model_control.fit(X[treatment == 0], y[treatment == 0])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return _prob_positive(self.model_treated, X) - _prob_positive(self.model_control, X)


class XLearner:
    """X-learner: use each arm to help model the other.

    1. Fit T-learner outcome models (treated, control).
    2. Impute each unit's effect against the *other* arm's model
       (treated: D = y - control_model(x);  control: D = treated_model(x) - y).
    3. Regress the imputed effects (tau1 on treated, tau0 on control).
    4. Blend by the propensity e(x) = P(treated|x): uplift = e*tau0 + (1-e)*tau1,
       leaning on the data-richer arm. The effect stage needs a regressor (the D's
       are continuous), so it defaults to Ridge.
    """

    def __init__(self, estimator_factory: Estimator, effect_estimator_factory: Estimator | None = None) -> None:
        self.estimator_factory = estimator_factory
        self.effect_estimator_factory = effect_estimator_factory or (lambda: Ridge())

    def fit(self, X: np.ndarray, treatment: np.ndarray, y: np.ndarray) -> "XLearner":
        Xt, yt = X[treatment == 1], y[treatment == 1]
        Xc, yc = X[treatment == 0], y[treatment == 0]

        # Stage 1: outcome models for each group.
        self.model_treated = self.estimator_factory()
        self.model_control = self.estimator_factory()
        self.model_treated.fit(Xt, yt)
        self.model_control.fit(Xc, yc)

        # Stage 2: imputed individual treatment effects.
        d_treated = yt - _prob_positive(self.model_control, Xt)
        d_control = _prob_positive(self.model_treated, Xc) - yc

        # Stage 3: regress the imputed effects on features.
        self.tau_treated = self.effect_estimator_factory()
        self.tau_control = self.effect_estimator_factory()
        self.tau_treated.fit(Xt, d_treated)
        self.tau_control.fit(Xc, d_control)

        # Propensity model e(x) = P(treated | x).
        self.propensity = self.estimator_factory()
        self.propensity.fit(X, treatment)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        e = _prob_positive(self.propensity, X)
        return e * self.tau_control.predict(X) + (1.0 - e) * self.tau_treated.predict(X)


# ---------------------------------------------------------------------------
# Multi-action wrappers and the targeting policies.
# ---------------------------------------------------------------------------

class MultiActionUplift:
    """Estimate uplift for every real action by fitting one meta-learner per
    action, each comparing "took action a" (treatment) against "did nothing"
    (control, a = 0)."""

    def __init__(self, learner_class, estimator_factory: Estimator) -> None:
        self.learner_class = learner_class
        self.estimator_factory = estimator_factory

    def fit(self, X: np.ndarray, actions: np.ndarray, conversions: np.ndarray) -> "MultiActionUplift":
        self.n_actions = int(actions.max()) + 1
        self.learners = {}
        for a in range(1, self.n_actions):
            # Use only the rows that received either action a or the control.
            mask = (actions == 0) | (actions == a)
            treatment = (actions[mask] == a).astype(int)
            self.learners[a] = self.learner_class(self.estimator_factory).fit(
                X[mask], treatment, conversions[mask]
            )
        return self

    def predict_uplift(self, X: np.ndarray) -> np.ndarray:
        """Return estimated uplift for every action; shape ``(n, K)``. Column 0
        (control) is zero by definition."""
        out = np.zeros((X.shape[0], self.n_actions))
        for a in range(1, self.n_actions):
            out[:, a] = self.learners[a].predict(X)
        return out


class ResponseModel:
    """A plain response model: per-action classifiers predicting P(convert | x, a).

    This is the "ignore uplift" baseline — it knows who is likely to convert, but
    not whether the action *caused* it."""

    def __init__(self, estimator_factory: Estimator) -> None:
        self.estimator_factory = estimator_factory

    def fit(self, X: np.ndarray, actions: np.ndarray, conversions: np.ndarray) -> "ResponseModel":
        self.n_actions = int(actions.max()) + 1
        self.models = {}
        for a in range(self.n_actions):
            mask = actions == a
            model = self.estimator_factory()
            model.fit(X[mask], conversions[mask])
            self.models[a] = model
        return self

    def predict_proba_all(self, X: np.ndarray) -> np.ndarray:
        """Predicted conversion probability for every action; shape ``(n, K)``."""
        out = np.zeros((X.shape[0], self.n_actions))
        for a in range(self.n_actions):
            out[:, a] = _prob_positive(self.models[a], X)
        return out


def uplift_greedy_policy(uplift_model: MultiActionUplift, value: float, costs: np.ndarray, n_actions: int) -> Policy:
    """Act where estimated incremental value beats cost:
    pi(x) = argmax_a [ value * uplift(x, a) - cost(a) ].

    Control has uplift 0 and cost 0 (score 0), so we fall back to "do nothing" when
    nothing clears its cost. Same argmax as value*p* - cost, since the baseline
    value*p*(x,0) is constant across actions — so a good uplift model approaches optimal.
    """
    costs = np.asarray(costs, dtype=float)

    def action_fn(X: np.ndarray) -> np.ndarray:
        scores = value * uplift_model.predict_uplift(X) - costs[None, :]
        return np.argmax(scores, axis=1)

    return deterministic_policy(action_fn, n_actions)


def response_greedy_policy(response_model: ResponseModel, n_actions: int) -> Policy:
    """Target whoever is most likely to convert: pi(x) = argmax_a P(convert | x, a).

    The trap: it spends on sure-things (high conversion, ~0 uplift) and so earns
    less real value than uplift-greedy.
    """

    def action_fn(X: np.ndarray) -> np.ndarray:
        return np.argmax(response_model.predict_proba_all(X), axis=1)

    return deterministic_policy(action_fn, n_actions)


# ---------------------------------------------------------------------------
# Qini curve and AUUC: measure how well a score ranks units by incremental gain.
# ---------------------------------------------------------------------------

def qini_curve(scores: np.ndarray, treatment: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Qini curve for a ranking of units by ``scores``.

    Target from the highest score down; at depth k, how many *extra* conversions did
    targeting buy beyond control at the same depth:

        Qini(k) = Y_treated(k) - Y_control(k) * ( N_treated(k) / N_control(k) )

    (Y_*/N_* are cumulative conversions/counts per arm.) A good ranking puts the true
    persuadables first, so Qini rises steeply early. Returns (fractions, qini), the
    fractions going from ~0 to 1.
    """
    order = np.argsort(-scores)  # highest score first
    t = treatment[order]
    outcomes = y[order]

    cum_treated_y = np.cumsum(outcomes * (t == 1))
    cum_control_y = np.cumsum(outcomes * (t == 0))
    cum_treated_n = np.cumsum(t == 1)
    cum_control_n = np.cumsum(t == 0)

    # Scale control conversions to the treated group's size at each depth, so the
    # two arms are compared on equal footing. Guard against dividing by zero early.
    scale = np.divide(
        cum_treated_n, cum_control_n,
        out=np.zeros(len(scores), dtype=float), where=cum_control_n > 0,
    )
    qini = cum_treated_y - cum_control_y * scale
    fractions = np.arange(1, len(scores) + 1) / len(scores)
    return fractions, qini


def auuc(scores: np.ndarray, treatment: np.ndarray, y: np.ndarray) -> float:
    """Area under the Qini curve — one number summarizing it.

    Higher = incremental conversions concentrated near the top (better targeting).
    We use it to compare the uplift ranking vs the response ranking on the same data.
    """
    fractions, qini = qini_curve(scores, treatment, y)
    # np.trapz was renamed to np.trapezoid in NumPy 2.0; support both.
    trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(trapezoid(qini, fractions))

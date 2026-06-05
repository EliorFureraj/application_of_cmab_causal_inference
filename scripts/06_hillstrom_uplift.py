"""Real-data uplift on the Hillstrom experiment, cross-checked against scikit-uplift."""
import os
import sys

# Make the decisionlab package importable when running a script directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from decisionlab.plots import qini_plot
from decisionlab.realdata import load_hillstrom
from decisionlab.uplift import ResponseModel, TLearner, auuc, qini_curve

warnings.filterwarnings("ignore")
FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")


def logistic_regression():
    return LogisticRegression(max_iter=1000)


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)

    data = load_hillstrom(treatment_arm="Womens E-Mail", target_col="visit")
    X_tr, X_te, t_tr, t_te, y_tr, y_te = train_test_split(
        data.X, data.treatment, data.y, test_size=0.4, random_state=0
    )

    ate = y_te[t_te == 1].mean() - y_te[t_te == 0].mean()
    print("Hillstrom — 'Womens E-Mail' vs 'No E-Mail', outcome = visit")
    print(f"  n = {len(data.y)}  (train {len(y_tr)} / test {len(y_te)}),  "
          f"visit rate = {data.y.mean():.4f}")
    print(f"  ATE (randomized: treated visit - control visit) = {ate:+.4f}\n")

    # Rank by uplift (incremental) vs by predicted response (P(visit | treated)).
    uplift_model = TLearner(logistic_regression).fit(X_tr, t_tr, y_tr)
    response_model = ResponseModel(logistic_regression).fit(X_tr, t_tr, y_tr)
    uplift_scores = uplift_model.predict(X_te)
    response_scores = response_model.predict_proba_all(X_te)[:, 1]

    # Cross-check our Qini against scikit-uplift's reference implementation.
    _, my_qini = qini_curve(uplift_scores, t_te, y_te)
    from sklift.metrics import qini_auc_score, qini_curve as sk_qini_curve

    _, sk_qini = sk_qini_curve(y_te, uplift_scores, t_te)
    print(f"  Qini total incremental visits:  ours = {my_qini[-1]:.3f}   "
          f"sklift = {sk_qini[-1]:.3f}   |diff| = {abs(my_qini[-1] - sk_qini[-1]):.2e}\n")

    # Compare the two rankings, by our AUUC and sklift's normalized Qini AUC.
    print(f"  {'ranking':10} {'our AUUC':>10} {'sklift QiniAUC':>16}")
    print("  " + "-" * 38)
    for name, scores in [("uplift", uplift_scores), ("response", response_scores)]:
        print(f"  {name:10} {auuc(scores, t_te, y_te):10.2f} "
              f"{qini_auc_score(y_te, scores, t_te):16.4f}")

    margin = auuc(uplift_scores, t_te, y_te) - auuc(response_scores, t_te, y_te)
    verdict = "uplift ranks better" if margin > 0 else "response ranks better"
    print(f"\n  -> {verdict} (AUUC margin {margin:+.2f}). On Hillstrom this gap is "
          "small:\n     the effect is fairly homogeneous, so there is little uplift "
          "heterogeneity\n     to exploit — an honest contrast with the clean "
          "simulator result.")

    curves = {
        f"uplift (AUUC={auuc(uplift_scores, t_te, y_te):.0f})": qini_curve(uplift_scores, t_te, y_te),
        f"response (AUUC={auuc(response_scores, t_te, y_te):.0f})": qini_curve(response_scores, t_te, y_te),
    }
    path = os.path.join(FIG_DIR, "hillstrom_qini.png")
    qini_plot(curves, path, title="Qini on Hillstrom: uplift vs. response targeting (visit)")
    print(f"\nSaved figure to {os.path.relpath(path)}")


if __name__ == "__main__":
    main()

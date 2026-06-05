"""Plotting helpers for the report figures."""
import matplotlib

matplotlib.use("Agg")  # headless: write PNGs without needing a screen

import matplotlib.pyplot as plt  # noqa: E402  (must come after use())
import numpy as np  # noqa: E402


def ope_validation_plot(truth: float, results: dict[str, np.ndarray], path: str, title: str | None = None) -> None:
    """OPE estimates vs ground truth: per-estimator mean +/- 1sd across seeds.

    The dashed black line is the env's true policy value. A good estimator sits on
    it with a small error bar; the naive baseline (red) sits visibly off it (biased).
    """
    order = ["DM", "IPS", "SNIPS", "DR", "naive"]
    means = np.array([results[m].mean() for m in order])
    stds = np.array([results[m].std() for m in order])

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    x = np.arange(len(order))

    # The four proper OPE estimators in blue; the naive baseline in red so the
    # eye immediately separates "valid methods" from "the trap".
    colors = ["#3b6ea5", "#3b6ea5", "#3b6ea5", "#3b6ea5", "#c0392b"]
    ax.errorbar(
        x, means, yerr=stds, fmt="o", markersize=9, capsize=6, lw=2,
        ecolor="#888888", mfc="white", mec="none", zorder=3,
    )
    ax.scatter(x, means, s=80, c=colors, zorder=4)

    # Ground-truth reference line.
    ax.axhline(truth, color="black", ls="--", lw=1.5, label=f"true V(π) = {truth:.3f}", zorder=2)

    # Annotate each point with its mean so the numbers are readable too.
    for xi, m in zip(x, means):
        ax.annotate(f"{m:.3f}", (xi, m), textcoords="offset points",
                    xytext=(10, 0), va="center", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_ylabel("estimated policy value  V(π)")
    ax.set_title(title or "Off-policy evaluation vs. ground truth")
    ax.legend(loc="best", frameon=False)
    ax.grid(axis="y", ls=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def obd_ope_plot(truth: float, naive: float, estimates: dict[str, float], errors: dict[str, float], path: str) -> None:
    """Real-data OPE figure for the Open Bandit Dataset.

    Each estimator's point estimate of the Bernoulli-TS policy value (estimated
    from the random logs) with a bootstrap +/- 1 sd bar. The solid green line is
    the on-policy ground truth V(TS); the dashed red line is the naive logged
    average (the random policy's value). A good estimator sits near the green line
    and clearly above the red one — i.e. OPE correctly sees that TS beats random.
    """
    order = list(estimates)
    means = np.array([estimates[m] for m in order])
    stds = np.array([errors[m] for m in order])

    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    x = np.arange(len(order))
    ax.errorbar(x, means, yerr=stds, fmt="o", markersize=9, capsize=6, lw=2,
                color="#3b6ea5", ecolor="#888888", zorder=4)
    ax.axhline(truth, color="#2e8b57", lw=1.8, label=f"on-policy truth  V(TS) = {truth:.4f}", zorder=2)
    ax.axhline(naive, color="#c0392b", ls="--", lw=1.5, label=f"naive  V(random) = {naive:.4f}", zorder=2)

    for xi, m, s in zip(x, means, stds):
        ax.annotate(f"{m:.4f}", (xi, m), textcoords="offset points",
                    xytext=(10, 0), va="center", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_ylabel("estimated policy value  V(TS)")
    ax.set_title("OPE on the Open Bandit Dataset (estimate TS from random logs)")
    ax.legend(loc="best", frameon=False)
    ax.grid(axis="y", ls=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def qini_plot(curves: dict[str, tuple[np.ndarray, np.ndarray]], path: str, title: str | None = None) -> None:
    """Plot one or more Qini curves (incremental conversions vs fraction targeted).

    curves maps a label -> (fractions, qini). The dashed grey line is random
    targeting; every ranking captures the same total gain at the right edge, so a
    better ranking is the one that bulges higher above the diagonal — banking
    incremental conversions earlier by targeting the true persuadables first.
    """
    fig, ax = plt.subplots(figsize=(8.0, 5.5))

    endpoint = 0.0
    for label, (fractions, qini) in curves.items():
        ax.plot(fractions, qini, lw=2, label=label)
        endpoint = qini[-1]  # same for every curve: total incremental gain

    # Random targeting: a straight line from the origin to the total gain.
    ax.plot([0, 1], [0, endpoint], ls="--", color="gray", lw=1.5, label="random targeting")

    ax.set_xlabel("fraction of population targeted (ranked best-first)")
    ax.set_ylabel("cumulative incremental conversions (Qini)")
    ax.set_title(title or "Qini curve: uplift vs. response targeting")
    ax.legend(loc="best", frameon=False)
    ax.grid(ls=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def regret_plot(curves: dict[str, np.ndarray], path: str, title: str | None = None) -> None:
    """Plot cumulative regret over rounds for one or more bandits.

    curves maps a label -> a cumulative-regret array. A sublinear curve bends toward
    flat (the algorithm is learning); a straight line (random) means no learning.
    Lower is better.
    """
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for label, regret in curves.items():
        rounds = np.arange(1, len(regret) + 1)
        ax.plot(rounds, regret, lw=2, label=label)

    ax.set_xlabel("round")
    ax.set_ylabel("cumulative regret (reward lost vs. optimal)")
    ax.set_title(title or "Cumulative regret: LinUCB vs. Thompson sampling")
    ax.legend(loc="best", frameon=False)
    ax.grid(ls=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)

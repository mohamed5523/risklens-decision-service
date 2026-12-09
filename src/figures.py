"""Draw the figures used in the README and the slides from reports/ (no retraining).

Run from the project root after training: python -m src.figures
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import PROJECT_ROOT, load_config

NAMES = {"baseline": "Baseline (prior)", "logistic_regression": "Logistic regression",
         "random_forest": "Random forest", "hist_gradient_boosting": "Hist. gradient boosting"}


def cv_chart(metrics: dict, path) -> None:
    """Mean CV PR-AUC with one standard deviation for the baseline and the candidates."""
    rows = [(NAMES[k], v["pr_auc"]["mean"], v["pr_auc"]["std"]) for k, v in metrics["cv"].items()]
    labels, means, stds = zip(*rows)
    colors = ["#9aa5b1" if k != metrics["chosen_model"] else "#1f5f8b" for k in metrics["cv"]]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.barh(labels, means, xerr=stds, color=colors, capsize=4)
    for y, (m, s) in enumerate(zip(means, stds)):
        ax.text(m + s + 0.01, y, f"{m:.4f} ± {s:.4f}", va="center", fontsize=9)
    ax.set_xlim(0, 0.75)
    ax.set_xlabel("PR-AUC, 5-fold stratified CV on the training part")
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def threshold_chart(curve: pd.DataFrame, metrics: dict, path) -> None:
    """Out-of-fold cost on the training part for every threshold, with the chosen one marked."""
    t = metrics["threshold"]["value"]
    best = curve.loc[curve["threshold"] == t, "oof_cost"].iloc[0]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(curve["threshold"], curve["oof_cost"], color="#1f5f8b")
    ax.axvline(0.5, color="#9aa5b1", linestyle="--")
    ax.scatter([t], [best], color="#c0392b", zorder=3)
    ax.annotate(f"chosen {t:.2f}", (t, best), xytext=(t + 0.05, best + 2500), arrowprops={"arrowstyle": "->"})
    ax.text(0.51, curve["oof_cost"].max() * 0.95, "default 0.5", color="#5f6b76", fontsize=9)
    c = metrics["costs"]
    ax.set_xlabel("Threshold (call when probability is at or above it)")
    ax.set_ylabel(f"Cost ({c['missed_default']} per missed default,\n{c['unnecessary_call']} per unnecessary call)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Write docs/figures/cv_pr_auc.png and docs/figures/threshold_cost.png."""
    cfg = load_config()
    metrics = json.loads(cfg["paths"]["metrics"].read_text(encoding="utf-8"))
    curve = pd.read_csv(cfg["paths"]["threshold_costs"])
    out = PROJECT_ROOT / "docs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    cv_chart(metrics, out / "cv_pr_auc.png")
    threshold_chart(curve, metrics, out / "threshold_cost.png")
    print("Saved docs/figures/cv_pr_auc.png and docs/figures/threshold_cost.png")


if __name__ == "__main__":
    main()

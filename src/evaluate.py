"""Cost, threshold and report helpers."""

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score


def decision_cost(y_true, flagged, fn_cost: float, fp_cost: float) -> float:
    """Total cost of a call list: fn_cost per missed default plus fp_cost per unnecessary call."""
    y_true, flagged = np.asarray(y_true), np.asarray(flagged, dtype=bool)
    missed = np.sum((y_true == 1) & ~flagged)
    wasted = np.sum((y_true == 0) & flagged)
    return float(fn_cost * missed + fp_cost * wasted)


def choose_threshold(y_true, proba, fn_cost: float, fp_cost: float, grid) -> float:
    """Threshold from the grid with the lowest cost; on a tie the higher threshold wins (fewer calls)."""
    costs = [decision_cost(y_true, proba >= t, fn_cost, fp_cost) for t in grid]
    best = min(costs)
    return float(max(t for t, c in zip(grid, costs) if c == best))


def report(y_true, proba, threshold: float, fn_cost: float, fp_cost: float) -> dict:
    """Precision, recall, the four counts and the total cost when every probability >= threshold is called."""
    flagged = np.asarray(proba) >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true, flagged, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 2),
        "calls": int(tp + fp),
        "precision": round(float(tp / (tp + fp)), 4) if tp + fp else 0.0,
        "recall": round(float(tp / (tp + fn)), 4) if tp + fn else 0.0,
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "cost": decision_cost(y_true, flagged, fn_cost, fp_cost),
    }


def ranking_scores(y_true, proba) -> dict:
    """PR-AUC and ROC-AUC from probabilities."""
    return {
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
    }


def bootstrap_interval(y_true, model_proba, base_proba, threshold: float, base_threshold: float,
                       fn_cost: float, fp_cost: float, n: int, seed: int) -> dict:
    """95% bootstrap intervals for the model's PR-AUC and for the cost saved against the baseline."""
    y_true = np.asarray(y_true)
    rng = np.random.default_rng(seed)
    pr_aucs, savings = [], []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        y = y_true[idx]
        pr_aucs.append(average_precision_score(y, model_proba[idx]))
        savings.append(decision_cost(y, base_proba[idx] >= base_threshold, fn_cost, fp_cost)
                       - decision_cost(y, model_proba[idx] >= threshold, fn_cost, fp_cost))
    low, high = 2.5, 97.5
    return {
        "pr_auc_95ci": [round(float(np.percentile(pr_aucs, low)), 4), round(float(np.percentile(pr_aucs, high)), 4)],
        "cost_saved_95ci": [round(float(np.percentile(savings, low)), 1), round(float(np.percentile(savings, high)), 1)],
    }

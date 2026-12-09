import json

import numpy as np
from sklearn.metrics import average_precision_score

from src.evaluate import choose_threshold, decision_cost
from src.train import choose_model


def test_probabilities_are_valid(bundle, splits):
    _, X_test, _, _ = splits
    proba = bundle["pipeline"].predict_proba(X_test)
    assert proba.shape == (len(X_test), 2)
    assert ((proba >= 0) & (proba <= 1)).all()
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_model_beats_the_baseline_on_the_test_split(bundle, splits, cfg):
    _, X_test, _, y_test = splits
    proba = bundle["pipeline"].predict_proba(X_test)[:, 1]
    assert average_precision_score(y_test, proba) > y_test.mean()
    costs = cfg["costs"]
    model_cost = decision_cost(y_test, proba >= bundle["threshold"], costs["missed_default"], costs["unnecessary_call"])
    call_everyone = decision_cost(y_test, np.ones(len(y_test), bool), costs["missed_default"], costs["unnecessary_call"])
    assert model_cost < call_everyone


def test_saved_threshold_matches_the_report(bundle, cfg):
    report = json.loads(cfg["paths"]["metrics"].read_text())
    assert bundle["threshold"] == report["threshold"]["value"]
    assert bundle["model_name"] == report["chosen_model"]


def test_decision_cost_counts_both_errors():
    y = np.array([1, 1, 0, 0, 0])
    flagged = np.array([True, False, True, False, False])
    assert decision_cost(y, flagged, fn_cost=6, fp_cost=1) == 7.0


def test_threshold_tie_keeps_the_higher_value():
    y = np.array([0, 1])
    proba = np.array([0.1, 0.9])
    assert choose_threshold(y, proba, 6, 1, [0.2, 0.5, 0.8]) == 0.8


def scores(mean, spread):
    return {"pr_auc": np.array([mean - spread, mean, mean + spread])}


def test_selection_rule_keeps_logistic_regression_for_a_small_gain():
    results = {"logistic_regression": scores(0.50, 0.02), "random_forest": scores(0.51, 0.01),
               "hist_gradient_boosting": scores(0.505, 0.01)}
    assert choose_model(results, margin=1.0) == "logistic_regression"


def test_selection_rule_picks_the_best_tree_model_that_clears_the_bar():
    results = {"logistic_regression": scores(0.50, 0.01), "random_forest": scores(0.53, 0.01),
               "hist_gradient_boosting": scores(0.54, 0.01)}
    assert choose_model(results, margin=1.0) == "hist_gradient_boosting"

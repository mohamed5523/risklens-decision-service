"""Train RiskLens: baseline and candidates on shared folds, selection rule, cost threshold, one test report.

Run from the project root: python -m src.train
"""

import json
import warnings

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split

from src.config import PROJECT_ROOT, load_config, tracking_uri
from src.data import load_data, validate
from src.evaluate import bootstrap_interval, choose_threshold, decision_cost, ranking_scores, report
from src.features import build_pipeline, input_columns

CANDIDATES = {
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "hist_gradient_boosting": HistGradientBoostingClassifier,
}


def split(df, cfg: dict, months: int):
    """Stratified train/test split; the same settings always give the same rows."""
    X, y = df[input_columns(months)], df[cfg["data"]["target"]]
    s = cfg["split"]
    return train_test_split(X, y, test_size=s["test_size"], random_state=s["random_state"], stratify=y)


def cv_scores(pipeline, X, y, folds) -> dict:
    """Fold PR-AUC and ROC-AUC on the given folds."""
    out = cross_validate(pipeline, X, y, cv=folds, scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc"})
    return {"pr_auc": out["test_pr_auc"], "roc_auc": out["test_roc_auc"]}


def choose_model(results: dict, margin: float) -> str:
    """Selection rule from SCOPING.md, written before the first run.

    Logistic regression is kept unless a tree model's mean CV PR-AUC beats it by more than
    `margin` standard deviations of logistic regression's fold scores; among tree models that
    clear the bar, the higher mean wins.
    """
    simple = results["logistic_regression"]["pr_auc"]
    bar = simple.mean() + margin * simple.std()
    winners = {name: r["pr_auc"].mean() for name, r in results.items()
               if name in ("random_forest", "hist_gradient_boosting") and r["pr_auc"].mean() > bar}
    return max(winners, key=winners.get) if winners else "logistic_regression"


def summary(scores: dict) -> dict:
    """Mean, standard deviation and fold values of each score, rounded to 4 decimals."""
    return {
        metric: {"mean": round(float(v.mean()), 4), "std": round(float(v.std()), 4),
                 "folds": [round(float(x), 4) for x in v]}
        for metric, v in scores.items()
    }


def log_run(name: str, stage: str, params: dict, metrics: dict, pipeline, example, chosen: bool) -> str:
    """One MLflow run with parameters, tags, metrics and the fitted pipeline; returns the run ID."""
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags({"model_type": name, "stage": stage, "chosen": str(chosen).lower()})
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(pipeline, artifact_path="model", input_example=example)
    return run.info.run_id


def main() -> None:
    """Run the whole training flow and save the model bundle and reports/metrics.json."""
    cfg = load_config()
    months = cfg["features"]["months"]
    costs, cv, sel = cfg["costs"], cfg["cv"], cfg["selection"]
    fn_cost, fp_cost = costs["missed_default"], costs["unnecessary_call"]

    df = load_data(cfg)
    validate(df, cfg)
    X_train, X_test, y_train, y_test = split(df, cfg, months)
    print(f"Rows: {len(X_train):,} train, {len(X_test):,} test, default rate {y_train.mean():.4f} (train)")

    folds = StratifiedKFold(n_splits=cv["n_splits"], shuffle=True, random_state=cv["random_state"])
    print(f"\n{cv['n_splits']}-fold stratified CV on the training part, same folds for every model")
    pipelines = {"baseline": build_pipeline(DummyClassifier(**cfg["baseline"]), months)}
    params = {"baseline": cfg["baseline"]}
    for name, model_class in CANDIDATES.items():
        params[name] = cfg["models"][name]
        pipelines[name] = build_pipeline(model_class(**params[name]), months)

    results = {}
    for name, pipe in pipelines.items():
        results[name] = cv_scores(pipe, X_train, y_train, folds)
        pr, roc = results[name]["pr_auc"], results[name]["roc_auc"]
        print(f"  {name:<24} PR-AUC {pr.mean():.4f} ± {pr.std():.4f}   ROC-AUC {roc.mean():.4f} ± {roc.std():.4f}")

    chosen = choose_model({k: v for k, v in results.items() if k != "baseline"}, sel["std_margin"])
    if results[chosen]["pr_auc"].mean() <= results["baseline"]["pr_auc"].mean():
        raise SystemExit(f"{chosen} does not beat the baseline; nothing was saved.")
    print(f"Chosen by the selection rule: {chosen}")

    grid = np.round(np.arange(costs["grid_start"], costs["grid_stop"] + 1e-9, costs["grid_step"]), 2)
    oof = cross_val_predict(pipelines[chosen], X_train, y_train, cv=folds, method="predict_proba")[:, 1]
    threshold = choose_threshold(y_train, oof, fn_cost, fp_cost, grid)
    base_oof = cross_val_predict(pipelines["baseline"], X_train, y_train, cv=folds, method="predict_proba")[:, 1]
    base_threshold = choose_threshold(y_train, base_oof, fn_cost, fp_cost, grid)
    sensitivity = {f"{ratio}:1": choose_threshold(y_train, oof, ratio, fp_cost, grid) for ratio in costs["sensitivity_ratios"]}
    curve = pd.DataFrame({"threshold": grid,
                          "oof_cost": [decision_cost(y_train, oof >= t, fn_cost, fp_cost) for t in grid]})
    print(f"Threshold from out-of-fold training probabilities ({fn_cost}:{fp_cost} costs): {threshold:.2f}")
    print(f"  same rule with other cost ratios: {sensitivity}")

    df6 = load_data(cfg, months=cfg["ablation"]["months"])
    X6_train, _, y6_train, _ = split(df6, cfg, cfg["ablation"]["months"])
    ablation_pipe = build_pipeline(CANDIDATES[chosen](**params[chosen]), cfg["ablation"]["months"])
    ablation = cv_scores(ablation_pipe, X6_train, y6_train, folds)
    print(f"  ablation, {chosen} with {cfg['ablation']['months']} months: PR-AUC {ablation['pr_auc'].mean():.4f} ± {ablation['pr_auc'].std():.4f}")

    for pipe in pipelines.values():
        pipe.fit(X_train, y_train)
    ablation_pipe.fit(X6_train, y6_train)

    model_proba = pipelines[chosen].predict_proba(X_test)[:, 1]
    base_proba = pipelines["baseline"].predict_proba(X_test)[:, 1]
    test = {
        "model": {**ranking_scores(y_test, model_proba),
                  "at_0.5": report(y_test, model_proba, 0.5, fn_cost, fp_cost),
                  "at_threshold": report(y_test, model_proba, threshold, fn_cost, fp_cost)},
        "baseline": {**ranking_scores(y_test, base_proba),
                     "at_0.5": report(y_test, base_proba, 0.5, fn_cost, fp_cost),
                     "at_threshold": report(y_test, base_proba, base_threshold, fn_cost, fp_cost)},
        **bootstrap_interval(y_test.to_numpy(), model_proba, base_proba, threshold, base_threshold,
                             fn_cost, fp_cost, cfg["bootstrap"]["n"], cfg["bootstrap"]["seed"]),
    }
    latest = X_test["status_1"]
    groups = {"paid_or_no_balance": latest <= -1, "revolving": latest == 0, "late": latest >= 1}
    test["by_latest_status"] = {
        name: {"accounts": int(mask.sum()), "defaults": int(y_test[mask].sum()),
               **report(y_test[mask], model_proba[mask.to_numpy()], threshold, fn_cost, fp_cost)}
        for name, mask in groups.items()
    }
    m = test["model"]
    print(f"\nTest set, used once ({len(X_test):,} accounts)")
    print(f"  PR-AUC {m['pr_auc']:.4f} (baseline {test['baseline']['pr_auc']:.4f}), ROC-AUC {m['roc_auc']:.4f}")
    for label, r in (("0.5", m["at_0.5"]), (f"{threshold:.2f}", m["at_threshold"]),
                     (f"baseline {base_threshold:.2f}", test["baseline"]["at_threshold"])):
        print(f"  at {label:<14} precision {r['precision']:.4f} recall {r['recall']:.4f} "
              f"TP {r['tp']} FP {r['fp']} FN {r['fn']} TN {r['tn']} cost {r['cost']:,.0f}")
    for name, r in test["by_latest_status"].items():
        print(f"  latest month {name:<19} {r['accounts']:>5} accounts, {r['defaults']:>4} defaults, "
              f"recall {r['recall']:.4f}, called {r['calls']}")

    warnings.filterwarnings("ignore", message="Hint: Inferred schema contains integer column")
    mlflow.set_tracking_uri(tracking_uri(cfg))
    name = cfg["mlflow"]["experiment_name"]
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=cfg["paths"]["mlflow_artifacts"].as_uri())
    mlflow.set_experiment(name)
    example = X_train.head(3)
    run_ids = {}
    for run_name, pipe in pipelines.items():
        scores = results[run_name]
        run_ids[run_name] = log_run(run_name, "cv", {**params[run_name], "months": months},
                                    {"cv_pr_auc_mean": scores["pr_auc"].mean(), "cv_pr_auc_std": scores["pr_auc"].std(),
                                     "cv_roc_auc_mean": scores["roc_auc"].mean(), "cv_roc_auc_std": scores["roc_auc"].std()},
                                    pipe, example, run_name == chosen)
    log_run(f"{chosen}_{cfg['ablation']['months']}_months", "ablation",
            {**params[chosen], "months": cfg["ablation"]["months"]},
            {"cv_pr_auc_mean": ablation["pr_auc"].mean(), "cv_pr_auc_std": ablation["pr_auc"].std(),
             "cv_roc_auc_mean": ablation["roc_auc"].mean(), "cv_roc_auc_std": ablation["roc_auc"].std()},
            ablation_pipe, X6_train.head(3), False)
    final_metrics = {
        "cv_pr_auc_mean": results[chosen]["pr_auc"].mean(), "cv_pr_auc_std": results[chosen]["pr_auc"].std(),
        "threshold": threshold, "test_pr_auc": m["pr_auc"], "test_roc_auc": m["roc_auc"],
        "test_cost_at_threshold": m["at_threshold"]["cost"], "test_cost_at_0.5": m["at_0.5"]["cost"],
        "test_recall_at_threshold": m["at_threshold"]["recall"], "test_precision_at_threshold": m["at_threshold"]["precision"],
    }
    log_run(f"{chosen}_final", "final", {**params[chosen], "months": months, "missed_default_cost": fn_cost,
                                          "unnecessary_call_cost": fp_cost},
            final_metrics, pipelines[chosen], example, True)
    print(f"Logged 6 runs to MLflow experiment '{name}'")

    metrics = {
        "rows": {"train": len(X_train), "test": len(X_test)},
        "default_rate": {"train": round(float(y_train.mean()), 4), "test": round(float(y_test.mean()), 4)},
        "costs": {"missed_default": fn_cost, "unnecessary_call": fp_cost},
        "cv": {name: summary(r) for name, r in results.items()},
        "chosen_model": chosen,
        "selection_rule": f"tree model only if mean PR-AUC > logistic mean + {sel['std_margin']} x logistic std",
        "ablation": {"model": chosen, "months": cfg["ablation"]["months"], **summary(ablation)},
        "threshold": {"value": threshold, "baseline": base_threshold, "by_cost_ratio": sensitivity},
        "test": test,
    }
    paths = cfg["paths"]
    paths["metrics"].parent.mkdir(parents=True, exist_ok=True)
    paths["metrics"].write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    curve.to_csv(paths["threshold_costs"], index=False)
    paths["model"].parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipelines[chosen], "threshold": threshold, "model_name": chosen,
                 "features": input_columns(months)}, paths["model"], compress=3)
    for path in (paths["metrics"], paths["threshold_costs"], paths["model"]):
        print(f"Saved {path.relative_to(PROJECT_ROOT).as_posix()}")


if __name__ == "__main__":
    main()

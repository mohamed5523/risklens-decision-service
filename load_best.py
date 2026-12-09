"""Load the model of the best MLflow run and score the three README example accounts.

"Best" is the candidate run (stage = cv) with the highest mean CV PR-AUC.
Run from the project root after training: python load_best.py
"""

import mlflow
import mlflow.sklearn

from src.config import load_config, tracking_uri
from src.examples import EXAMPLES
from src.features import request_to_frame


def best_run(cfg: dict):
    """The candidate run with the highest mean CV PR-AUC."""
    mlflow.set_tracking_uri(tracking_uri(cfg))
    experiment = mlflow.get_experiment_by_name(cfg["mlflow"]["experiment_name"])
    if experiment is None:
        raise SystemExit("No MLflow experiment yet. Run 'python -m src.train' first.")
    runs = mlflow.search_runs([experiment.experiment_id], filter_string="tags.stage = 'cv'",
                              order_by=["metrics.cv_pr_auc_mean DESC"])
    return runs.iloc[0]


def main() -> None:
    """Print the best run, load its model and score the example accounts."""
    cfg = load_config()
    run = best_run(cfg)
    print(f"Best run: {run['tags.mlflow.runName']} ({run['run_id']}), "
          f"CV PR-AUC {run['metrics.cv_pr_auc_mean']:.4f} ± {run['metrics.cv_pr_auc_std']:.4f}")
    model = mlflow.sklearn.load_model(f"runs:/{run['run_id']}/model")
    for name, account in EXAMPLES.items():
        proba = model.predict_proba(request_to_frame(account, cfg["features"]["months"]))[0, 1]
        print(f"  {name:<10} probability {proba:.4f}")


if __name__ == "__main__":
    main()

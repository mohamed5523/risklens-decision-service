"""Load the saved model bundle and score one account."""

import os
from pathlib import Path

import joblib

from src.features import request_to_frame

CALL, NO_CALL = "call", "no call"


def model_path(cfg: dict) -> Path:
    """The model file from config.toml, or RISKLENS_MODEL_PATH when it is set."""
    return Path(os.environ.get("RISKLENS_MODEL_PATH", cfg["paths"]["model"]))


def load_bundle(path: str | Path) -> dict:
    """Load {pipeline, threshold, model_name, features}, or fail with a message that says what to run."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}. Run 'python -m src.train' first.")
    return joblib.load(path)


def score(bundle: dict, request: dict) -> dict:
    """Default probability (plain float, 0 to 1) and the recommended action for one validated request."""
    months = sum(1 for c in bundle["features"] if c.startswith("status_"))
    proba = float(bundle["pipeline"].predict_proba(request_to_frame(request, months))[0, 1])
    return {
        "probability": round(proba, 4),
        "decision": CALL if proba >= bundle["threshold"] else NO_CALL,
        "threshold": bundle["threshold"],
    }

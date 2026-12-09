"""Read config.toml, the single place for settings."""

import tomllib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(path: Path = PROJECT_ROOT / "config.toml") -> dict:
    """Return the settings, with every entry in [paths] made absolute."""
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    cfg["paths"] = {key: PROJECT_ROOT / value for key, value in cfg["paths"].items()}
    return cfg


def tracking_uri(cfg: dict) -> str:
    """SQLite tracking URI for MLflow, anchored to the project root."""
    return "sqlite:///" + cfg["paths"]["mlflow_db"].as_posix()

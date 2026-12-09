import pytest
from fastapi.testclient import TestClient

from app.main import app
from src.config import load_config
from src.data import load_data
from src.predict import load_bundle, model_path
from src.train import split


@pytest.fixture(scope="session")
def cfg():
    """Settings from config.toml (read-only)."""
    return load_config()


@pytest.fixture(scope="session")
def splits(cfg):
    """The same stratified train/test split that src/train.py uses."""
    if not cfg["paths"]["raw_data"].exists():
        pytest.fail("data/raw/credit_default.csv is missing: run 'python -m src.get_data' first")
    return split(load_data(cfg), cfg, cfg["features"]["months"])


@pytest.fixture(scope="session")
def bundle(cfg):
    """The committed model bundle."""
    return load_bundle(model_path(cfg))


@pytest.fixture
def client(tmp_path, monkeypatch):
    """TestClient for the API, writing its prediction log to a temporary file."""
    monkeypatch.setenv("RISKLENS_LOG_PATH", str(tmp_path / "predictions.jsonl"))
    with TestClient(app) as test_client:
        yield test_client

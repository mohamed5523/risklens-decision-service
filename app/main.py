"""FastAPI service for RiskLens.

Run from the project root: python -m uvicorn app.main:app --port 8000
"""

import json
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, Request

from app.schemas import AccountRequest, HealthResponse, PredictionResponse
from src.config import load_config
from src.predict import load_bundle, model_path, score


def log_path(cfg: dict) -> Path:
    """Prediction log file from config.toml, or RISKLENS_LOG_PATH when it is set."""
    return Path(os.environ.get("RISKLENS_LOG_PATH", cfg["paths"]["prediction_log"]))


def write_log(path: Path, features: dict, result: dict) -> None:
    """Append one JSON line: UTC timestamp, the model inputs and the prediction, nothing else."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "features": features, "probability": result["probability"], "decision": result["decision"]}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at start-up."""
    cfg = load_config()
    app.state.bundle = load_bundle(model_path(cfg))
    app.state.log_path = log_path(cfg)
    yield


app = FastAPI(
    title="RiskLens API",
    description="Probability that a card account misses next month's payment, and whether to call it. "
                "Decision support for a collections team; trained on the UCI Default of Credit Card Clients data.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Report that the service is up and which model it serves."""
    return HealthResponse(status="ok", model=request.app.state.bundle["model_name"])


@app.post("/predict", response_model=PredictionResponse)
def predict(account: AccountRequest, request: Request) -> PredictionResponse:
    """Score one validated account and log the prediction."""
    features = account.model_dump()
    result = score(request.app.state.bundle, features)
    write_log(request.app.state.log_path, features, result)
    return PredictionResponse(**result)

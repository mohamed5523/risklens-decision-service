import json
import time

import pytest

from app.main import app
from src.examples import EXAMPLES
from src.predict import score

VALID = EXAMPLES["two_months_late"]


def without(field: str) -> dict:
    return {k: v for k, v in VALID.items() if k != field}


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


@pytest.mark.parametrize("name", list(EXAMPLES))
def test_examples_return_a_probability_and_a_decision(client, bundle, name):
    response = client.post("/predict", json=EXAMPLES[name])
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["probability"] <= 1
    assert body["decision"] in {"call", "no call"}
    assert body == score(bundle, EXAMPLES[name])


@pytest.mark.parametrize(
    "payload, field",
    [({**VALID, "credit_limit": "fifty thousand"}, "credit_limit"),
     ({**VALID, "bill_1": 2_000_000}, "bill_1"),
     ({**VALID, "status_1": "late_9_months"}, "status_1"),
     (without("paid_3"), "paid_3"),
     ({**VALID, "customer_name": "A. Test"}, "customer_name")],
    ids=["wrong_type", "out_of_range", "unknown_category", "missing_field", "extra_field"],
)
def test_invalid_request_returns_422_naming_the_field(client, payload, field):
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert [err["loc"] for err in response.json()["detail"]] == [["body", field]]


@pytest.mark.parametrize("field, value", [("credit_limit", -1), ("paid_1", -100), ("credit_limit", 9999)])
def test_negative_and_below_limit_values_are_rejected(client, field, value):
    response = client.post("/predict", json={**VALID, field: value})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", field]


def test_a_number_sent_as_text_is_rejected(client):
    assert client.post("/predict", json={**VALID, "paid_1": "0"}).status_code == 422


def test_prediction_log_holds_only_features_prediction_and_time(client, tmp_path):
    client.post("/predict", json=VALID)
    lines = (tmp_path / "predictions.jsonl").read_text().splitlines()
    record = json.loads(lines[-1])
    assert set(record) == {"timestamp", "features", "probability", "decision"}
    assert record["features"] == VALID


class FailingBundle(dict):
    """Stand-in that fails if the model is ever asked to predict."""

    def __getitem__(self, key):
        raise AssertionError("the model should not run for an invalid request")


def test_invalid_request_never_reaches_the_model_or_the_log(client, tmp_path, monkeypatch):
    monkeypatch.setattr(app.state, "bundle", FailingBundle())
    assert client.post("/predict", json={**VALID, "bill_2": "x"}).status_code == 422
    assert not (tmp_path / "predictions.jsonl").exists()


def test_one_prediction_takes_less_than_a_second(client):
    client.post("/predict", json=VALID)
    start = time.perf_counter()
    response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    assert time.perf_counter() - start < 1.0

import pandas as pd
import pytest

from src.data import raw_name, validate
from src.features import input_columns


def test_raw_names_follow_the_uci_columns():
    assert [raw_name(c) for c in ["credit_limit", "status_1", "status_2", "bill_3", "paid_1"]] == \
        ["LIMIT_BAL", "PAY_0", "PAY_2", "BILL_AMT3", "PAY_AMT1"]


def test_loaded_data_has_the_expected_shape(splits, cfg):
    X_train, X_test, y_train, y_test = splits
    assert len(X_train) + len(X_test) == 30000
    assert list(X_train.columns) == input_columns(cfg["features"]["months"])
    assert abs(y_train.mean() - y_test.mean()) < 0.001


def good_frame():
    """A two-row frame that passes validation."""
    row = {c: 0 for c in input_columns(3)} | {"credit_limit": 10000, "default_next_month": 0}
    return pd.DataFrame([row, row | {"default_next_month": 1}])


def test_validate_accepts_a_good_frame(cfg):
    validate(good_frame(), cfg)


@pytest.mark.parametrize(
    "change, message",
    [(lambda df: df.drop(columns="bill_2"), "Missing columns"),
     (lambda df: df.assign(paid_1=[1.0, None]), "Missing values"),
     (lambda df: df.assign(status_1=[0, 9]), "Unknown status codes"),
     (lambda df: df.assign(default_next_month=[0, 2]), "Target must be 0 or 1"),
     (lambda df: df.assign(credit_limit=[0, 10000]), "Credit limit must be positive")],
    ids=["missing_column", "missing_value", "unknown_status", "bad_target", "zero_limit"],
)
def test_validate_rejects_bad_data(cfg, change, message):
    with pytest.raises(ValueError, match=message):
        validate(change(good_frame()), cfg)

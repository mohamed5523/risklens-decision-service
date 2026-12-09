from typing import get_args

import pytest

from app.schemas import AccountRequest
from src.features import STATUS_CODES, StatusLabel, input_columns

PROPERTIES = AccountRequest.model_json_schema()["properties"]


@pytest.mark.parametrize("field", ["credit_limit", "bill_1", "bill_2", "bill_3", "paid_1", "paid_2", "paid_3"])
def test_limits_match_config(field, cfg):
    assert [PROPERTIES[field]["minimum"], PROPERTIES[field]["maximum"]] == cfg["limits"][field]


def test_status_values_are_the_feature_labels():
    assert list(get_args(StatusLabel)) == list(STATUS_CODES)


def test_fields_follow_the_training_columns(cfg):
    assert list(AccountRequest.model_fields) == input_columns(cfg["features"]["months"])


def test_every_field_is_required():
    assert set(AccountRequest.model_json_schema()["required"]) == set(AccountRequest.model_fields)

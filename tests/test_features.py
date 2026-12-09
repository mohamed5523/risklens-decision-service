import numpy as np
import pandas as pd
import pytest

from src.features import (STATUS_CODES, add_features, input_columns, months_late, payment_ratio,
                          request_to_frame, signed_log, utilisation)
from src.examples import EXAMPLES


def s(*values):
    return pd.Series(values, dtype=float)


def test_utilisation_edge_cases():
    out = utilisation(s(0, 50000, -20000, 120000), s(100000, 100000, 100000, 100000))
    assert out.tolist() == [0.0, 0.5, -0.2, 1.2]


def test_utilisation_is_missing_for_a_zero_limit():
    assert np.isnan(utilisation(s(5000), s(0)).iloc[0])


@pytest.mark.parametrize(
    "paid, previous_bill, expected",
    [(0, 10000, 0.0), (5000, 10000, 0.5), (10000, 10000, 1.0), (25000, 10000, 1.0),
     (0, 0, 1.0), (3000, 0, 1.0), (0, -5000, 1.0)],
    ids=["nothing_paid", "half_paid", "fully_paid", "overpaid", "nothing_owed", "paid_without_bill", "in_credit"],
)
def test_payment_ratio(paid, previous_bill, expected):
    assert payment_ratio(s(paid), s(previous_bill)).iloc[0] == expected


def test_payment_ratio_keeps_a_missing_payment_missing():
    assert np.isnan(payment_ratio(s(np.nan), s(10000)).iloc[0])


def test_months_late_counts_only_codes_of_one_and_above():
    statuses = pd.DataFrame({"status_1": [-2, 1, 8], "status_2": [-1, 0, 2], "status_3": [0, 0, 3]})
    assert months_late(statuses).tolist() == [0, 1, 3]


def test_signed_log_keeps_sign_and_zero():
    out = signed_log([-1000.0, 0.0, 1000.0])
    assert out[1] == 0.0
    assert out[0] == -out[2] > -10


def test_status_codes_cover_the_data_values():
    assert sorted(STATUS_CODES.values()) == list(range(-2, 9))
    assert len(set(STATUS_CODES)) == 11


def test_request_to_frame_maps_words_to_codes_in_training_order():
    frame = request_to_frame(EXAMPLES["two_months_late"], months=3)
    assert list(frame.columns) == input_columns(3)
    assert frame.loc[0, "status_1"] == 2 and frame.loc[0, "status_3"] == 0


def test_add_features_adds_three_columns_without_changing_inputs():
    frame = request_to_frame(EXAMPLES["two_months_late"], months=3)
    out = add_features(frame)
    assert list(out.columns) == input_columns(3) + ["utilisation", "payment_ratio", "months_late"]
    assert out.loc[0, "payment_ratio"] == 0.0 and out.loc[0, "months_late"] == 2
    pd.testing.assert_frame_equal(out[input_columns(3)], frame)

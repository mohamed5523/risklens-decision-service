"""Feature definitions shared by training, the API and the demo."""

from typing import Literal, get_args

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

StatusLabel = Literal[
    "no_balance", "paid_in_full", "revolving",
    "late_1_month", "late_2_months", "late_3_months", "late_4_months",
    "late_5_months", "late_6_months", "late_7_months", "late_8_months",
]
STATUS_CODES = dict(zip(get_args(StatusLabel), range(-2, 9)))
STATUS_LABELS = {code: label for label, code in STATUS_CODES.items()}

DERIVED = ["utilisation", "payment_ratio", "months_late"]


def input_columns(months: int) -> list[str]:
    """Model input columns in a fixed order: credit limit, then status, bill and paid per month."""
    cols = ["credit_limit"]
    for kind in ("status", "bill", "paid"):
        cols += [f"{kind}_{m}" for m in range(1, months + 1)]
    return cols


def utilisation(bill: pd.Series, credit_limit: pd.Series) -> pd.Series:
    """Latest statement balance as a share of the credit limit (negative when the account is in credit)."""
    return bill / credit_limit.where(credit_limit > 0)


def payment_ratio(paid: pd.Series, previous_bill: pd.Series) -> pd.Series:
    """Share of the previous statement that was paid, between 0 and 1; 1 when nothing was owed."""
    owed = previous_bill.where(previous_bill > 0)
    return (paid / owed).clip(0, 1).fillna(1.0).where(paid.notna())


def months_late(statuses: pd.DataFrame) -> pd.Series:
    """Number of months with a payment delay (status code 1 or more)."""
    return (statuses >= 1).sum(axis=1)


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of X with utilisation, payment_ratio and months_late added."""
    X = X.copy()
    X["utilisation"] = utilisation(X["bill_1"], X["credit_limit"])
    X["payment_ratio"] = payment_ratio(X["paid_1"], X["bill_2"])
    X["months_late"] = months_late(X[[c for c in X.columns if c.startswith("status_")]])
    return X


def signed_log(values):
    """log(1 + |x|) with the sign of x, so large and negative amounts stay on a usable scale."""
    values = np.asarray(values, dtype=float)
    return np.sign(values) * np.log1p(np.abs(values))


def build_pipeline(model, months: int) -> Pipeline:
    """Derived features, then scaling and encoding, then the model: every learned step is inside."""
    cols = input_columns(months)
    amounts = [c for c in cols if not c.startswith("status_")]
    statuses = [c for c in cols if c.startswith("status_")]
    prep = ColumnTransformer([
        ("amounts", Pipeline([("log", FunctionTransformer(signed_log)), ("scale", StandardScaler())]), amounts),
        ("derived", StandardScaler(), DERIVED),
        ("status", OneHotEncoder(handle_unknown="ignore"), statuses),
    ])
    return Pipeline([
        ("features", FunctionTransformer(add_features)),
        ("prep", prep),
        ("model", model),
    ])


def request_to_frame(request: dict, months: int) -> pd.DataFrame:
    """One API or form request (status as words) as a one-row frame with status codes, in training order."""
    row = {key: STATUS_CODES[value] if key.startswith("status_") else value for key, value in request.items()}
    return pd.DataFrame([row])[input_columns(months)]

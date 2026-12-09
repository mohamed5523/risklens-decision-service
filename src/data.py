"""Load the raw UCI table, rename its columns and check it."""

import pandas as pd

from src.features import STATUS_CODES, input_columns

RAW_TARGET = "default payment next month"


def raw_name(column: str) -> str:
    """UCI column name for one of our column names (the September status column is PAY_0 in the file)."""
    if column == "credit_limit":
        return "LIMIT_BAL"
    kind, month = column.rsplit("_", 1)
    if kind == "status":
        return "PAY_0" if month == "1" else f"PAY_{month}"
    return {"bill": "BILL_AMT", "paid": "PAY_AMT"}[kind] + month


def load_data(cfg: dict, months: int | None = None) -> pd.DataFrame:
    """Read data/raw/credit_default.csv and return the model inputs plus the target, renamed."""
    months = months or cfg["features"]["months"]
    path = cfg["paths"]["raw_data"]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run 'python -m src.get_data' first.")
    raw = pd.read_csv(path)
    cols = input_columns(months)
    df = raw[[raw_name(c) for c in cols] + [RAW_TARGET]]
    df.columns = cols + [cfg["data"]["target"]]
    return df


def validate(df: pd.DataFrame, cfg: dict) -> None:
    """Raise ValueError for missing columns or values, unknown status codes or a non-binary target."""
    target = cfg["data"]["target"]
    expected = input_columns(cfg["features"]["months"]) + [target]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    gaps = [c for c in expected if df[c].isna().any()]
    if gaps:
        raise ValueError(f"Missing values in: {gaps}")
    status_cols = [c for c in expected if c.startswith("status_")]
    unknown = sorted(set(df[status_cols].stack()) - set(STATUS_CODES.values()))
    if unknown:
        raise ValueError(f"Unknown status codes: {unknown}")
    if not df[target].isin([0, 1]).all():
        raise ValueError("Target must be 0 or 1")
    if (df["credit_limit"] <= 0).any():
        raise ValueError("Credit limit must be positive")

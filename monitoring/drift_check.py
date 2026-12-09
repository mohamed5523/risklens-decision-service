"""Data drift check with PSI and the two-sample KS test, one numeric input at a time.

Reference: a sample of the training split. Current: another sample of the training split in which
one feature is shifted on purpose ([monitoring] in config.toml); every other feature is unchanged.
Run from the project root: python -m monitoring.drift_check
"""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import load_config
from src.data import load_data
from src.train import split


def psi(reference, current, bins: int = 10) -> float:
    """Population Stability Index of `current` against `reference`, with quantile bins from the reference."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(reference, edges)[0] / len(reference) + 1e-6
    cur_share = np.histogram(current, edges)[0] / len(current) + 1e-6
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def drift_status(psi_value: float, ks_p: float, psi_limit: float, ks_p_limit: float) -> str:
    """DRIFT when PSI reaches its limit or the KS p-value falls below its limit, otherwise OK."""
    return "DRIFT" if psi_value >= psi_limit or ks_p < ks_p_limit else "OK"


def drift_table(reference: pd.DataFrame, current: pd.DataFrame, features: list[str], m: dict) -> pd.DataFrame:
    """PSI, KS p-value and status for each feature."""
    rows = []
    for name in features:
        value = psi(reference[name], current[name], m["psi_bins"])
        p = float(ks_2samp(reference[name], current[name]).pvalue)
        rows.append({"feature": name, "psi": round(value, 3), "ks_p_value": round(p, 4),
                     "status": drift_status(value, p, m["psi_limit"], m["ks_p_limit"])})
    return pd.DataFrame(rows)


def main() -> None:
    """Build the two samples, shift one feature and print the status of every numeric input."""
    cfg = load_config()
    m = cfg["monitoring"]
    X_train, _, _, _ = split(load_data(cfg), cfg, cfg["features"]["months"])
    halves = X_train.sample(frac=1.0, random_state=m["seed"])
    reference, current = halves.iloc[: len(halves) // 2], halves.iloc[len(halves) // 2:].copy()
    current[m["shifted_feature"]] = current[m["shifted_feature"]] * m["shift_factor"]

    numeric = [c for c in X_train.columns if not c.startswith("status_")]
    print(f"Reference: {len(reference):,} training accounts. Current: {len(current):,} other training accounts, "
          f"with {m['shifted_feature']} x {m['shift_factor']} (simulated shift).")
    print(f"Rule: DRIFT if PSI >= {m['psi_limit']} or KS p-value < {m['ks_p_limit']}\n")
    print(drift_table(reference, current, numeric, m).to_string(index=False))


if __name__ == "__main__":
    main()

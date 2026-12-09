"""RiskLens demo for a collections team.

Run from the project root: python -m streamlit run streamlit_app.py
"""

from typing import get_args

import requests
import streamlit as st
from pydantic import ValidationError

from app.schemas import AccountRequest
from src.config import load_config
from src.features import StatusLabel
from src.predict import load_bundle, model_path, score

cfg = load_config()
limits = cfg["limits"]
cost_ratio = cfg["costs"]["missed_default"] / cfg["costs"]["unnecessary_call"]
STATUS_TEXT = {
    "no_balance": "No balance to pay",
    "paid_in_full": "Paid in full",
    "revolving": "Revolving credit (minimum paid)",
    **{f"late_{n}_month{'s' if n > 1 else ''}": f"{n} month{'s' if n > 1 else ''} late" for n in range(1, 9)},
}


@st.cache_resource
def get_bundle(path: str) -> dict:
    """Load the model once per server process."""
    return load_bundle(path)


def readable(error: ValidationError) -> str:
    """One short line per rejected field."""
    return "\n".join(f"- **{e['loc'][-1]}**: {e['msg']}" for e in error.errors())


def call_api(base_url: str, account: dict) -> tuple[dict | None, str | None]:
    """POST the account to the API; return (result, None) or (None, message)."""
    try:
        response = requests.post(f"{base_url.rstrip('/')}/predict", json=account, timeout=cfg["app"]["timeout_seconds"])
    except requests.exceptions.Timeout:
        return None, "The API did not answer in time. Try again in a moment."
    except requests.exceptions.RequestException:
        return None, "Cannot reach the API. Check that it is running and that the address in the sidebar is right."
    if response.status_code == 422:
        fields = sorted({str(err["loc"][-1]) for err in response.json().get("detail", [])})
        return None, f"The API rejected the input. Please check: {', '.join(fields)}."
    if response.status_code != 200:
        return None, f"The API returned an unexpected status ({response.status_code})."
    return response.json(), None


def amount(label: str, key: str, value: int, step: int = 1000) -> int:
    """Number input bounded by the same limits as the API."""
    low, high = limits[key]
    return st.number_input(label, min_value=low, max_value=high, value=value, step=step, key=key)


st.set_page_config(page_title="RiskLens")
st.title("RiskLens")
st.caption("Will this card account miss next month's payment? A call-list helper for the collections team.")

with st.sidebar:
    st.header("Settings")
    use_api = st.toggle("Use the FastAPI service", value=False)
    api_url = st.text_input("API address", value=cfg["app"]["api_url"], disabled=not use_api)

statuses = list(get_args(StatusLabel))
with st.form("account"):
    credit_limit = amount("Credit limit (NT$)", "credit_limit", 50000, step=10000)
    st.markdown("**Last three months** (1 = latest)")
    cols = st.columns(3)
    entered = {}
    defaults = {1: ("late_2_months", 48000, 0), 2: ("late_2_months", 47000, 1500), 3: ("revolving", 45000, 1600)}
    for month, col in zip((1, 2, 3), cols):
        status, bill, paid = defaults[month]
        with col:
            st.markdown(f"Month {month}")
            entered[f"status_{month}"] = st.selectbox("Repayment status", statuses, index=statuses.index(status),
                                                      format_func=STATUS_TEXT.get, key=f"status_{month}")
            entered[f"bill_{month}"] = amount("Statement balance", f"bill_{month}", bill)
            entered[f"paid_{month}"] = amount("Amount paid", f"paid_{month}", paid)
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    raw = {"credit_limit": int(credit_limit), **{k: (int(v) if not k.startswith("status_") else v) for k, v in entered.items()}}
    try:
        account = AccountRequest(**raw).model_dump()
    except ValidationError as err:
        st.error("Some values cannot be scored:\n" + readable(err))
        st.stop()

    if use_api:
        result, problem = call_api(api_url, account)
        if problem:
            st.error(problem)
            st.stop()
    else:
        result = score(get_bundle(str(model_path(cfg))), account)

    left, right = st.columns(2)
    left.metric("Probability of default next month", f"{result['probability']:.1%}")
    if result["decision"] == "call":
        right.error("Recommended action: **call** this customer")
    else:
        right.success("Recommended action: **no call** this month")
    st.caption(
        f"'Call' means the probability is at or above {result['threshold']:.0%}, the threshold that gave the lowest "
        f"cost when a missed default is assumed to cost {cost_ratio:g} times an unnecessary call. "
        "This is decision support: an agent makes the final call."
    )

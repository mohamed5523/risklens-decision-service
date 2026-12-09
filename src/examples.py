"""The three example accounts documented in the README and used to compare the API, the container and the demo."""

EXAMPLES = {
    "low_risk": {
        "credit_limit": 200000,
        "status_1": "paid_in_full", "status_2": "paid_in_full", "status_3": "paid_in_full",
        "bill_1": 3000, "bill_2": 2500, "bill_3": 2000,
        "paid_1": 2500, "paid_2": 2000, "paid_3": 1800,
    },
    "medium": {
        "credit_limit": 80000,
        "status_1": "revolving", "status_2": "revolving", "status_3": "revolving",
        "bill_1": 60000, "bill_2": 58000, "bill_3": 55000,
        "paid_1": 2200, "paid_2": 2100, "paid_3": 2000,
    },
    "high_risk": {
        "credit_limit": 50000,
        "status_1": "late_2_months", "status_2": "late_2_months", "status_3": "revolving",
        "bill_1": 48000, "bill_2": 47000, "bill_3": 45000,
        "paid_1": 0, "paid_2": 1500, "paid_3": 1600,
    },
}

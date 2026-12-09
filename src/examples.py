"""The three example accounts documented in the README and used to compare the API, the container and the demo."""

EXAMPLES = {
    "steady_payer": {
        "credit_limit": 300000,
        "status_1": "paid_in_full", "status_2": "paid_in_full", "status_3": "paid_in_full",
        "bill_1": 12000, "bill_2": 9000, "bill_3": 15000,
        "paid_1": 9000, "paid_2": 15000, "paid_3": 8000,
    },
    "near_limit": {
        "credit_limit": 50000,
        "status_1": "revolving", "status_2": "revolving", "status_3": "revolving",
        "bill_1": 45000, "bill_2": 44000, "bill_3": 43000,
        "paid_1": 1700, "paid_2": 1600, "paid_3": 1600,
    },
    "two_months_late": {
        "credit_limit": 50000,
        "status_1": "late_2_months", "status_2": "late_2_months", "status_3": "revolving",
        "bill_1": 48000, "bill_2": 47000, "bill_3": 45000,
        "paid_1": 0, "paid_2": 1500, "paid_3": 1600,
    },
}

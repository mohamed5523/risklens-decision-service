"""Request and response schemas for the RiskLens API.

Numeric limits are the training-split ranges rounded outward to 10,000 ([limits] in config.toml);
tests/test_schemas.py fails if the two drift apart. Status values are the words in src/features.py.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.features import StatusLabel


class AccountRequest(BaseModel):
    """One card account, three most recent months (1 = latest)."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        json_schema_extra={
            "examples": [{
                "credit_limit": 50000,
                "status_1": "late_2_months", "status_2": "late_2_months", "status_3": "revolving",
                "bill_1": 48000, "bill_2": 47000, "bill_3": 45000,
                "paid_1": 0, "paid_2": 1500, "paid_3": 1600,
            }]
        },
    )

    credit_limit: int = Field(ge=10000, le=1000000, description="Credit limit, NT dollars")
    status_1: StatusLabel = Field(description="Repayment status, latest month")
    status_2: StatusLabel = Field(description="Repayment status, one month earlier")
    status_3: StatusLabel = Field(description="Repayment status, two months earlier")
    bill_1: int = Field(ge=-170000, le=970000, description="Statement balance, latest month (negative = in credit)")
    bill_2: int = Field(ge=-70000, le=990000, description="Statement balance, one month earlier")
    bill_3: int = Field(ge=-70000, le=860000, description="Statement balance, two months earlier")
    paid_1: int = Field(ge=0, le=880000, description="Amount paid, latest month")
    paid_2: int = Field(ge=0, le=1220000, description="Amount paid, one month earlier")
    paid_3: int = Field(ge=0, le=900000, description="Amount paid, two months earlier")


class PredictionResponse(BaseModel):
    """Default probability and the recommended action. A person makes the final decision."""

    probability: float = Field(ge=0, le=1, description="Probability of default next month")
    decision: Literal["call", "no call"]
    threshold: float = Field(ge=0, le=1, description="A probability at or above this means 'call'")


class HealthResponse(BaseModel):
    """Service status."""

    status: str
    model: str

"""Request and response contracts for the underwriting API."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class Application(BaseModel):
    """A single loan application. Field names mirror the training schema."""

    application_id: str = Field(default="APP-ADHOC", examples=["APP100042"])

    # applicant
    person_age: int = Field(ge=18, le=100, examples=[34])
    person_income: float = Field(gt=0, description="Annual income in INR", examples=[900000])
    occupation: Literal["Salaried-Govt", "Salaried-Private", "Self-Employed",
                        "Business-Owner", "Freelancer"] = "Salaried-Private"
    employment_length: float = Field(ge=0, le=60, examples=[6.5])
    home_ownership: Literal["Own", "Mortgage", "Rent", "Family"] = "Rent"
    city_tier: int = Field(default=1, ge=1, le=3)
    dependents: int = Field(default=1, ge=0, le=15)

    # loan
    loan_amount: float = Field(gt=0, examples=[650000])
    loan_int_rate: float = Field(default=0.14, gt=0, lt=0.6,
                                 description="Quoted rate as a decimal, e.g. 0.14")
    loan_purpose: Literal["Home Renovation", "Education", "Medical", "Debt Consolidation",
                          "Vehicle", "Business", "Wedding", "Personal"] = "Personal"
    loan_term_months: int = Field(default=36, ge=3, le=120)

    # bureau
    credit_score: int = Field(ge=300, le=900, examples=[742])
    credit_history_years: float = Field(default=5.0, ge=0, le=70)
    prev_defaults: int = Field(default=0, ge=0, le=20)
    late_payments_12m: int = Field(default=0, ge=0, le=60)
    num_existing_loans: int = Field(default=1, ge=0, le=30)
    enquiries_6m: int = Field(default=1, ge=0, le=60)
    monthly_debt: float = Field(default=0.0, ge=0, examples=[12000])
    total_credit_limit: float = Field(default=200000.0, ge=0)
    credit_utilization: float = Field(default=0.3, ge=0, le=2.0)

    @field_validator("loan_int_rate", mode="before")
    @classmethod
    def rate_as_decimal(cls, v: float) -> float:
        """
        Accept both 0.14 and 14.0 as "fourteen percent".

        This has to run in 'before' mode: field constraints (lt=0.6) are checked
        ahead of 'after' validators, so 14.0 would be rejected before it ever
        reached the conversion.
        """
        v = float(v)
        return v / 100.0 if v > 1 else v


class BatchRequest(BaseModel):
    applications: list[Application] = Field(min_length=1, max_length=1000)


class Reason(BaseModel):
    feature: str
    reason: str
    value: str
    impact: float
    direction: str


class PredictResponse(BaseModel):
    application_id: str
    probability_of_default: float
    risk_score: float
    risk_band: str
    model: str
    threshold: float


class RiskScoreResponse(BaseModel):
    application_id: str
    risk_score: float
    risk_band: str
    probability_of_default: float
    band_definition: str


class RecommendResponse(BaseModel):
    application_id: str
    decision: str
    probability_of_default: float
    risk_score: float
    risk_band: str
    requested_amount: float
    recommended_amount: float
    recommended_rate: float
    monthly_emi: float
    expected_profit: float
    expected_loss: float
    breakeven_pd: float
    binding_constraint: str
    policy_flags: list[str]
    key_reasons: list[str]


class ExplainResponse(BaseModel):
    application_id: str
    probability_of_default: float
    decision: str
    base_value: float
    risk_drivers: list[Reason]
    supporting_factors: list[Reason]
    narrative: list[str]


class HealthResponse(BaseModel):
    status: str
    model: str
    model_trained_at: str | None = None
    threshold: float | None = None
    features: int | None = None
    test_auc: float | None = None
    version: str

"""
Phase 5 — Feature engineering.

An underwriter does not think in "person_income = 840000". They think
"this EMI eats 46% of take-home". Every feature here is a ratio or a flag a
credit officer would recognise, which is also what makes the SHAP output
readable later.

Every transform is row-local (no group statistics), so the exact same function
serves the training set and a single live application hitting the API.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.io import Config, load_config

EPS = 1e-9

RAW_DROP = ["application_id"]


def emi(principal, annual_rate, months):
    """Equated monthly instalment for an amortising loan."""
    principal = np.asarray(principal, dtype=float)
    annual_rate = np.asarray(annual_rate, dtype=float)
    months = np.asarray(months, dtype=float)
    r = annual_rate / 12.0
    r = np.where(r <= 0, 1e-6, r)
    factor = np.power(1 + r, months)
    return principal * r * factor / (factor - 1 + EPS)


def build(df: pd.DataFrame, cfg: Config | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    out = df.copy()

    monthly_income = out["person_income"] / 12.0
    out["monthly_income"] = monthly_income

    # ---- affordability -------------------------------------------------
    out["emi"] = emi(out["loan_amount"], out["loan_int_rate"], out["loan_term_months"])
    out["emi_burden"] = out["emi"] / (monthly_income + EPS)
    out["debt_to_income"] = out["monthly_debt"] / (monthly_income + EPS)
    out["total_obligation_ratio"] = (out["monthly_debt"] + out["emi"]) / (monthly_income + EPS)
    out["disposable_income"] = monthly_income - out["monthly_debt"] - out["emi"]
    out["disposable_per_dependent"] = out["disposable_income"] / (out["dependents"] + 1)
    out["loan_to_income"] = out["loan_amount"] / (out["person_income"] + EPS)
    out["total_interest_outgo"] = out["emi"] * out["loan_term_months"] - out["loan_amount"]
    out["interest_to_principal"] = out["total_interest_outgo"] / (out["loan_amount"] + EPS)

    # ---- bureau behaviour ----------------------------------------------
    out["credit_utilization"] = out["credit_utilization"].clip(0, 2)
    out["utilization_stress"] = (out["credit_utilization"] > 0.75).astype(int)
    out["limit_to_income"] = out["total_credit_limit"] / (out["person_income"] + EPS)
    out["headroom"] = (1 - out["credit_utilization"]).clip(0, 1) * out["total_credit_limit"]
    out["delinquency_index"] = (
        2.0 * out["prev_defaults"] + 0.6 * out["late_payments_12m"] + 0.3 * out["enquiries_6m"]
    )
    out["clean_history"] = ((out["prev_defaults"] == 0) & (out["late_payments_12m"] == 0)).astype(int)
    out["loans_per_history_year"] = out["num_existing_loans"] / (out["credit_history_years"] + 1)
    out["score_band"] = pd.cut(
        out["credit_score"], [299, 550, 650, 700, 750, 900],
        labels=["Poor", "Fair", "Good", "Very Good", "Excellent"],
    ).astype(str)

    # ---- stability ------------------------------------------------------
    out["income_stability"] = out["employment_length"] / (out["person_age"] - 18 + EPS)
    out["job_tenure_bucket"] = pd.cut(
        out["employment_length"], [-0.01, 1, 3, 7, 100],
        labels=["<1y", "1-3y", "3-7y", "7y+"],
    ).astype(str)
    out["age_group"] = pd.cut(
        out["person_age"],
        cfg.dotted("features.age_bins", [18, 26, 36, 51, 200]),
        labels=cfg.dotted("features.age_labels", ["18-25", "26-35", "36-50", "50+"]),
        right=False,
    ).astype(str)
    out["career_stage_score"] = np.log1p(out["employment_length"]) * np.log1p(out["person_income"] / 1e5)

    # ---- loan structure --------------------------------------------------
    out["long_tenure_flag"] = (out["loan_term_months"] >= 60).astype(int)
    out["rate_vs_score"] = out["loan_int_rate"] * 1000 / (out["credit_score"] / 100)
    out["is_consolidation"] = (out["loan_purpose"] == "Debt Consolidation").astype(int)
    out["is_secured_purpose"] = out["loan_purpose"].isin(
        ["Home Renovation", "Vehicle", "Education"]).astype(int)

    # ---- composite underwriting heuristic --------------------------------
    # a transparent, non-ML baseline that the model must beat
    out["manual_risk_index"] = (
        3.0 * out["total_obligation_ratio"].clip(0, 2)
        + 1.5 * out["credit_utilization"]
        + 0.8 * out["delinquency_index"]
        - 0.004 * (out["credit_score"] - 650)
        - 0.15 * np.minimum(out["employment_length"], 10)
    )
    return out


def feature_matrix(df: pd.DataFrame, cfg: Config | None = None,
                   target: str = "default") -> tuple[pd.DataFrame, pd.Series | None]:
    """Return (X, y) with engineered features, categoricals one-hot encoded later."""
    built = build(df, cfg)
    y = built[target].astype(int) if target in built.columns else None
    drop = [c for c in RAW_DROP + [target] if c in built.columns]
    X = built.drop(columns=drop)
    return X, y


CATEGORICAL = ["occupation", "home_ownership", "loan_purpose", "age_group",
               "job_tenure_bucket", "score_band"]


def encode(X: pd.DataFrame, columns: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """One-hot encode, then align to a reference column list if given."""
    cats = [c for c in CATEGORICAL if c in X.columns]
    enc = pd.get_dummies(X, columns=cats, drop_first=False, dtype=np.float64)
    enc = enc.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if columns is not None:
        enc = enc.reindex(columns=columns, fill_value=0.0)
    return enc.astype(np.float64), list(enc.columns)

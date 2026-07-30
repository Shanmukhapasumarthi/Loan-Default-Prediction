"""
Phases 12 & 13 — Risk score, credit limit and the decision engine.

The model produces a probability. This module turns it into something a branch
manager can act on and an auditor can challenge:

    probability -> score (0-100) -> band -> action -> limit -> price

Policy knock-outs run *first*. If an applicant fails a hard rule the model's
opinion is irrelevant, and saying so explicitly keeps the system defensible.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

import numpy as np
import pandas as pd

from src.business.economics import Economics, RiskPricer
from src.features.build_features import emi
from src.utils.io import Config, load_config


# ----------------------------------------------------------------------
# Phase 12 — risk score
# ----------------------------------------------------------------------
def risk_score(pd_hat, cfg: Config | None = None) -> np.ndarray:
    """
    Map probability of default to a 0-100 score where higher is safer.

    'linear'  : 100 * (1 - PD). Transparent, matches the brief's mapping.
    'logodds' : classic scorecard scaling (points to double the odds), which
                spreads the crowded low-risk region out and is what a bureau
                actually ships.
    """
    cfg = cfg or load_config()
    pd_hat = np.clip(np.asarray(pd_hat, dtype=float), 1e-6, 1 - 1e-6)
    method = cfg.dotted("risk_score.method", "linear")

    if method == "logodds":
        base_score = cfg.dotted("risk_score.logodds_base_score", 600)
        pdo = cfg.dotted("risk_score.logodds_pdo", 40)
        base_odds = cfg.dotted("risk_score.logodds_base_odds", 20)
        factor = pdo / np.log(2)
        offset = base_score - factor * np.log(base_odds)
        odds_good = (1 - pd_hat) / pd_hat
        raw = offset + factor * np.log(odds_good)
        scaled = (raw - 300) / (900 - 300) * 100      # normalise to 0-100
        return np.clip(scaled, 0, 100).round(1)

    return np.clip(100.0 * (1.0 - pd_hat), 0, 100).round(1)


def risk_band(score, cfg: Config | None = None) -> np.ndarray:
    cfg = cfg or load_config()
    bands = cfg.dotted("risk_score.bands", [])
    score = np.asarray(score, dtype=float)
    out = np.full(score.shape, "Very High", dtype=object)
    for band in bands:
        mask = (score >= band["min"]) & (score <= band["max"])
        out[mask] = band["name"]
    return out


def band_action(band: str, cfg: Config | None = None) -> str:
    cfg = cfg or load_config()
    for b in cfg.dotted("risk_score.bands", []):
        if b["name"] == band:
            return b.get("action", "reject")
    return "reject"


# ----------------------------------------------------------------------
# Phase 13 — credit limit
# ----------------------------------------------------------------------
def max_affordable_principal(monthly_income, monthly_debt, rate, term_months,
                             foir_cap: float = 0.5) -> np.ndarray:
    """
    Invert the EMI formula: given the income left under the FOIR ceiling, how
    much principal can this applicant actually service?
    """
    monthly_income = np.asarray(monthly_income, dtype=float)
    monthly_debt = np.asarray(monthly_debt, dtype=float)
    rate = np.asarray(rate, dtype=float)
    term = np.asarray(term_months, dtype=float)

    emi_headroom = np.maximum(foir_cap * monthly_income - monthly_debt, 0.0)
    r = np.maximum(rate / 12.0, 1e-6)
    factor = np.power(1 + r, term)
    return emi_headroom * (factor - 1) / (r * factor)


def recommend_limit(requested, band, monthly_income, monthly_debt, rate, term_months,
                    cfg: Config | None = None) -> dict[str, np.ndarray]:
    """
    Three constraints, tightest wins:
      1. risk appetite   — band multiplier on the requested amount
      2. affordability   — FOIR ceiling on total obligations
      3. policy          — absolute exposure caps
    Reporting which one bound the decision is what makes the answer explainable.
    """
    cfg = cfg or load_config()
    cl = cfg.get("credit_limit", {})
    multipliers = cl.get("band_multipliers", {})
    foir = cl.get("foir_cap", 0.5)
    hard_max = cl.get("absolute_max", 2_500_000)
    hard_min = cl.get("absolute_min", 50_000)
    round_to = cl.get("round_to", 5000)

    requested = np.asarray(requested, dtype=float)
    band_arr = np.asarray(band, dtype=object)
    mult = np.array([multipliers.get(str(b), 0.0) for b in band_arr], dtype=float)

    risk_cap = requested * mult
    afford_cap = max_affordable_principal(monthly_income, monthly_debt, rate, term_months, foir)
    policy_cap = np.full(requested.shape, float(hard_max))

    stacked = np.vstack([risk_cap, afford_cap, policy_cap])
    limit = stacked.min(axis=0)
    binding = np.array(["risk_appetite", "affordability", "policy_cap"], dtype=object)[
        stacked.argmin(axis=0)]

    limit = np.floor(limit / round_to) * round_to
    # a limit too small to be worth booking is a rejection, stated honestly
    too_small = limit < hard_min
    limit = np.where(too_small, 0.0, limit)
    binding = np.where(too_small, "below_minimum_ticket", binding)

    return {
        "limit": limit,
        "binding_constraint": binding,
        "risk_cap": risk_cap,
        "affordability_cap": afford_cap,
        "utilisation_of_request": np.where(requested > 0, limit / requested, 0.0),
    }


# ----------------------------------------------------------------------
# Policy knock-outs
# ----------------------------------------------------------------------
def policy_checks(row: pd.Series | dict, cfg: Config | None = None) -> list[str]:
    cfg = cfg or load_config()
    p = cfg.get("policy", {})
    fails: list[str] = []
    get = row.get if isinstance(row, dict) else row.get

    age = get("person_age", None)
    if age is not None and not (p.get("min_age", 21) <= age <= p.get("max_age", 70)):
        fails.append(f"Age {int(age)} outside policy range "
                     f"{p.get('min_age', 21)}-{p.get('max_age', 70)}")
    income = get("person_income", None)
    if income is not None and income < p.get("min_annual_income", 120000):
        fails.append(f"Annual income below policy floor of "
                     f"₹{p.get('min_annual_income', 120000):,.0f}")
    prev = get("prev_defaults", None)
    if prev is not None and prev > p.get("max_prev_defaults", 2):
        fails.append(f"{int(prev)} prior defaults on bureau record")
    score = get("credit_score", None)
    if score is not None and score < p.get("min_credit_score", 500):
        fails.append(f"Bureau score {int(score)} below policy minimum "
                     f"{p.get('min_credit_score', 500)}")
    return fails


# ----------------------------------------------------------------------
# Decision engine
# ----------------------------------------------------------------------
@dataclass
class Decision:
    application_id: str
    probability_of_default: float
    risk_score: float
    risk_band: str
    decision: str
    requested_amount: float
    recommended_amount: float
    recommended_rate: float
    monthly_emi: float
    expected_profit: float
    expected_loss: float
    breakeven_pd: float
    binding_constraint: str
    policy_flags: list[str] = field(default_factory=list)
    reasons: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class DecisionEngine:
    """Turns (application, PD) into a full underwriting recommendation."""

    def __init__(self, threshold: float, cfg: Config | None = None):
        self.cfg = cfg or load_config()
        self.threshold = float(threshold)
        self.econ = Economics.from_config(self.cfg)
        self.pricer = RiskPricer(self.cfg)

    def decide(self, df: pd.DataFrame, pd_hat: np.ndarray) -> pd.DataFrame:
        df = df.reset_index(drop=True).copy()
        pd_hat = np.asarray(pd_hat, dtype=float)

        score = risk_score(pd_hat, self.cfg)
        band = risk_band(score, self.cfg)
        actions = np.array([band_action(b, self.cfg) for b in band], dtype=object)

        monthly_income = df["person_income"] / 12.0
        rate = self.pricer.rate(pd_hat, df["loan_term_months"])

        limits = recommend_limit(df["loan_amount"], band, monthly_income,
                                 df["monthly_debt"], rate, df["loan_term_months"], self.cfg)
        amount = limits["limit"]

        instalment = np.where(amount > 0, emi(amount, rate, df["loan_term_months"]), 0.0)
        exp_profit = np.where(amount > 0,
                              self.econ.expected_profit(pd_hat, amount, rate, df["loan_term_months"]),
                              0.0)
        cf = self.econ.loan_cashflows(np.maximum(amount, 1.0), rate, df["loan_term_months"])
        exp_loss = np.where(amount > 0, pd_hat * cf["ead"] * self.econ.lgd, 0.0)
        breakeven = self.econ.breakeven_pd(np.maximum(amount, 1.0), rate, df["loan_term_months"])

        # policy knock-outs override everything
        flags = [policy_checks(df.iloc[i], self.cfg) for i in range(len(df))]

        decision = np.where(pd_hat <= self.threshold, "APPROVE", "REJECT")
        decision = np.where(actions == "approve_reduced",
                            np.where(decision == "APPROVE", "APPROVE_REDUCED", decision), decision)
        decision = np.where(actions == "approve_restricted",
                            np.where(decision == "APPROVE", "APPROVE_RESTRICTED", decision), decision)
        decision = np.where(actions == "reject", "REJECT", decision)
        decision = np.where(amount <= 0, "REJECT", decision)
        decision = np.where(exp_profit <= 0, "REJECT", decision)
        decision = np.array([("REJECT" if flags[i] else decision[i]) for i in range(len(df))],
                            dtype=object)

        out = pd.DataFrame({
            "application_id": df.get("application_id", pd.Series(range(len(df))).astype(str)),
            "probability_of_default": pd_hat.round(4),
            "risk_score": score,
            "risk_band": band,
            "decision": decision,
            "requested_amount": df["loan_amount"].values,
            "recommended_amount": np.where(decision == "REJECT", 0.0, amount),
            "recommended_rate": np.round(rate, 4),
            "monthly_emi": np.where(decision == "REJECT", 0.0, instalment).round(0),
            "expected_profit": np.where(decision == "REJECT", 0.0, exp_profit).round(0),
            "expected_loss": exp_loss.round(0),
            "breakeven_pd": np.round(breakeven, 4),
            "binding_constraint": np.where(decision == "REJECT", "n/a", limits["binding_constraint"]),
            "policy_flags": [" | ".join(f) if f else "" for f in flags],
        })
        return out

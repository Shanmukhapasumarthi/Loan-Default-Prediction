"""
Phase 14 — Unit economics.

A classifier says "this one defaults". A lender needs to know what that costs
and what the alternative earns. Everything downstream — the threshold, the
limit, the price — is derived from the four quantities modelled here:

    PD   probability of default          (from the model)
    EAD  exposure at default             (principal still outstanding)
    LGD  loss given default              (1 - recovery)
    NIM  net interest margin if it pays  (interest - funding - opex)

Sign convention: profit is positive, loss is negative, all in INR.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.features.build_features import emi
from src.utils.io import Config, load_config

# A defaulting borrower does not stop paying on day one. These shape the
# default path and are the two assumptions most worth stress-testing.
DEFAULT_TIMING = 0.40      # fraction of the term completed before default
INTEREST_EARNED_AT_DEFAULT = 0.30  # share of scheduled interest actually collected
PRINCIPAL_REPAID_AT_DEFAULT = 0.22  # share of principal recovered through EMIs
AVG_LIFE_FACTOR = 0.55     # declining balance => average outstanding ~55% of original


@dataclass
class Economics:
    cost_of_funds: float = 0.078
    opex_per_loan: float = 8000.0
    recovery_rate: float = 0.25
    prepayment_rate: float = 0.12

    @property
    def lgd(self) -> float:
        return 1.0 - self.recovery_rate

    @classmethod
    def from_config(cls, cfg: Config | None = None) -> "Economics":
        cfg = cfg or load_config()
        e = cfg.get("economics", {})
        return cls(
            cost_of_funds=e.get("cost_of_funds_annual", 0.078),
            opex_per_loan=e.get("operating_cost_per_loan", 8000.0),
            recovery_rate=e.get("collection_recovery_rate", 0.25),
            prepayment_rate=e.get("prepayment_rate", 0.12),
        )

    # ------------------------------------------------------------------
    def loan_cashflows(self, amount, rate, term_months) -> dict[str, np.ndarray]:
        """Deterministic cashflows for the good path and the default path."""
        amount = np.asarray(amount, dtype=float)
        rate = np.asarray(rate, dtype=float)
        term = np.asarray(term_months, dtype=float)

        instalment = emi(amount, rate, term)
        gross_interest = instalment * term - amount
        years = term / 12.0

        # prepayment truncates the tail of the interest stream
        interest_after_prepay = gross_interest * (1 - self.prepayment_rate * 0.45)
        funding_cost = amount * self.cost_of_funds * years * AVG_LIFE_FACTOR

        profit_if_repaid = interest_after_prepay - funding_cost - self.opex_per_loan

        # default path
        interest_collected = gross_interest * INTEREST_EARNED_AT_DEFAULT
        ead = amount * (1 - PRINCIPAL_REPAID_AT_DEFAULT)
        credit_loss = ead * self.lgd
        funding_cost_partial = funding_cost * DEFAULT_TIMING
        loss_if_default = -(credit_loss - interest_collected + funding_cost_partial
                            + self.opex_per_loan)

        return {
            "emi": instalment,
            "gross_interest": gross_interest,
            "funding_cost": funding_cost,
            "ead": ead,
            "profit_if_repaid": profit_if_repaid,
            "profit_if_default": loss_if_default,   # negative
        }

    def expected_profit(self, pd_hat, amount, rate, term_months) -> np.ndarray:
        """E[profit] of writing this loan, before any approval decision."""
        pd_hat = np.clip(np.asarray(pd_hat, dtype=float), 0.0, 1.0)
        cf = self.loan_cashflows(amount, rate, term_months)
        return (1 - pd_hat) * cf["profit_if_repaid"] + pd_hat * cf["profit_if_default"]

    def realised_profit(self, y_true, amount, rate, term_months) -> np.ndarray:
        """Backtest profit using what actually happened. Used for honest scoring."""
        y = np.asarray(y_true, dtype=float)
        cf = self.loan_cashflows(amount, rate, term_months)
        return np.where(y == 1, cf["profit_if_default"], cf["profit_if_repaid"])

    def breakeven_pd(self, amount, rate, term_months) -> np.ndarray:
        """PD at which expected profit hits zero — the actuarially fair cutoff."""
        cf = self.loan_cashflows(amount, rate, term_months)
        good, bad = cf["profit_if_repaid"], cf["profit_if_default"]
        denom = good - bad
        return np.clip(np.where(denom > 0, good / denom, 0.0), 0.0, 1.0)


class RiskPricer:
    """Phase 14b — price the loan for the risk it carries."""

    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or load_config()
        p = self.cfg.get("pricing", {})
        self.base_rate = p.get("base_rate", 0.115)
        self.max_rate = p.get("max_rate", 0.24)
        self.multiplier = p.get("risk_premium_multiplier", 1.15)
        self.rounding = p.get("rate_rounding", 0.001)
        self.econ = Economics.from_config(self.cfg)

    def rate(self, pd_hat, term_months) -> np.ndarray:
        """base + annualised expected loss * cushion, clipped to policy ceiling."""
        pd_hat = np.clip(np.asarray(pd_hat, dtype=float), 0.0, 0.999)
        years = np.maximum(np.asarray(term_months, dtype=float) / 12.0, 0.5)
        annual_expected_loss = (pd_hat * self.econ.lgd) / (years * AVG_LIFE_FACTOR)
        raw = self.base_rate + self.multiplier * annual_expected_loss
        capped = np.clip(raw, self.base_rate, self.max_rate)
        return np.round(capped / self.rounding) * self.rounding


def portfolio_summary(pd_hat, y_true, approved, amount, rate, term_months,
                      econ: Economics) -> dict[str, float]:
    """Backtest a decision rule over a portfolio."""
    approved = np.asarray(approved).astype(bool)
    y_true = np.asarray(y_true)
    realised = econ.realised_profit(y_true, amount, rate, term_months)
    booked = realised[approved]
    n = len(approved)
    n_app = int(approved.sum())
    good_rejected = int(((~approved) & (y_true == 0)).sum())
    return {
        "applications": n,
        "approved": n_app,
        "approval_rate": n_app / n if n else 0.0,
        "portfolio_default_rate": float(y_true[approved].mean()) if n_app else 0.0,
        "total_profit": float(booked.sum()),
        "profit_per_application": float(booked.sum() / n) if n else 0.0,
        "profit_per_approved": float(booked.mean()) if n_app else 0.0,
        "disbursed": float(np.asarray(amount)[approved].sum()),
        "credit_loss": float(-booked[booked < 0].sum()),
        "good_customers_rejected": good_rejected,
        "false_rejection_rate": good_rejected / max(int((y_true == 0).sum()), 1),
        "mean_pd_approved": float(np.asarray(pd_hat)[approved].mean()) if n_app else 0.0,
    }


def attach_economics(df: pd.DataFrame, pd_hat: np.ndarray,
                     cfg: Config | None = None) -> pd.DataFrame:
    """Convenience: append EMI / expected profit / breakeven columns to a frame."""
    econ = Economics.from_config(cfg)
    out = df.copy()
    out["pd_hat"] = pd_hat
    cf = econ.loan_cashflows(out["loan_amount"], out["loan_int_rate"], out["loan_term_months"])
    out["emi"] = cf["emi"]
    out["profit_if_repaid"] = cf["profit_if_repaid"]
    out["profit_if_default"] = cf["profit_if_default"]
    out["expected_profit"] = econ.expected_profit(
        pd_hat, out["loan_amount"], out["loan_int_rate"], out["loan_term_months"])
    out["breakeven_pd"] = econ.breakeven_pd(
        out["loan_amount"], out["loan_int_rate"], out["loan_term_months"])
    return out

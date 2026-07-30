"""
Phase 10 — Threshold optimisation.

0.50 is an artefact of textbooks, not of banking. The cutoff that maximises
accuracy is almost never the cutoff that maximises money, because the two
errors have wildly asymmetric costs: rejecting a good customer forfeits a few
tens of thousands of rupees of margin, while approving a bad one destroys
several lakh of principal.

This module sweeps every candidate cutoff and reports the profit curve, so the
choice becomes a business decision with evidence behind it.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from src.business.economics import Economics, portfolio_summary


@dataclass
class ThresholdResult:
    threshold: float
    total_profit: float
    profit_per_application: float
    approval_rate: float
    portfolio_default_rate: float
    good_customers_rejected: int
    credit_loss: float

    def to_dict(self) -> dict:
        return asdict(self)


def profit_curve(pd_hat: np.ndarray, y_true: np.ndarray, amount, rate, term_months,
                 econ: Economics, grid: np.ndarray | None = None) -> pd.DataFrame:
    """Realised portfolio profit at every candidate cutoff (approve if PD <= t)."""
    grid = np.arange(0.01, 0.96, 0.01) if grid is None else np.asarray(grid)
    rows = []
    for t in grid:
        approved = pd_hat <= t
        s = portfolio_summary(pd_hat, y_true, approved, amount, rate, term_months, econ)
        rows.append({
            "threshold": round(float(t), 4),
            "total_profit": s["total_profit"],
            "profit_per_application": s["profit_per_application"],
            "approval_rate": s["approval_rate"],
            "portfolio_default_rate": s["portfolio_default_rate"],
            "good_customers_rejected": s["good_customers_rejected"],
            "credit_loss": s["credit_loss"],
            "disbursed": s["disbursed"],
        })
    return pd.DataFrame(rows)


def optimise(pd_hat: np.ndarray, y_true: np.ndarray, amount, rate, term_months,
             econ: Economics, grid: np.ndarray | None = None,
             min_approval_rate: float | None = None) -> tuple[ThresholdResult, pd.DataFrame]:
    """
    Pick the profit-maximising cutoff, optionally subject to a growth constraint
    (regulators and sales chiefs both dislike a book that stops growing).
    """
    curve = profit_curve(pd_hat, y_true, amount, rate, term_months, econ, grid)
    eligible = curve
    if min_approval_rate is not None:
        constrained = curve[curve["approval_rate"] >= min_approval_rate]
        if not constrained.empty:
            eligible = constrained
    best = eligible.loc[eligible["total_profit"].idxmax()]
    result = ThresholdResult(
        threshold=float(best["threshold"]),
        total_profit=float(best["total_profit"]),
        profit_per_application=float(best["profit_per_application"]),
        approval_rate=float(best["approval_rate"]),
        portfolio_default_rate=float(best["portfolio_default_rate"]),
        good_customers_rejected=int(best["good_customers_rejected"]),
        credit_loss=float(best["credit_loss"]),
    )
    return result, curve


def compare_to_naive(curve: pd.DataFrame, best: ThresholdResult,
                     naive: float = 0.50) -> dict[str, float]:
    """How much money the default 0.50 cutoff would have left on the table."""
    row = curve.iloc[(curve["threshold"] - naive).abs().argmin()]
    uplift = best.total_profit - float(row["total_profit"])
    return {
        "naive_threshold": float(row["threshold"]),
        "naive_profit": float(row["total_profit"]),
        "optimised_threshold": best.threshold,
        "optimised_profit": best.total_profit,
        "uplift": uplift,
        "uplift_pct": (uplift / abs(row["total_profit"]) * 100) if row["total_profit"] else 0.0,
        "extra_approvals_pct": (best.approval_rate - float(row["approval_rate"])) * 100,
    }


def baseline_comparison(pd_hat: np.ndarray, y_true: np.ndarray, amount, rate, term_months,
                        econ: Economics, best_threshold: float) -> pd.DataFrame:
    """
    Put the optimised cutoff next to the policies it is competing with:

      approve_all        no model at all — the growth-at-any-cost strategy
      naive_0.50         the textbook cutoff
      max_f1             the cutoff a pure ML workflow would pick
      max_accuracy       the cutoff an accuracy-obsessed workflow would pick
      breakeven_pd       approve while E[profit] > 0 for that specific loan
      profit_optimised   this system

    Reporting all six is what turns "we tuned a threshold" into an argument.
    """
    from sklearn.metrics import accuracy_score, f1_score

    grid = np.arange(0.02, 0.98, 0.01)
    f1s = [f1_score(y_true, (pd_hat > t).astype(int), zero_division=0) for t in grid]
    accs = [accuracy_score(y_true, (pd_hat > t).astype(int)) for t in grid]

    policies = {
        "approve_all": np.ones_like(pd_hat, dtype=bool),
        "naive_0.50": pd_hat <= 0.50,
        "max_f1": pd_hat <= grid[int(np.argmax(f1s))],
        "max_accuracy": pd_hat <= grid[int(np.argmax(accs))],
        "breakeven_pd": expected_value_threshold(pd_hat, amount, rate, term_months, econ),
        "profit_optimised": pd_hat <= best_threshold,
    }

    rows = []
    for name, approved in policies.items():
        s = portfolio_summary(pd_hat, y_true, approved, amount, rate, term_months, econ)
        rows.append({
            "policy": name,
            "approval_rate": round(s["approval_rate"], 4),
            "book_default_rate": round(s["portfolio_default_rate"], 4),
            "total_profit": round(s["total_profit"]),
            "profit_per_application": round(s["profit_per_application"]),
            "good_customers_rejected": s["good_customers_rejected"],
        })
    out = pd.DataFrame(rows)
    anchor = out.loc[out["policy"] == "approve_all", "total_profit"].iloc[0]
    out["vs_no_model"] = (out["total_profit"] - anchor).round(0)
    return out.sort_values("total_profit", ascending=False).reset_index(drop=True)


def expected_value_threshold(pd_hat: np.ndarray, amount, rate, term_months,
                             econ: Economics) -> np.ndarray:
    """
    Per-application alternative to a single global cutoff: approve whenever this
    specific loan's expected profit is positive. Loan size and tenor then move
    the bar automatically — a large, long loan needs a cleaner file.
    """
    return econ.expected_profit(pd_hat, amount, rate, term_months) > 0

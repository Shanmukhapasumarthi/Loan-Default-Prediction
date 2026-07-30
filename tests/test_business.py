"""
The money math is the part where a silent bug is expensive, so it gets the
most tests. Properties are asserted rather than exact figures, so the suite
survives a change to the assumptions in config.yaml.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.business.decision import (DecisionEngine, max_affordable_principal, policy_checks,
                                   recommend_limit, risk_band, risk_score)
from src.business.economics import Economics, RiskPricer
from src.business.threshold import optimise, profit_curve
from src.features.build_features import emi
from src.utils.io import load_config


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def econ(cfg):
    return Economics.from_config(cfg)


# ---------------------------------------------------------------- EMI
def test_emi_repays_principal_and_interest():
    principal, rate, months = 500_000.0, 0.12, 36
    instalment = float(emi(principal, rate, months))
    assert instalment * months > principal            # interest is charged
    assert instalment * months < principal * 2        # but not absurdly

    # zero-ish rate: total paid should approach the principal
    near_zero = float(emi(principal, 1e-5, months)) * months
    assert near_zero == pytest.approx(principal, rel=0.01)


def test_emi_falls_as_tenure_lengthens():
    short = float(emi(500_000, 0.14, 12))
    long = float(emi(500_000, 0.14, 60))
    assert long < short


# ---------------------------------------------------------------- economics
def test_repaid_loan_is_profitable_and_default_is_a_loss(econ):
    cf = econ.loan_cashflows(np.array([500_000.0]), np.array([0.15]), np.array([36.0]))
    assert cf["profit_if_repaid"][0] > 0
    assert cf["profit_if_default"][0] < 0
    assert abs(cf["profit_if_default"][0]) > cf["profit_if_repaid"][0], \
        "a default must cost more than a good loan earns, or no cutoff would ever bind"


def test_expected_profit_decreases_monotonically_with_pd(econ):
    pds = np.linspace(0.01, 0.9, 20)
    amount = np.full(20, 400_000.0)
    rate = np.full(20, 0.15)
    term = np.full(20, 36.0)
    ep = econ.expected_profit(pds, amount, rate, term)
    assert np.all(np.diff(ep) < 0)


def test_expected_profit_is_zero_at_breakeven_pd(econ):
    amount, rate, term = np.array([650_000.0]), np.array([0.16]), np.array([48.0])
    be = econ.breakeven_pd(amount, rate, term)
    assert 0 < be[0] < 1
    assert econ.expected_profit(be, amount, rate, term)[0] == pytest.approx(0.0, abs=1.0)


def test_realised_profit_matches_the_two_paths(econ):
    amount, rate, term = np.array([300_000.0] * 2), np.array([0.14] * 2), np.array([24.0] * 2)
    cf = econ.loan_cashflows(amount, rate, term)
    realised = econ.realised_profit(np.array([0, 1]), amount, rate, term)
    assert realised[0] == pytest.approx(cf["profit_if_repaid"][0])
    assert realised[1] == pytest.approx(cf["profit_if_default"][1])


def test_lgd_is_the_complement_of_recovery():
    assert Economics(recovery_rate=0.3).lgd == pytest.approx(0.7)


# ---------------------------------------------------------------- pricing
def test_riskier_applicants_are_priced_higher(cfg):
    pricer = RiskPricer(cfg)
    rates = pricer.rate(np.array([0.01, 0.10, 0.30]), np.array([36.0] * 3))
    assert rates[0] < rates[1] < rates[2]
    assert rates.min() >= pricer.base_rate - 1e-9
    assert rates.max() <= pricer.max_rate + 1e-9


def test_pricing_respects_the_regulatory_ceiling(cfg):
    pricer = RiskPricer(cfg)
    assert pricer.rate(np.array([0.99]), np.array([12.0]))[0] <= pricer.max_rate + 1e-9


# ---------------------------------------------------------------- risk score
def test_score_is_inverse_to_probability(cfg):
    scores = risk_score(np.array([0.05, 0.20, 0.45, 0.70]), cfg)
    assert list(scores) == sorted(scores, reverse=True)
    assert 0 <= scores.min() and scores.max() <= 100


def test_linear_scoring_matches_the_specified_mapping(cfg):
    cfg = dict(cfg)
    scores = risk_score(np.array([0.05, 0.20, 0.45, 0.70]), load_config())
    np.testing.assert_allclose(scores, [95, 80, 55, 30], atol=0.1)


def test_bands_partition_the_score_range(cfg):
    bands = risk_band(np.array([95.0, 70.0, 50.0, 20.0]), cfg)
    assert list(bands) == ["Low", "Medium", "High", "Very High"]


# ---------------------------------------------------------------- limits
def test_affordability_cap_shrinks_as_existing_debt_grows():
    high = max_affordable_principal(100_000, 0, 0.14, 36, 0.5)
    low = max_affordable_principal(100_000, 40_000, 0.14, 36, 0.5)
    assert low < high


def test_no_headroom_means_no_loan():
    assert max_affordable_principal(50_000, 40_000, 0.14, 36, 0.5) == 0.0


def test_limit_never_exceeds_the_requested_amount(cfg):
    out = recommend_limit(np.array([500_000.0]), np.array(["Low"]), np.array([200_000.0]),
                          np.array([0.0]), np.array([0.13]), np.array([36.0]), cfg)
    assert out["limit"][0] <= 500_000.0


def test_worse_bands_receive_smaller_limits(cfg):
    args = (np.array([400_000.0] * 4), np.array(["Low", "Medium", "High", "Very High"]),
            np.array([300_000.0] * 4), np.array([0.0] * 4),
            np.array([0.13] * 4), np.array([36.0] * 4))
    limits = recommend_limit(*args, cfg)["limit"]
    assert limits[0] >= limits[1] >= limits[2] >= limits[3]
    assert limits[3] == 0.0


def test_binding_constraint_is_reported(cfg):
    out = recommend_limit(np.array([2_000_000.0]), np.array(["Low"]), np.array([40_000.0]),
                          np.array([5_000.0]), np.array([0.13]), np.array([36.0]), cfg)
    assert out["binding_constraint"][0] in {"affordability", "below_minimum_ticket"}


# ---------------------------------------------------------------- policy
def test_policy_knockouts_fire(cfg):
    fails = policy_checks({"person_age": 19, "person_income": 90_000,
                           "prev_defaults": 4, "credit_score": 480}, cfg)
    assert len(fails) == 4


def test_clean_applicant_passes_policy(cfg):
    assert policy_checks({"person_age": 35, "person_income": 900_000,
                          "prev_defaults": 0, "credit_score": 760}, cfg) == []


# ---------------------------------------------------------------- threshold
def test_profit_curve_approval_rate_rises_with_threshold(econ):
    rng = np.random.default_rng(0)
    n = 500
    pd_hat = rng.beta(2, 8, n)
    y = rng.binomial(1, pd_hat)
    frame = pd.DataFrame({"loan_amount": np.full(n, 400_000.0),
                          "loan_int_rate": np.full(n, 0.15),
                          "loan_term_months": np.full(n, 36.0)})
    curve = profit_curve(pd_hat, y, frame["loan_amount"], frame["loan_int_rate"],
                         frame["loan_term_months"], econ)
    assert curve["approval_rate"].is_monotonic_increasing


def test_optimised_threshold_beats_approving_everyone(econ):
    rng = np.random.default_rng(1)
    n = 2000
    pd_hat = rng.beta(2, 8, n)
    y = rng.binomial(1, np.clip(pd_hat * 2.2, 0, 1))   # a genuinely risky pool
    amount = np.full(n, 500_000.0)
    rate = np.full(n, 0.15)
    term = np.full(n, 36.0)
    best, curve = optimise(pd_hat, y, amount, rate, term, econ)
    approve_all = econ.realised_profit(y, amount, rate, term).sum()
    assert best.total_profit >= approve_all
    assert 0 < best.threshold < 1


# ---------------------------------------------------------------- engine
def _application(**overrides) -> pd.DataFrame:
    base = {"application_id": "APP1", "person_age": 34, "person_income": 900_000.0,
            "occupation": "Salaried-Private", "employment_length": 6.0,
            "home_ownership": "Rent", "city_tier": 1, "dependents": 1,
            "loan_amount": 650_000.0, "loan_int_rate": 0.14, "loan_purpose": "Personal",
            "loan_term_months": 36, "credit_score": 742, "credit_history_years": 7.0,
            "prev_defaults": 0, "late_payments_12m": 0, "num_existing_loans": 1,
            "enquiries_6m": 1, "monthly_debt": 12_000.0, "total_credit_limit": 300_000.0,
            "credit_utilization": 0.28}
    base.update(overrides)
    return pd.DataFrame([base])


def test_engine_approves_a_clean_low_risk_file(cfg):
    engine = DecisionEngine(0.25, cfg)
    out = engine.decide(_application(), np.array([0.04]))
    assert out.iloc[0]["decision"].startswith("APPROVE")
    assert out.iloc[0]["recommended_amount"] > 0
    assert out.iloc[0]["expected_profit"] > 0


def test_engine_rejects_above_the_cutoff(cfg):
    engine = DecisionEngine(0.25, cfg)
    out = engine.decide(_application(), np.array([0.85]))
    assert out.iloc[0]["decision"] == "REJECT"
    assert out.iloc[0]["recommended_amount"] == 0


def test_policy_knockout_overrides_a_good_score(cfg):
    engine = DecisionEngine(0.25, cfg)
    out = engine.decide(_application(prev_defaults=5), np.array([0.02]))
    assert out.iloc[0]["decision"] == "REJECT"
    assert "prior defaults" in out.iloc[0]["policy_flags"]


def test_engine_never_books_a_loss_making_loan(cfg):
    engine = DecisionEngine(0.99, cfg)          # cutoff deliberately disabled
    out = engine.decide(_application(), np.array([0.80]))
    assert out.iloc[0]["decision"] == "REJECT", "expected-profit guard must still bind"

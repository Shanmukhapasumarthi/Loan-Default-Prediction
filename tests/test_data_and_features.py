"""Data contract tests: the pipeline is only as good as what enters it."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.clean import VALID_RANGES, DataCleaner
from src.data.make_dataset import generate
from src.features.build_features import build, encode, feature_matrix
from src.utils.io import load_config


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def sample(cfg):
    return generate(cfg, n=2000, seed=7)


def test_generated_data_has_the_expected_schema(sample):
    required = {"person_age", "person_income", "loan_amount", "credit_score",
                "prev_defaults", "monthly_debt", "default"}
    assert required <= set(sample.columns)
    assert len(sample) == 2000


def test_default_rate_is_realistically_imbalanced(sample):
    rate = sample["default"].mean()
    assert 0.03 < rate < 0.30, f"default rate {rate:.2%} is outside a plausible range"


def test_risk_signal_is_present_and_correctly_signed(sample):
    """Worse bureau scores and heavier debt must default more, or nothing downstream works."""
    by_score = sample.groupby(pd.cut(sample["credit_score"], [300, 600, 700, 900]),
                              observed=True)["default"].mean()
    assert by_score.iloc[0] > by_score.iloc[-1]
    assert sample.loc[sample.prev_defaults > 0, "default"].mean() > \
        sample.loc[sample.prev_defaults == 0, "default"].mean()


def test_generation_is_reproducible(cfg):
    a = generate(cfg, n=500, seed=3)
    b = generate(cfg, n=500, seed=3)
    pd.testing.assert_frame_equal(a, b)


# ---------------------------------------------------------------- cleaning
def test_cleaner_voids_impossible_values(cfg, sample):
    dirty = sample.copy()
    dirty.loc[dirty.index[:5], "person_age"] = 140
    dirty.loc[dirty.index[5:10], "person_income"] = -50_000
    dirty.loc[dirty.index[10:15], "credit_score"] = 1200

    cleaner = DataCleaner(cfg)
    cleaned = cleaner.fit_transform(dirty)

    for col, (lo, hi) in VALID_RANGES.items():
        if col in cleaned.columns:
            assert cleaned[col].between(lo, hi).all(), f"{col} escaped validation"


def test_cleaner_removes_duplicates(cfg, sample):
    dirty = pd.concat([sample, sample.head(50)], ignore_index=True)
    cleaner = DataCleaner(cfg)
    cleaned = cleaner.fit_transform(dirty)
    assert cleaner.report.duplicates_removed >= 50
    assert len(cleaned) < len(dirty)


def test_cleaner_leaves_no_missing_values(cfg, sample):
    dirty = sample.copy()
    dirty.loc[dirty.index[:200], "person_income"] = np.nan
    dirty.loc[dirty.index[:100], "occupation"] = np.nan
    cleaned = DataCleaner(cfg).fit_transform(dirty)
    assert cleaned.isna().sum().sum() == 0


def test_cleaner_does_not_leak_test_statistics(cfg, sample):
    """Imputation values must come from train only."""
    train, test = sample.iloc[:1500].copy(), sample.iloc[1500:].copy()
    cleaner = DataCleaner(cfg).fit(train)
    fill = cleaner.numeric_fill_["person_income"]
    test.loc[test.index[:20], "person_income"] = np.nan
    cleaned = cleaner.transform(test)
    assert cleaned["person_income"].iloc[:20].eq(fill).all()


def test_employment_length_cannot_exceed_a_working_lifetime(cfg, sample):
    dirty = sample.copy()
    dirty.loc[dirty.index[:10], "person_age"] = 25
    dirty.loc[dirty.index[:10], "employment_length"] = 30
    cleaned = DataCleaner(cfg).fit_transform(dirty)
    assert (cleaned["employment_length"] <= cleaned["person_age"] - 16).all()


# ---------------------------------------------------------------- features
def test_engineered_ratios_are_computed_correctly(cfg):
    row = pd.DataFrame([{
        "person_age": 30, "person_income": 1_200_000.0, "occupation": "Salaried-Private",
        "employment_length": 5.0, "home_ownership": "Rent", "city_tier": 1, "dependents": 2,
        "loan_amount": 600_000.0, "loan_int_rate": 0.12, "loan_purpose": "Personal",
        "loan_term_months": 36, "credit_score": 750, "credit_history_years": 6.0,
        "prev_defaults": 0, "late_payments_12m": 0, "num_existing_loans": 1,
        "enquiries_6m": 1, "monthly_debt": 20_000.0, "total_credit_limit": 400_000.0,
        "credit_utilization": 0.25,
    }])
    out = build(row, cfg).iloc[0]
    assert out["monthly_income"] == pytest.approx(100_000)
    assert out["debt_to_income"] == pytest.approx(0.2)
    assert out["loan_to_income"] == pytest.approx(0.5)
    assert out["total_obligation_ratio"] == pytest.approx(
        (20_000 + out["emi"]) / 100_000)
    assert out["age_group"] == "26-35"


def test_features_are_row_local(cfg, sample):
    """Scoring one application must give the same features as scoring the batch."""
    cleaned = DataCleaner(cfg).fit_transform(sample)
    batch = build(cleaned, cfg)
    single = build(cleaned.iloc[[42]].reset_index(drop=True), cfg)
    numeric = [c for c in single.select_dtypes(include=np.number).columns]
    np.testing.assert_allclose(single[numeric].to_numpy(),
                               batch[numeric].iloc[[42]].to_numpy(), rtol=1e-9)


def test_encoding_aligns_to_a_reference_column_list(cfg, sample):
    cleaned = DataCleaner(cfg).fit_transform(sample)
    X, _ = feature_matrix(cleaned, cfg)
    full, cols = encode(X)
    # a single row missing most categories must still align to the training columns
    one, _ = encode(X.iloc[[0]], cols)
    assert list(one.columns) == cols
    assert one.shape[1] == full.shape[1]


def test_feature_matrix_excludes_target_and_identifier(cfg, sample):
    X, y = feature_matrix(sample, cfg)
    assert "default" not in X.columns
    assert "application_id" not in X.columns
    assert y is not None and len(y) == len(sample)


def test_no_infinities_survive_encoding(cfg, sample):
    cleaned = DataCleaner(cfg).fit_transform(sample)
    X, _ = feature_matrix(cleaned, cfg)
    encoded, _ = encode(X)
    assert np.isfinite(encoded.to_numpy()).all()

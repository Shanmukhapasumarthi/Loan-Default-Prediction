"""
Phase 3 — Data cleaning.

Order matters: invalid values are voided *before* imputation, otherwise a
145-year-old applicant poisons the median that everyone else inherits.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer

from src.utils.io import Config, get_logger, load_config

logger = get_logger(__name__)

ID_COLS = ["application_id"]

# column -> (inclusive min, inclusive max); anything outside is not an outlier,
# it is data entry corruption, so it becomes missing.
VALID_RANGES: dict[str, tuple[float, float]] = {
    "person_age": (18, 100),
    "person_income": (0, 50_000_000),
    "employment_length": (0, 55),
    "credit_score": (300, 900),
    "credit_utilization": (0, 2.0),
    "credit_history_years": (0, 70),
    "loan_amount": (1_000, 20_000_000),
    "loan_int_rate": (0.0, 0.60),
    "loan_term_months": (3, 120),
    "monthly_debt": (0, 10_000_000),
    "total_credit_limit": (0, 50_000_000),
    "prev_defaults": (0, 20),
    "late_payments_12m": (0, 60),
    "num_existing_loans": (0, 30),
    "enquiries_6m": (0, 60),
    "dependents": (0, 15),
}


@dataclass
class CleaningReport:
    rows_in: int = 0
    rows_out: int = 0
    duplicates_removed: int = 0
    invalid_voided: dict[str, int] = field(default_factory=dict)
    imputed: dict[str, int] = field(default_factory=dict)
    outliers_clipped: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "rows_in": self.rows_in,
            "rows_out": self.rows_out,
            "duplicates_removed": self.duplicates_removed,
            "invalid_voided": self.invalid_voided,
            "imputed": self.imputed,
            "outliers_clipped": self.outliers_clipped,
        }


class DataCleaner:
    """Fit on train, apply to test — imputation values must not leak."""

    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or load_config()
        self.numeric_fill_: dict[str, float] = {}
        self.categorical_fill_: dict[str, Any] = {}
        self.clip_bounds_: dict[str, tuple[float, float]] = {}
        self.knn_: KNNImputer | None = None
        self.knn_cols_: list[str] = []
        self.report = CleaningReport()
        self.fitted_ = False

    # ---------------- helpers ----------------
    @staticmethod
    def _numeric_cols(df: pd.DataFrame) -> list[str]:
        return [c for c in df.select_dtypes(include=np.number).columns if c != "default"]

    @staticmethod
    def _categorical_cols(df: pd.DataFrame) -> list[str]:
        return [c for c in df.select_dtypes(include=["object", "category", "str"]).columns
                if c not in ID_COLS]

    def _void_invalid(self, df: pd.DataFrame) -> pd.DataFrame:
        for col, (lo, hi) in VALID_RANGES.items():
            if col not in df.columns:
                continue
            bad = (~df[col].between(lo, hi)) & df[col].notna()
            if bad.any():
                self.report.invalid_voided[col] = int(bad.sum())
                df.loc[bad, col] = np.nan
        # cross-field impossibility: you cannot have worked longer than you have lived
        if {"employment_length", "person_age"} <= set(df.columns):
            bad = df["employment_length"] > (df["person_age"] - 16)
            bad &= df["employment_length"].notna() & df["person_age"].notna()
            if bad.any():
                self.report.invalid_voided["employment_length_vs_age"] = int(bad.sum())
                df.loc[bad, "employment_length"] = np.nan
        return df

    def _clip_bounds(self, df: pd.DataFrame) -> dict[str, tuple[float, float]]:
        method = self.cfg.dotted("cleaning.outlier_method", "iqr")
        bounds: dict[str, tuple[float, float]] = {}
        if method == "none":
            return bounds
        for col in self._numeric_cols(df):
            s = df[col].dropna()
            if s.empty or s.nunique() < 10:
                continue
            if method == "iqr":
                q1, q3 = s.quantile([0.25, 0.75])
                k = self.cfg.dotted("cleaning.iqr_multiplier", 3.0)
                lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
            else:
                ql, qh = self.cfg.dotted("cleaning.quantile_caps", [0.005, 0.995])
                lo, hi = s.quantile(ql), s.quantile(qh)
            vlo, vhi = VALID_RANGES.get(col, (-np.inf, np.inf))
            bounds[col] = (max(lo, vlo), min(hi, vhi))
        return bounds

    # ---------------- api ----------------
    def fit(self, df: pd.DataFrame) -> "DataCleaner":
        df = self._void_invalid(df.copy())
        num, cat = self._numeric_cols(df), self._categorical_cols(df)

        strategy = self.cfg.dotted("cleaning.numeric_impute", "median")
        if strategy == "knn":
            self.knn_cols_ = num
            self.knn_ = KNNImputer(n_neighbors=self.cfg.dotted("cleaning.knn_neighbors", 5))
            self.knn_.fit(df[num])
        agg = df[num].mean() if strategy == "mean" else df[num].median()
        self.numeric_fill_ = agg.to_dict()

        for col in cat:
            mode = df[col].mode(dropna=True)
            self.categorical_fill_[col] = mode.iloc[0] if len(mode) else "Unknown"

        self.clip_bounds_ = self._clip_bounds(df)
        self.fitted_ = True
        return self

    def transform(self, df: pd.DataFrame, drop_duplicates: bool = True) -> pd.DataFrame:
        if not self.fitted_:
            raise RuntimeError("DataCleaner.transform called before fit")
        self.report.rows_in = len(df)
        df = df.copy()

        if drop_duplicates:
            before = len(df)
            subset = [c for c in df.columns if c not in ID_COLS]
            df = df.drop_duplicates(subset=subset).reset_index(drop=True)
            self.report.duplicates_removed = before - len(df)

        df = self._void_invalid(df)

        num = [c for c in self.numeric_fill_ if c in df.columns]
        cat = [c for c in self.categorical_fill_ if c in df.columns]
        missing_before = df[num + cat].isna().sum()

        if self.knn_ is not None and set(self.knn_cols_) <= set(df.columns):
            df[self.knn_cols_] = self.knn_.transform(df[self.knn_cols_])
        for col in num:
            df[col] = df[col].fillna(self.numeric_fill_[col])
        for col in cat:
            df[col] = df[col].fillna(self.categorical_fill_[col])

        self.report.imputed = {k: int(v) for k, v in missing_before.items() if v > 0}

        for col, (lo, hi) in self.clip_bounds_.items():
            if col in df.columns:
                clipped = int(((df[col] < lo) | (df[col] > hi)).sum())
                if clipped:
                    self.report.outliers_clipped[col] = clipped
                df[col] = df[col].clip(lo, hi)

        self.report.rows_out = len(df)
        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

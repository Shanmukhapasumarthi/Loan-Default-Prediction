"""
Phases 6-9 — Feature selection, model comparison, calibration.

Split discipline:
    train (60%)  fit the candidates
    valid (20%)  pick the winner, calibrate it, choose the cutoff
    test  (20%)  touched exactly once, for the number that goes in the report

Calibration matters more here than in a typical classification project. Class
weighting and SMOTE both deliberately distort the base rate, so the raw output
is a ranking, not a probability — and every rupee downstream is computed from
that probability.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

from src.business.economics import Economics
from src.features.build_features import encode, feature_matrix
from src.models.evaluate import classification_metrics
from src.models.zoo import build_model
from src.utils.io import Config, get_logger, load_config

logger = get_logger(__name__)


@dataclass
class Split:
    X_train: pd.DataFrame
    X_valid: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_valid: pd.Series
    y_test: pd.Series
    raw_train: pd.DataFrame
    raw_valid: pd.DataFrame
    raw_test: pd.DataFrame


def make_splits(df: pd.DataFrame, cfg: Config | None = None) -> Split:
    cfg = cfg or load_config()
    seed = cfg.dotted("project.random_seed", 42)
    target = cfg.dotted("project.target", "default")

    train_df, holdout = train_test_split(
        df, test_size=0.4, random_state=seed, stratify=df[target])
    valid_df, test_df = train_test_split(
        holdout, test_size=0.5, random_state=seed, stratify=holdout[target])

    frames = []
    for part in (train_df, valid_df, test_df):
        X, y = feature_matrix(part.reset_index(drop=True), cfg, target)
        frames.append((X, y))
    return Split(
        X_train=frames[0][0], X_valid=frames[1][0], X_test=frames[2][0],
        y_train=frames[0][1], y_valid=frames[1][1], y_test=frames[2][1],
        raw_train=train_df.reset_index(drop=True),
        raw_valid=valid_df.reset_index(drop=True),
        raw_test=test_df.reset_index(drop=True),
    )


# ----------------------------------------------------------------------
# Phase 6 — feature selection
# ----------------------------------------------------------------------
def select_features(X: pd.DataFrame, y: pd.Series,
                    cfg: Config | None = None) -> tuple[list[str], dict[str, Any]]:
    """
    Three cheap filters in sequence: zero variance, redundant correlation,
    then mutual information. RFE is left as an option rather than a default —
    on 60+ engineered columns it costs minutes and rarely changes the outcome.
    """
    cfg = cfg or load_config()
    report: dict[str, Any] = {}
    cols = list(X.columns)

    variance = X.var(numeric_only=True)
    keep = [c for c in cols if variance.get(c, 0) > cfg.dotted("selection.variance_threshold", 0.0)]
    report["dropped_zero_variance"] = sorted(set(cols) - set(keep))

    corr = X[keep].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    thresh = cfg.dotted("selection.correlation_threshold", 0.92)
    redundant = [c for c in upper.columns if any(upper[c] > thresh)]
    keep = [c for c in keep if c not in redundant]
    report["dropped_correlated"] = redundant

    n_keep = min(cfg.dotted("selection.mutual_info_keep", 40), len(keep))
    mi = mutual_info_classif(X[keep], y, random_state=cfg.dotted("project.random_seed", 42))
    mi_series = pd.Series(mi, index=keep).sort_values(ascending=False)
    selected = list(mi_series.head(n_keep).index)
    report["mutual_information_top"] = mi_series.head(20).round(5).to_dict()
    report["n_selected"] = len(selected)
    report["selected"] = selected
    return selected, report


# ----------------------------------------------------------------------
# Phase 8 — bake-off
# ----------------------------------------------------------------------
def train_candidates(X_train, y_train, X_valid, y_valid,
                     cfg: Config | None = None) -> tuple[dict[str, Any], pd.DataFrame]:
    cfg = cfg or load_config()
    names = cfg.dotted("models.train", ["logistic_regression", "random_forest"])
    fitted: dict[str, Any] = {}
    rows = []
    for name in names:
        try:
            model = build_model(name, y_train, cfg=cfg)
            model.fit(X_train, y_train)
        except ImportError as exc:
            logger.warning("skipping %s: %s", name, exc)
            continue
        p_valid = model.predict_proba(X_valid)[:, 1]
        metrics = classification_metrics(y_valid, p_valid, threshold=0.5)
        metrics["model"] = name
        fitted[name] = model
        rows.append(metrics)
        logger.info("%-20s auc=%.4f  ks=%.3f  pr_auc=%.4f  brier=%.4f",
                    name, metrics["roc_auc"], metrics["ks"], metrics["pr_auc"], metrics["brier"])
    leaderboard = pd.DataFrame(rows).set_index("model").sort_values("roc_auc", ascending=False)
    return fitted, leaderboard


# ----------------------------------------------------------------------
# Calibration
# ----------------------------------------------------------------------
def calibrate(model, X_valid, y_valid, method: str = "isotonic"):
    """
    Wrap a fitted model in a calibration layer fitted on the validation fold.

    The already-fitted estimator is frozen so calibration cannot refit or
    disturb it — SHAP still runs against the original trees. sklearn >= 1.6
    expresses this with FrozenEstimator; older versions used cv='prefit'.
    """
    try:
        from sklearn.frozen import FrozenEstimator
        calibrated = CalibratedClassifierCV(FrozenEstimator(model), method=method)
    except ImportError:  # sklearn < 1.6
        calibrated = CalibratedClassifierCV(model, method=method, cv="prefit")
    calibrated.fit(X_valid, y_valid)
    return calibrated


def pick_calibration(model, X_valid, y_valid, seed: int = 42) -> tuple[Any, str]:
    """
    Choose isotonic vs sigmoid vs none.

    The comparison is made on a slice the calibrator never saw — isotonic is
    flexible enough to score a perfect ECE on its own fitting data, so judging
    it there would pick it every time regardless of merit. Once a method wins,
    it is refitted on the full validation fold.
    """
    from src.models.evaluate import expected_calibration_error

    fit_idx, eval_idx = train_test_split(
        np.arange(len(X_valid)), test_size=0.35, random_state=seed, stratify=y_valid)
    X_fit, y_fit = X_valid.iloc[fit_idx], y_valid.iloc[fit_idx]
    X_ev, y_ev = X_valid.iloc[eval_idx], y_valid.iloc[eval_idx]

    raw_err = expected_calibration_error(y_ev, model.predict_proba(X_ev)[:, 1])
    best_name, best_err = "none", raw_err

    for method in ("isotonic", "sigmoid"):
        try:
            trial = calibrate(model, X_fit, y_fit, method)
            err = expected_calibration_error(y_ev, trial.predict_proba(X_ev)[:, 1])
        except Exception as exc:  # pragma: no cover
            logger.warning("calibration %s failed: %s", method, exc)
            continue
        logger.info("  candidate %-9s ECE=%.4f", method, err)
        if err < best_err:
            best_name, best_err = method, err

    if best_name == "none":
        logger.info("calibration: none needed (ECE %.4f)", raw_err)
        return model, "none"
    logger.info("calibration: %s (held-out ECE %.4f -> %.4f)", best_name, raw_err, best_err)
    return calibrate(model, X_valid, y_valid, best_name), best_name


def profit_scorer(model, X, y, frame: pd.DataFrame, econ: Economics,
                  threshold: float = 0.5) -> float:
    """Portfolio profit per application — used as the CV objective in tuning."""
    p = model.predict_proba(X)[:, 1]
    approved = p <= threshold
    realised = econ.realised_profit(y, frame["loan_amount"], frame["loan_int_rate"],
                                    frame["loan_term_months"])
    return float(realised[approved].sum() / len(y))


def auc_of(model, X, y) -> float:
    return float(roc_auc_score(y, model.predict_proba(X)[:, 1]))

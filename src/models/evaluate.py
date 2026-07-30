"""
Model evaluation — statistical and financial.

Credit risk has its own scoreboard. AUC is table stakes; the metrics that get
asked about in a model risk committee are KS, Gini, calibration error and
decile lift, so all of them are here alongside the profit numbers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, f1_score,
    log_loss, precision_score, recall_score, roc_auc_score, roc_curve,
)

from src.business.economics import Economics, portfolio_summary


def ks_statistic(y_true, y_score) -> float:
    """Maximum separation between the good and bad cumulative distributions."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def gini(auc: float) -> float:
    return 2 * auc - 1


def expected_calibration_error(y_true, y_prob, bins: int = 10) -> float:
    """A PD that says 20% must default 20% of the time — profit depends on it."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    edges = np.quantile(y_prob, np.linspace(0, 1, bins + 1))
    edges = np.unique(edges)
    if len(edges) < 3:
        return float(abs(y_prob.mean() - y_true.mean()))
    idx = np.clip(np.digitize(y_prob, edges[1:-1]), 0, len(edges) - 2)
    err = 0.0
    for b in range(len(edges) - 1):
        mask = idx == b
        if mask.sum() == 0:
            continue
        err += mask.mean() * abs(y_prob[mask].mean() - y_true[mask].mean())
    return float(err)


def decile_table(y_true, y_prob, n_bins: int = 10) -> pd.DataFrame:
    """Risk-ranked deciles: the sanity check every credit analyst runs first."""
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_prob)})
    df["decile"] = pd.qcut(df["p"].rank(method="first"), n_bins,
                           labels=[f"D{i}" for i in range(1, n_bins + 1)])
    grouped = df.groupby("decile", observed=True).agg(
        applicants=("y", "size"),
        defaults=("y", "sum"),
        avg_pd=("p", "mean"),
    )
    grouped["actual_default_rate"] = grouped["defaults"] / grouped["applicants"]
    overall = df["y"].mean()
    grouped["lift"] = grouped["actual_default_rate"] / (overall + 1e-12)
    grouped["cum_bad_capture"] = grouped["defaults"][::-1].cumsum()[::-1] / max(df["y"].sum(), 1)
    return grouped.reset_index()


def classification_metrics(y_true, y_prob, threshold: float = 0.5) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob > threshold).astype(int)
    auc = roc_auc_score(y_true, y_prob)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(auc),
        "gini": float(gini(auc)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "ks": ks_statistic(y_true, y_prob),
        "log_loss": float(log_loss(y_true, np.clip(y_prob, 1e-7, 1 - 1e-7))),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "calibration_error": expected_calibration_error(y_true, y_prob),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "true_negatives": int(tn), "false_positives": int(fp),
        "false_negatives": int(fn), "true_positives": int(tp),
    }


def business_metrics(y_true, y_prob, frame: pd.DataFrame, threshold: float,
                     econ: Economics) -> dict[str, float]:
    approved = np.asarray(y_prob) <= threshold
    return portfolio_summary(y_prob, y_true, approved, frame["loan_amount"],
                             frame["loan_int_rate"], frame["loan_term_months"], econ)


def full_report(y_true, y_prob, frame: pd.DataFrame, threshold: float,
                econ: Economics) -> dict:
    return {
        "threshold": float(threshold),
        "statistical": classification_metrics(y_true, y_prob, threshold),
        "business": business_metrics(y_true, y_prob, frame, threshold, econ),
    }

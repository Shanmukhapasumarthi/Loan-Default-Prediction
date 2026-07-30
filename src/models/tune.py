"""
Phase 9 — Hyperparameter tuning with Optuna.

The objective is deliberately not AUC. Two models can share an AUC of 0.83 and
differ by crores in booked profit, because ranking quality in the top decile is
worth far more than ranking quality in the middle. The objective here is
profit per application at that trial's own profit-optimal cutoff, so the search
optimises the thing the bank is paid on.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.business.economics import Economics
from src.business.threshold import optimise
from src.models.zoo import build_model
from src.utils.io import Config, get_logger, load_config

optuna.logging.set_verbosity(optuna.logging.WARNING)
logger = get_logger(__name__)


def suggest_params(trial: optuna.Trial, name: str) -> dict[str, Any]:
    """
    Search spaces are deliberately narrow.

    With ~13% positives, a 700-tree depth-20 forest memorises the minority class
    and costs minutes per fit to do it. Credit scorecards live in shallow,
    heavily-regularised territory, so the ranges below reflect where a usable
    model actually sits rather than where a grid search would like to wander.
    """
    if name == "logistic_regression":
        return {"C": trial.suggest_float("C", 1e-3, 20.0, log=True)}
    if name == "decision_tree":
        return {
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 40, 400, log=True),
        }
    if name == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 150, 400, step=50),
            "max_depth": trial.suggest_int("max_depth", 4, 12),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 20, 200, log=True),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        }
    if name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 150, 500, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 5, 60, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 30.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        }
    if name == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 150, 500, step=50),
            "num_leaves": trial.suggest_int("num_leaves", 8, 48, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 30, 300, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 30.0, log=True),
        }
    return {}


def tune(model_name: str, X: pd.DataFrame, y: pd.Series, frame: pd.DataFrame,
         cfg: Config | None = None) -> tuple[dict[str, Any], optuna.Study]:
    """Cross-validated search maximising profit per application (or AUC if configured)."""
    cfg = cfg or load_config()
    seed = cfg.dotted("project.random_seed", 42)
    n_trials = cfg.dotted("tuning.n_trials", 30)
    timeout = cfg.dotted("tuning.timeout_seconds", 900)
    objective_kind = cfg.dotted("tuning.objective", "expected_profit")
    econ = Economics.from_config(cfg)
    folds = cfg.dotted("models.cv_folds", 4)

    X = X.reset_index(drop=True)
    y = pd.Series(y).reset_index(drop=True)
    frame = frame.reset_index(drop=True)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, model_name)
        scores = []
        for tr_idx, va_idx in skf.split(X, y):
            model = build_model(model_name, y.iloc[tr_idx], params=params, cfg=cfg)
            model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
            p = model.predict_proba(X.iloc[va_idx])[:, 1]
            if objective_kind == "roc_auc":
                from sklearn.metrics import roc_auc_score
                scores.append(roc_auc_score(y.iloc[va_idx], p))
                continue
            fold_frame = frame.iloc[va_idx]
            best, _ = optimise(p, y.iloc[va_idx].to_numpy(), fold_frame["loan_amount"],
                               fold_frame["loan_int_rate"], fold_frame["loan_term_months"],
                               econ, grid=np.arange(0.02, 0.9, 0.02))
            scores.append(best.profit_per_application)
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=False)
    logger.info("tuned %s | best objective=%.2f | params=%s",
                model_name, study.best_value, study.best_params)
    return study.best_params, study

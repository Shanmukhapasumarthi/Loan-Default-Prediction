"""
Phase 8 — Model zoo.

One factory so every candidate is built identically and the comparison is fair.
Imbalance handling (Phase 7) is wired in here rather than at the data layer,
because resampling belongs *inside* the cross-validation fold — resampling
before splitting leaks synthetic minority points into validation and inflates
every number you report.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.utils.io import Config, load_config

try:
    from imblearn.over_sampling import ADASYN, SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    HAS_IMBLEARN = True
except ImportError:  # pragma: no cover
    HAS_IMBLEARN = False

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:  # pragma: no cover
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:  # pragma: no cover
    HAS_LGBM = False

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except ImportError:  # pragma: no cover
    HAS_CATBOOST = False


DEFAULT_PARAMS: dict[str, dict[str, Any]] = {
    "logistic_regression": {"C": 0.5, "max_iter": 2000, "solver": "lbfgs"},
    "decision_tree": {"max_depth": 6, "min_samples_leaf": 120},
    "random_forest": {"n_estimators": 400, "max_depth": 12, "min_samples_leaf": 30,
                      "max_features": "sqrt", "n_jobs": -1},
    "xgboost": {"n_estimators": 500, "max_depth": 5, "learning_rate": 0.05,
                "subsample": 0.85, "colsample_bytree": 0.8, "reg_lambda": 2.0,
                "min_child_weight": 8, "n_jobs": -1, "eval_metric": "logloss",
                "tree_method": "hist"},
    "lightgbm": {"n_estimators": 600, "num_leaves": 31, "learning_rate": 0.05,
                 "min_child_samples": 40, "subsample": 0.85, "subsample_freq": 1,
                 "colsample_bytree": 0.8, "reg_lambda": 2.0, "n_jobs": -1, "verbose": -1},
    "catboost": {"iterations": 600, "depth": 6, "learning_rate": 0.05, "verbose": 0},
}

TREE_MODELS = {"decision_tree", "random_forest", "xgboost", "lightgbm", "catboost"}


def available_models() -> list[str]:
    names = ["logistic_regression", "decision_tree", "random_forest"]
    if HAS_XGB:
        names.append("xgboost")
    if HAS_LGBM:
        names.append("lightgbm")
    if HAS_CATBOOST:
        names.append("catboost")
    return names


def scale_pos_weight(y) -> float:
    y = np.asarray(y)
    pos = max(int((y == 1).sum()), 1)
    return float((y == 0).sum() / pos)


def _bare_estimator(name: str, params: dict[str, Any], y, seed: int, use_weights: bool):
    p = {**DEFAULT_PARAMS.get(name, {}), **(params or {})}
    cw = "balanced" if use_weights else None
    spw = scale_pos_weight(y) if use_weights else 1.0

    if name == "logistic_regression":
        return LogisticRegression(class_weight=cw, random_state=seed, **p)
    if name == "decision_tree":
        return DecisionTreeClassifier(class_weight=cw, random_state=seed, **p)
    if name == "random_forest":
        return RandomForestClassifier(class_weight=cw, random_state=seed, **p)
    if name == "xgboost":
        if not HAS_XGB:
            raise ImportError("xgboost is not installed")
        return XGBClassifier(scale_pos_weight=spw, random_state=seed, **p)
    if name == "lightgbm":
        if not HAS_LGBM:
            raise ImportError("lightgbm is not installed")
        return LGBMClassifier(scale_pos_weight=spw, random_state=seed, **p)
    if name == "catboost":
        if not HAS_CATBOOST:
            raise ImportError("catboost is not installed")
        return CatBoostClassifier(scale_pos_weight=spw, random_seed=seed, **p)
    raise ValueError(f"unknown model '{name}'")


def build_model(name: str, y, params: dict[str, Any] | None = None,
                cfg: Config | None = None):
    """Return a fit-ready estimator with scaling and imbalance strategy attached."""
    cfg = cfg or load_config()
    seed = cfg.dotted("project.random_seed", 42)
    method = cfg.dotted("imbalance.method", "class_weight")
    ratio = cfg.dotted("imbalance.sampling_strategy", 0.35)

    use_weights = method == "class_weight"
    est = _bare_estimator(name, params or {}, y, seed, use_weights)

    steps = []
    if name == "logistic_regression":
        steps.append(("scaler", StandardScaler()))

    if method in {"smote", "adasyn"}:
        if not HAS_IMBLEARN:
            raise ImportError("imbalanced-learn is required for SMOTE/ADASYN")
        sampler = (SMOTE(sampling_strategy=ratio, random_state=seed, k_neighbors=5)
                   if method == "smote"
                   else ADASYN(sampling_strategy=ratio, random_state=seed, n_neighbors=5))
        steps.append(("resample", sampler))
        steps.append(("model", est))
        return ImbPipeline(steps)

    steps.append(("model", est))
    return SkPipeline(steps) if len(steps) > 1 else est


def inner_pipeline(model):
    """
    Peel calibration / freezing wrappers off until a Pipeline or a bare
    estimator is reached. CalibratedClassifierCV(FrozenEstimator(Pipeline(...)))
    is three layers deep, and SHAP needs what is at the bottom.
    """
    seen = 0
    while seen < 6:
        if hasattr(model, "named_steps"):
            return model
        for attr in ("estimator", "base_estimator", "estimator_"):
            nxt = getattr(model, attr, None)
            if nxt is not None and nxt is not model:
                model = nxt
                break
        else:
            return model
        seen += 1
    return model


def unwrap(model):
    """Get the raw estimator — SHAP needs the tree or the linear model itself."""
    inner = inner_pipeline(model)
    if hasattr(inner, "named_steps"):
        return inner.named_steps.get("model", inner)
    return inner


def preprocessor(model):
    """
    Return a callable applying every pipeline step *before* the estimator
    (scaling, resampling is train-only so it is skipped at transform time).
    Returns None when there is nothing to apply.
    """
    inner = inner_pipeline(model)
    if not hasattr(inner, "named_steps"):
        return None
    steps = [(name, step) for name, step in inner.steps
             if name != "model" and hasattr(step, "transform")]
    if not steps:
        return None

    def _apply(X):
        import pandas as pd
        cols = list(X.columns) if hasattr(X, "columns") else None
        out = X
        for _, step in steps:
            out = step.transform(out)
        return pd.DataFrame(out, columns=cols, index=getattr(X, "index", None)) \
            if cols is not None else out

    return _apply

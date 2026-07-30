"""
Scoring service — the single place where a raw application becomes a decision.

The API and the dashboard both go through this class, so a recommendation
shown on screen and one returned over HTTP can never drift apart. Loading is
lazy and cached: the bundle is read once per process.
"""
from __future__ import annotations

import threading
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.business.decision import DecisionEngine, risk_band, risk_score
from src.explain.shap_explainer import RiskExplainer
from src.features.build_features import encode, feature_matrix
from src.utils.io import Config, get_logger, load_config, resolve

logger = get_logger("service")
_LOCK = threading.Lock()


class ModelNotTrained(RuntimeError):
    pass


class ScoringService:
    def __init__(self, bundle_path: str | Path | None = None):
        self.cfg: Config = load_config()
        self.bundle_path = resolve(
            bundle_path or Path(self.cfg.dotted("paths.models")) / "loanwise_bundle.joblib")
        self.bundle: dict | None = None
        self._explainer: RiskExplainer | None = None
        self.load()

    # ------------------------------------------------------------------
    def load(self) -> None:
        if not self.bundle_path.exists():
            logger.warning("no trained bundle at %s — run `python -m src.pipeline`",
                           self.bundle_path)
            return
        with _LOCK:
            self.bundle = joblib.load(self.bundle_path)
        logger.info("loaded %s (trained %s, threshold %.2f)",
                    self.bundle["model_name"], self.bundle["trained_at"][:19],
                    self.bundle["threshold"])

    @property
    def ready(self) -> bool:
        return self.bundle is not None

    def _require(self) -> dict:
        if self.bundle is None:
            raise ModelNotTrained(
                "No trained model available. Run `python -m src.pipeline` first.")
        return self.bundle

    # ------------------------------------------------------------------
    def prepare(self, applications: list[dict] | pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Raw payload -> (clean frame for business rules, encoded matrix for the model)."""
        b = self._require()
        raw = pd.DataFrame(applications) if not isinstance(applications, pd.DataFrame) \
            else applications.copy()
        cleaned = b["cleaner"].transform(raw, drop_duplicates=False)
        X, _ = feature_matrix(cleaned, self.cfg, target="default")
        encoded, _ = encode(X, b["encoded_columns"])
        return cleaned, encoded[b["features"]]

    def predict_proba(self, applications) -> tuple[pd.DataFrame, np.ndarray]:
        b = self._require()
        cleaned, X = self.prepare(applications)
        return cleaned, b["model"].predict_proba(X)[:, 1]

    def score(self, applications) -> pd.DataFrame:
        """Full underwriting recommendation for one or many applications."""
        b = self._require()
        cleaned, pd_hat = self.predict_proba(applications)
        engine = DecisionEngine(b["threshold"], self.cfg)
        return engine.decide(cleaned, pd_hat)

    def risk_only(self, applications) -> pd.DataFrame:
        cleaned, pd_hat = self.predict_proba(applications)
        score = risk_score(pd_hat, self.cfg)
        return pd.DataFrame({
            "application_id": cleaned.get("application_id", pd.Series(["APP-ADHOC"] * len(cleaned))),
            "probability_of_default": pd_hat.round(4),
            "risk_score": score,
            "risk_band": risk_band(score, self.cfg),
        })

    # ------------------------------------------------------------------
    @property
    def explainer(self) -> RiskExplainer:
        """Built on first use — SHAP setup is expensive and most calls never need it."""
        b = self._require()
        if self._explainer is None:
            with _LOCK:
                if self._explainer is None:
                    background = self._background_frame()
                    self._explainer = RiskExplainer(b["model"], background,
                                                    b["model_name"], self.cfg)
        return self._explainer

    def _background_frame(self) -> pd.DataFrame:
        """SHAP needs a reference population; rebuild it from the training data."""
        b = self._require()
        from src.data.make_dataset import load_raw
        raw = load_raw(self.cfg).sample(
            min(1500, self.cfg.dotted("data.n_samples", 30000)),
            random_state=self.cfg.dotted("project.random_seed", 42))
        cleaned = b["cleaner"].transform(raw, drop_duplicates=False)
        X, _ = feature_matrix(cleaned, self.cfg)
        encoded, _ = encode(X, b["encoded_columns"])
        return encoded[b["features"]]

    def explain(self, application: dict) -> dict:
        b = self._require()
        cleaned, X = self.prepare([application])
        pd_hat = float(b["model"].predict_proba(X)[:, 1][0])
        decisions = DecisionEngine(b["threshold"], self.cfg).decide(cleaned, np.array([pd_hat]))
        decision = decisions.iloc[0]["decision"]
        explanation = self.explainer.explain_one(X)
        explanation["narrative"] = self.explainer.narrative(explanation, decision)
        explanation["decision"] = decision
        explanation["probability_of_default"] = round(pd_hat, 4)
        explanation["application_id"] = decisions.iloc[0]["application_id"]
        return explanation

    def health(self) -> dict:
        if self.bundle is None:
            return {"status": "no_model", "model": "none", "version": "1.0.0"}
        m = self.bundle.get("metrics", {})
        return {
            "status": "ok",
            "model": self.bundle["model_name"],
            "model_trained_at": self.bundle["trained_at"],
            "threshold": round(float(self.bundle["threshold"]), 4),
            "features": len(self.bundle["features"]),
            "test_auc": round(m.get("statistical", {}).get("roc_auc", 0.0), 4),
            "version": "1.0.0",
        }

    def portfolio_metrics(self) -> dict:
        b = self._require()
        return b.get("metrics", {})

    def global_importance(self) -> pd.DataFrame:
        b = self._require()
        return pd.DataFrame(b.get("global_importance", []))


@lru_cache(maxsize=1)
def get_service() -> ScoringService:
    return ScoringService()

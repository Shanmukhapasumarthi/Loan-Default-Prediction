"""
Phase 11 — Explainable AI.

Two audiences, two outputs:

* Model risk / validation want SHAP proper — global importance, dependence,
  waterfalls.
* The applicant and the branch want a sentence. Under RBI fair-lending
  expectations (and ECOA/adverse-action rules elsewhere) a declined applicant
  is owed the *specific principal reasons*, not a bar chart.

So this module produces both: raw SHAP values, and reason codes rendered from
them through a phrase book.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap

from src.models.zoo import TREE_MODELS, preprocessor, unwrap
from src.utils.io import Config, get_logger, load_config

logger = get_logger(__name__)

# feature -> (human label, direction of *higher* value: 'risk' or 'safety')
PHRASE_BOOK: dict[str, tuple[str, str]] = {
    "total_obligation_ratio": ("Total EMI burden vs income", "risk"),
    "emi_burden": ("EMI as a share of monthly income", "risk"),
    "debt_to_income": ("Existing debt-to-income ratio", "risk"),
    "loan_to_income": ("Loan size relative to annual income", "risk"),
    "disposable_income": ("Income left after all obligations", "safety"),
    "disposable_per_dependent": ("Surplus income per dependent", "safety"),
    "credit_score": ("Bureau credit score", "safety"),
    "credit_utilization": ("Credit card / revolving utilisation", "risk"),
    "utilization_stress": ("Revolving credit near its limit", "risk"),
    "delinquency_index": ("Recent delinquency record", "risk"),
    "prev_defaults": ("Prior defaults on record", "risk"),
    "late_payments_12m": ("Late payments in the last 12 months", "risk"),
    "enquiries_6m": ("Credit enquiries in the last 6 months", "risk"),
    "clean_history": ("Clean repayment history", "safety"),
    "employment_length": ("Years in current employment", "safety"),
    "income_stability": ("Employment stability for age", "safety"),
    "career_stage_score": ("Career and earnings maturity", "safety"),
    "person_income": ("Annual income", "safety"),
    "monthly_income": ("Monthly income", "safety"),
    "monthly_debt": ("Existing monthly obligations", "risk"),
    "credit_history_years": ("Length of credit history", "safety"),
    "num_existing_loans": ("Number of live loans", "risk"),
    "loans_per_history_year": ("Rate of new borrowing", "risk"),
    "loan_amount": ("Requested loan amount", "risk"),
    "loan_term_months": ("Loan tenure", "risk"),
    "loan_int_rate": ("Quoted interest rate", "risk"),
    "long_tenure_flag": ("Long repayment tenure", "risk"),
    "total_interest_outgo": ("Total interest payable", "risk"),
    "interest_to_principal": ("Interest cost per rupee borrowed", "risk"),
    "manual_risk_index": ("Composite underwriting index", "risk"),
    "limit_to_income": ("Sanctioned credit vs income", "risk"),
    "headroom": ("Unused credit headroom", "safety"),
    "rate_vs_score": ("Pricing relative to bureau score", "risk"),
    "is_consolidation": ("Borrowing to consolidate existing debt", "risk"),
    "is_secured_purpose": ("Asset-backed loan purpose", "safety"),
    "person_age": ("Applicant age", "safety"),
    "dependents": ("Number of dependents", "risk"),
    "city_tier": ("City tier", "risk"),
    "emi": ("Monthly instalment", "risk"),
}

PREFIX_LABELS = {
    "occupation_": "Occupation",
    "home_ownership_": "Housing status",
    "loan_purpose_": "Loan purpose",
    "age_group_": "Age group",
    "job_tenure_bucket_": "Job tenure",
    "score_band_": "Bureau score band",
}


def humanise(feature: str, value: Any = None) -> str:
    if feature in PHRASE_BOOK:
        label = PHRASE_BOOK[feature][0]
        return f"{label}" if value is None else f"{label}"
    for prefix, label in PREFIX_LABELS.items():
        if feature.startswith(prefix):
            return f"{label}: {feature[len(prefix):].replace('_', ' ')}"
    return feature.replace("_", " ").capitalize()


def format_value(feature: str, value: float) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    ratio_like = feature in {"emi_burden", "debt_to_income", "total_obligation_ratio",
                             "credit_utilization", "income_stability", "loan_to_income",
                             "interest_to_principal", "limit_to_income"}
    money_like = feature in {"person_income", "monthly_income", "loan_amount", "monthly_debt",
                             "disposable_income", "emi", "total_credit_limit", "headroom",
                             "total_interest_outgo", "disposable_per_dependent"}
    if ratio_like:
        return f"{value * 100:.0f}%"
    if money_like:
        return f"₹{value:,.0f}"
    if feature == "loan_int_rate":
        return f"{value * 100:.2f}%"
    if float(value).is_integer():
        return f"{int(value)}"
    return f"{value:,.2f}"


class RiskExplainer:
    """SHAP wrapper that also speaks English."""

    def __init__(self, model, background: pd.DataFrame, model_name: str,
                 cfg: Config | None = None):
        self.cfg = cfg or load_config()
        self.model_name = model_name
        self.raw_model = unwrap(model)
        self.pre = preprocessor(model)
        self.model = model
        n_bg = self.cfg.dotted("explain.background_samples", 200)
        self.background = background.sample(min(n_bg, len(background)),
                                            random_state=self.cfg.dotted("project.random_seed", 42))
        self.columns = list(background.columns)
        self.kind = "kernel"
        self.explainer = self._build_explainer()
        logger.info("SHAP backend: %s", self.kind)

    def _prep(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply the model's own preprocessing so SHAP sees what the model sees."""
        if self.pre is None or self.kind == "kernel":
            return X
        return self.pre(X)

    def _build_explainer(self):
        if self.model_name in TREE_MODELS:
            try:
                self.kind = "tree"
                return shap.TreeExplainer(self.raw_model)
            except Exception as exc:  # pragma: no cover
                logger.warning("TreeExplainer unavailable (%s), falling back", exc)
        if self.model_name == "logistic_regression":
            try:
                self.kind = "linear"
                bg = self.pre(self.background) if self.pre is not None else self.background
                return shap.LinearExplainer(self.raw_model, bg)
            except Exception as exc:  # pragma: no cover
                logger.warning("LinearExplainer unavailable (%s), falling back", exc)
        self.kind = "kernel"
        predict = lambda data: self.model.predict_proba(  # noqa: E731
            pd.DataFrame(data, columns=self.columns))[:, 1]
        return shap.KernelExplainer(predict, shap.kmeans(self.background, 25))

    # ------------------------------------------------------------------
    def shap_values(self, X: pd.DataFrame) -> np.ndarray:
        Xp = self._prep(X)
        if self.kind == "tree":
            values = self.explainer.shap_values(Xp, check_additivity=False)
        elif self.kind == "linear":
            values = self.explainer.shap_values(Xp)
        else:
            values = self.explainer.shap_values(Xp, silent=True)
        values = np.asarray(values)
        if values.ndim == 3:                 # (n, features, classes)
            values = values[:, :, -1]
        return values

    def global_importance(self, X: pd.DataFrame, top: int = 20) -> pd.DataFrame:
        vals = self.shap_values(X)
        imp = pd.DataFrame({
            "feature": self.columns,
            "mean_abs_shap": np.abs(vals).mean(axis=0),
            "mean_shap": vals.mean(axis=0),
        }).sort_values("mean_abs_shap", ascending=False).head(top)
        imp["label"] = imp["feature"].map(humanise)
        imp["direction"] = np.where(imp["mean_shap"] >= 0, "increases risk", "reduces risk")
        return imp.reset_index(drop=True)

    def explain_one(self, x: pd.DataFrame, top_n: int | None = None) -> dict:
        """Local explanation for a single application, as reason codes."""
        top_n = top_n or self.cfg.dotted("explain.top_reasons", 4)
        vals = self.shap_values(x)[0]
        row = x.iloc[0]
        contributions = pd.DataFrame({
            "feature": self.columns,
            "shap": vals,
            "value": [row[c] for c in self.columns],
        })
        contributions["abs"] = contributions["shap"].abs()
        contributions = contributions.sort_values("abs", ascending=False)

        def render(sub: pd.DataFrame, sign: str) -> list[dict]:
            out = []
            for _, r in sub.head(top_n).iterrows():
                out.append({
                    "feature": r["feature"],
                    "reason": humanise(r["feature"]),
                    "value": format_value(r["feature"], r["value"]),
                    "impact": round(float(r["shap"]), 4),
                    "direction": sign,
                })
            return out

        adverse = contributions[contributions["shap"] > 0]
        favourable = contributions[contributions["shap"] < 0]
        base = float(np.asarray(self.explainer.expected_value).ravel()[-1]) \
            if hasattr(self.explainer, "expected_value") else 0.0
        return {
            "base_value": base,
            "risk_drivers": render(adverse, "increases risk"),
            "supporting_factors": render(favourable, "reduces risk"),
        }

    def narrative(self, explanation: dict, decision: str) -> list[str]:
        """The bullet list a customer-facing letter would carry."""
        lines = []
        if decision.startswith("APPROVE"):
            for f in explanation["supporting_factors"]:
                lines.append(f"✔ {f['reason']}" + (f" ({f['value']})" if f["value"] else ""))
            top_risk = explanation["risk_drivers"][:1]
            for f in top_risk:
                lines.append(f"⚠ Watch: {f['reason']}" + (f" ({f['value']})" if f["value"] else ""))
        else:
            for f in explanation["risk_drivers"]:
                lines.append(f"✖ {f['reason']}" + (f" ({f['value']})" if f["value"] else ""))
            for f in explanation["supporting_factors"][:1]:
                lines.append(f"✔ In your favour: {f['reason']}"
                             + (f" ({f['value']})" if f["value"] else ""))
        return lines

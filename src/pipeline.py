"""
End-to-end training pipeline.

    python -m src.pipeline                 # full run
    python -m src.pipeline --no-tune       # skip Optuna (fast)
    python -m src.pipeline --rows 8000     # smaller dataset

Produces a single deployable bundle in artifacts/models/ that the API and the
dashboard both load: cleaner, feature list, calibrated model, cutoff, economics.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.business.decision import DecisionEngine
from src.business.economics import Economics
from src.business.threshold import baseline_comparison, compare_to_naive, optimise
from src.data.clean import DataCleaner
from src.data.make_dataset import load_raw
from src.explain.shap_explainer import RiskExplainer
from src.features.build_features import encode
from src.models.evaluate import decile_table, full_report
from src.models.train import make_splits, pick_calibration, select_features, train_candidates
from src.utils.io import (Config, banner, ensure_dir, get_logger, load_config,
                          resolve, save_json)

logger = get_logger("pipeline")


FAMILIES = {
    "logistic_regression": "linear",
    "decision_tree": "tree",
    "random_forest": "tree",
    "xgboost": "boosting",
    "lightgbm": "boosting",
    "catboost": "boosting",
}


def _tuning_contenders(leaderboard: pd.DataFrame, limit: int) -> list[str]:
    """
    Take the best model from each family rather than the top-N overall.

    The bake-off runs on default hyperparameters, which flatter whichever
    family those defaults happen to suit — logistic regression has essentially
    no defaults to get wrong, while a booster shipped at 500 trees is usually
    overfitting. Ranking on that and then tuning only the top two would let an
    untuned booster be eliminated before it was ever given a fair trial.
    """
    best_per_family: dict[str, str] = {}
    for name in leaderboard.index:                      # already sorted by AUC
        family = FAMILIES.get(name, "other")
        best_per_family.setdefault(family, name)
    ordered = sorted(best_per_family.values(),
                     key=lambda n: -leaderboard.loc[n, "roc_auc"])
    return ordered[:limit]


def run(cfg: Config | None = None, tune_enabled: bool | None = None,
        rows: int | None = None) -> dict:
    cfg = cfg or load_config()
    started = time.time()
    if rows:
        cfg["data"]["n_samples"] = rows
    if tune_enabled is not None:
        cfg["tuning"]["enabled"] = tune_enabled

    reports_dir = resolve(cfg.dotted("paths.reports"))
    models_dir = resolve(cfg.dotted("paths.models"))
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- Phase 2: data ----------------
    banner("PHASE 2 — Data collection", logger)
    raw = load_raw(cfg)
    logger.info("rows=%d  columns=%d  default_rate=%.2f%%",
                len(raw), raw.shape[1], 100 * raw["default"].mean())

    # ---------------- Phase 3: cleaning ----------------
    banner("PHASE 3 — Cleaning", logger)
    train_raw, rest = _stratified_split(raw, cfg, 0.4)
    cleaner = DataCleaner(cfg)
    clean_all = cleaner.fit(train_raw).transform(raw)
    logger.info("duplicates removed=%d | invalid voided=%s",
                cleaner.report.duplicates_removed, cleaner.report.invalid_voided)
    save_json(cleaner.report.as_dict(), reports_dir / "cleaning_report.json")

    # ---------------- Phase 5: features + splits ----------------
    banner("PHASE 5 — Feature engineering", logger)
    split = make_splits(clean_all, cfg)
    X_train, cols = encode(split.X_train)
    X_valid, _ = encode(split.X_valid, cols)
    X_test, _ = encode(split.X_test, cols)
    logger.info("engineered feature matrix: %d columns", X_train.shape[1])

    # ---------------- Phase 6: selection ----------------
    banner("PHASE 6 — Feature selection", logger)
    if cfg.dotted("selection.enabled", True):
        selected, sel_report = select_features(X_train, split.y_train, cfg)
    else:
        selected, sel_report = cols, {"n_selected": len(cols)}
    X_train, X_valid, X_test = X_train[selected], X_valid[selected], X_test[selected]
    logger.info("kept %d features (dropped %d correlated, %d constant)",
                len(selected), len(sel_report.get("dropped_correlated", [])),
                len(sel_report.get("dropped_zero_variance", [])))
    save_json(sel_report, reports_dir / "feature_selection.json")

    # ---------------- Phases 7-8: models ----------------
    banner("PHASES 7-8 — Class imbalance + model bake-off", logger)
    logger.info("imbalance strategy: %s", cfg.dotted("imbalance.method"))
    fitted, leaderboard = train_candidates(X_train, split.y_train, X_valid, split.y_valid, cfg)
    leaderboard.to_csv(reports_dir / "model_leaderboard.csv")
    best_name = leaderboard.index[0]
    logger.info("winner on validation AUC: %s", best_name)

    # ---------------- Phase 9: tuning ----------------
    if cfg.dotted("tuning.enabled", True):
        banner("PHASE 9 — Optuna tuning on expected profit", logger)
        from src.models.tune import tune
        from src.models.zoo import build_model
        from sklearn.metrics import roc_auc_score

        # tune one representative per family: the bake-off ranks on default
        # hyperparameters, which routinely flatters whichever model suits them
        contenders = _tuning_contenders(leaderboard, cfg.dotted("tuning.top_n", 3))
        logger.info("tuning contenders (best of each family): %s", ", ".join(contenders))
        tuning_log = {}
        for name in contenders:
            params, study = tune(name, X_train, split.y_train, split.raw_train, cfg)
            candidate = build_model(name, split.y_train, params=params, cfg=cfg)
            candidate.fit(X_train, split.y_train)
            auc_before = roc_auc_score(split.y_valid, fitted[name].predict_proba(X_valid)[:, 1])
            auc_after = roc_auc_score(split.y_valid, candidate.predict_proba(X_valid)[:, 1])
            if auc_after >= auc_before:
                fitted[name] = candidate
            tuning_log[name] = {"best_params": params, "cv_objective": study.best_value,
                                "n_trials": len(study.trials),
                                "auc_before": auc_before, "auc_after": auc_after}
            logger.info("%-20s validation AUC %.4f -> %.4f", name, auc_before, auc_after)

        # final pick on validation profit, which is what the project optimises for
        best_name, model, best_score = _select_on_profit(fitted, X_valid, split, cfg)
        best_params = tuning_log.get(best_name, {}).get("best_params", {})
        logger.info("final model: %s (validation profit/app ₹%.0f)", best_name, best_score)
        save_json(tuning_log, reports_dir / "tuning.json")
    else:
        model = fitted[best_name]
        best_params = {}

    # ---------------- calibration ----------------
    banner("CALIBRATION — probabilities must mean what they say", logger)
    model, cal_method = pick_calibration(model, X_valid, split.y_valid)
    p_valid = model.predict_proba(X_valid)[:, 1]
    p_test = model.predict_proba(X_test)[:, 1]

    # ---------------- Phase 10: threshold ----------------
    banner("PHASE 10 — Profit-maximising threshold", logger)
    econ = Economics.from_config(cfg)
    best_thr, curve = optimise(p_valid, split.y_valid.to_numpy(),
                               split.raw_valid["loan_amount"],
                               split.raw_valid["loan_int_rate"],
                               split.raw_valid["loan_term_months"], econ)
    curve.to_csv(reports_dir / "threshold_curve.csv", index=False)
    naive = compare_to_naive(curve, best_thr)
    baselines = baseline_comparison(p_valid, split.y_valid.to_numpy(),
                                    split.raw_valid["loan_amount"],
                                    split.raw_valid["loan_int_rate"],
                                    split.raw_valid["loan_term_months"],
                                    econ, best_thr.threshold)
    baselines.to_csv(reports_dir / "policy_comparison.csv", index=False)
    logger.info("policy comparison (validation):\n%s", baselines.to_string(index=False))
    logger.info("optimal cutoff PD <= %.2f | approval %.1f%% | profit/app ₹%.0f",
                best_thr.threshold, 100 * best_thr.approval_rate,
                best_thr.profit_per_application)
    logger.info("vs naive 0.50 cutoff: %+.1f%% profit (₹%s uplift on validation)",
                naive["uplift_pct"], f"{naive['uplift']:,.0f}")
    save_json({"best": best_thr.to_dict(), "vs_naive": naive},
              reports_dir / "threshold.json")

    # ---------------- Phase 11: SHAP ----------------
    banner("PHASE 11 — SHAP explanations", logger)
    explainer = RiskExplainer(model, X_train, best_name, cfg)
    global_imp = explainer.global_importance(X_valid.sample(min(800, len(X_valid)), random_state=42))
    global_imp.to_csv(reports_dir / "shap_global_importance.csv", index=False)
    logger.info("top drivers: %s", ", ".join(global_imp["label"].head(5)))

    # ---------------- Phases 12-14: decisions on the test set ----------------
    banner("PHASES 12-14 — Scoring, limits and economics on held-out test set", logger)
    engine = DecisionEngine(best_thr.threshold, cfg)
    decisions = engine.decide(split.raw_test, p_test)
    decisions["actual_default"] = split.y_test.to_numpy()
    decisions.to_csv(reports_dir / "test_decisions.csv", index=False)

    report = full_report(split.y_test, p_test, split.raw_test, best_thr.threshold, econ)
    report["model"] = best_name
    report["calibration"] = cal_method
    report["n_features"] = len(selected)
    report["best_params"] = best_params
    report["policy_comparison"] = baselines.to_dict("records")
    report["decision_mix"] = decisions["decision"].value_counts().to_dict()
    report["band_mix"] = decisions["risk_band"].value_counts().to_dict()

    # The threshold study measures the cutoff in isolation. The deployed engine
    # applies four more gates on top of it, so the two approval rates differ and
    # reporting only the first would overstate how much the book actually grows.
    approved_e2e = decisions["decision"].str.startswith("APPROVE")
    report["end_to_end"] = {
        "cutoff_only_approval_rate": report["business"]["approval_rate"],
        "approval_rate": round(float(approved_e2e.mean()), 4),
        "declined_on_policy_knockout": int((decisions["policy_flags"] != "").sum()),
        "declined_in_very_high_band": int((decisions["risk_band"] == "Very High").sum()),
        "sanction_to_request_ratio": round(float(
            decisions.loc[approved_e2e, "recommended_amount"].sum()
            / decisions.loc[approved_e2e, "requested_amount"].sum()), 4),
        "binding_constraints": decisions.loc[approved_e2e, "binding_constraint"]
                                        .value_counts().to_dict(),
    }
    report["mean_recommended_amount"] = float(
        decisions.loc[approved_e2e, "recommended_amount"].mean())
    report["mean_recommended_rate"] = float(
        decisions.loc[approved_e2e, "recommended_rate"].mean())
    report["runtime_seconds"] = round(time.time() - started, 1)
    save_json(report, reports_dir / "final_report.json")

    deciles = decile_table(split.y_test, p_test)
    deciles.to_csv(reports_dir / "decile_table.csv", index=False)

    _log_summary(report, naive, decisions)

    # ---------------- persist bundle ----------------
    bundle = {
        "model": model,
        "model_name": best_name,
        "cleaner": cleaner,
        "features": selected,
        "encoded_columns": cols,
        "threshold": best_thr.threshold,
        "config": dict(cfg),
        "metrics": report,
        "global_importance": global_imp.to_dict("records"),
        "trained_at": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    path = models_dir / "loanwise_bundle.joblib"
    joblib.dump(bundle, path, compress=3)
    logger.info("bundle saved -> %s (%.1f MB)", path, path.stat().st_size / 1e6)
    return report


def _select_on_profit(fitted: dict, X_valid, split, cfg: Config):
    """
    Rank fitted models by the profit they would book at their own optimal
    cutoff. Two models with identical AUC can differ materially here, because
    profit depends on where the errors land, not how many there are.
    """
    econ = Economics.from_config(cfg)
    scores = {}
    for name, mdl in fitted.items():
        p = mdl.predict_proba(X_valid)[:, 1]
        res, _ = optimise(p, split.y_valid.to_numpy(), split.raw_valid["loan_amount"],
                          split.raw_valid["loan_int_rate"], split.raw_valid["loan_term_months"],
                          econ, grid=np.arange(0.02, 0.9, 0.02))
        scores[name] = res.profit_per_application
    for name, score in sorted(scores.items(), key=lambda kv: -kv[1]):
        logger.info("  %-20s profit/app ₹%.0f", name, score)
    winner = max(scores, key=scores.get)
    return winner, fitted[winner], scores[winner]


def _stratified_split(df: pd.DataFrame, cfg: Config, test_size: float):
    from sklearn.model_selection import train_test_split
    return train_test_split(df, test_size=test_size,
                            random_state=cfg.dotted("project.random_seed", 42),
                            stratify=df[cfg.dotted("project.target", "default")])


def _log_summary(report: dict, naive: dict, decisions: pd.DataFrame) -> None:
    s, b, e = report["statistical"], report["business"], report["end_to_end"]
    banner("RESULTS (held-out test set)", logger)
    logger.info("AUC %.4f | Gini %.3f | KS %.3f | calibration error %.4f",
                s["roc_auc"], s["gini"], s["ks"], s["calibration_error"])
    logger.info("cutoff alone approves %.1f%%; the full engine approves %.1f%% "
                "after band rules, policy knock-outs and the profitability guard",
                100 * e["cutoff_only_approval_rate"], 100 * e["approval_rate"])
    logger.info("book default rate %.2f%% (vs %.2f%% applied) | approved applicants "
                "receive %.0f%% of what they asked for",
                100 * b["portfolio_default_rate"], 100 * decisions["actual_default"].mean(),
                100 * e["sanction_to_request_ratio"])
    logger.info("profit ₹%s on ₹%s disbursed | ₹%.0f per application",
                f"{b['total_profit']:,.0f}", f"{b['disbursed']:,.0f}",
                b["profit_per_application"])
    logger.info("naive-0.50 cutoff would have earned %.1f%% less",
                abs(naive["uplift_pct"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="LoanWise training pipeline")
    parser.add_argument("--no-tune", action="store_true", help="skip Optuna search")
    parser.add_argument("--rows", type=int, default=None, help="override dataset size")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    run(cfg, tune_enabled=not args.no_tune if args.no_tune else None, rows=args.rows)


if __name__ == "__main__":
    main()

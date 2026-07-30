"""
Re-apply policy to an existing model — no retraining.

    python -m src.business.rescore

The model estimates *probability of default*. Everything after that — the
approval cutoff, the FOIR ceiling, the price, the exposure caps — is policy,
and policy changes far more often than a model does. A pricing committee that
moves the base rate by 50bp should not have to trigger a retrain, and must not:
retraining would change the PDs too, so nobody could tell which of the two
changes moved the portfolio.

This script reloads the saved bundle, reads config.yaml fresh, and regenerates
every decision artefact against the current policy. Same PDs, new decisions.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.business.decision import DecisionEngine
from src.business.economics import Economics
from src.data.clean import DataCleaner
from src.data.make_dataset import load_raw
from src.features.build_features import encode, feature_matrix
from src.models.train import make_splits
from src.utils.io import banner, get_logger, load_config, resolve, save_json

logger = get_logger("rescore")


def rescore(threshold: float | None = None) -> pd.DataFrame:
    import joblib

    cfg = load_config()                       # deliberately re-read from disk
    models_dir = resolve(cfg.dotted("paths.models"))
    reports_dir = resolve(cfg.dotted("paths.reports"))
    bundle_path = models_dir / "loanwise_bundle.joblib"
    if not bundle_path.exists():
        raise SystemExit("No trained bundle. Run `python -m src.pipeline` first.")

    bundle = joblib.load(bundle_path)
    banner(f"Re-scoring with {bundle['model_name']} under current policy", logger)

    raw = load_raw(cfg)
    cleaner = bundle["cleaner"]
    clean_all = cleaner.transform(raw)
    split = make_splits(clean_all, cfg)

    X_test, _ = encode(split.X_test, bundle["encoded_columns"])
    X_test = X_test[bundle["features"]]
    p_test = bundle["model"].predict_proba(X_test)[:, 1]

    cutoff = float(threshold if threshold is not None else bundle["threshold"])
    engine = DecisionEngine(cutoff, cfg)
    decisions = engine.decide(split.raw_test, p_test)
    decisions["actual_default"] = split.y_test.to_numpy()
    decisions.to_csv(reports_dir / "test_decisions.csv", index=False)

    approved = decisions["decision"].str.startswith("APPROVE")
    econ = Economics.from_config(cfg)
    summary = {
        "threshold": cutoff,
        "model": bundle["model_name"],
        "base_rate": cfg.dotted("pricing.base_rate"),
        "foir_cap": cfg.dotted("credit_limit.foir_cap"),
        "approval_rate": round(float(approved.mean()), 4),
        "decision_mix": decisions["decision"].value_counts().to_dict(),
        "band_mix": decisions["risk_band"].value_counts().to_dict(),
        "mean_offered_rate": round(float(decisions.loc[approved, "recommended_rate"].mean()), 4),
        "mean_sanctioned": round(float(decisions.loc[approved, "recommended_amount"].mean())),
        "sanction_to_request": round(float(
            decisions.loc[approved, "recommended_amount"].sum()
            / decisions.loc[approved, "requested_amount"].sum()), 4),
        "total_expected_profit": round(float(decisions["expected_profit"].sum())),
        "binding_constraints": decisions.loc[approved, "binding_constraint"]
                                        .value_counts().to_dict(),
        "policy_declines": int((decisions["policy_flags"] != "").sum()),
    }
    save_json(summary, reports_dir / "rescore_summary.json")

    logger.info("approval rate %.1f%% | mean offered rate %.2f%% | mean sanction ₹%s",
                100 * summary["approval_rate"], 100 * summary["mean_offered_rate"],
                f"{summary['mean_sanctioned']:,}")
    logger.info("applicants received %.1f%% of what they asked for",
                100 * summary["sanction_to_request"])
    logger.info("binding constraints: %s", summary["binding_constraints"])
    logger.info("declined on policy knock-outs: %d", summary["policy_declines"])
    return decisions


def sensitivity(param: str, values: list[float]) -> pd.DataFrame:
    """
    Sweep one policy dial and show what it does to the book.

        python -m src.business.rescore --sweep pricing.base_rate 0.10 0.115 0.13

    This is the conversation a pricing committee actually wants to have, and it
    needs no retraining because none of these dials touch the PD model.
    """
    import copy
    import joblib

    cfg = load_config()
    bundle = joblib.load(resolve(cfg.dotted("paths.models")) / "loanwise_bundle.joblib")
    raw = load_raw(cfg)
    clean_all = bundle["cleaner"].transform(raw)
    split = make_splits(clean_all, cfg)
    X_test, _ = encode(split.X_test, bundle["encoded_columns"])
    p_test = bundle["model"].predict_proba(X_test[bundle["features"]])[:, 1]
    y_test = split.y_test.to_numpy()

    section, key = param.split(".")
    rows = []
    for value in values:
        trial_cfg = copy.deepcopy(cfg)
        trial_cfg[section][key] = value
        engine = DecisionEngine(float(bundle["threshold"]), trial_cfg)
        dec = engine.decide(split.raw_test, p_test)
        approved = dec["decision"].str.startswith("APPROVE")
        rows.append({
            param: value,
            "approval_rate": round(float(approved.mean()), 4),
            "book_default_rate": round(float(y_test[approved].mean()), 4) if approved.any() else 0,
            "mean_offered_rate": round(float(dec.loc[approved, "recommended_rate"].mean()), 4),
            "mean_sanctioned": round(float(dec.loc[approved, "recommended_amount"].mean())),
            "total_expected_profit": round(float(dec["expected_profit"].sum())),
        })
    out = pd.DataFrame(rows)
    logger.info("sensitivity to %s:\n%s", param, out.to_string(index=False))
    out.to_csv(resolve(cfg.dotted("paths.reports")) / f"sensitivity_{key}.csv", index=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-apply policy without retraining")
    parser.add_argument("--threshold", type=float, default=None,
                        help="override the approval cutoff")
    parser.add_argument("--sweep", nargs="+", default=None,
                        metavar=("PARAM", "VALUE"),
                        help="e.g. --sweep pricing.base_rate 0.10 0.115 0.13")
    args = parser.parse_args()

    if args.sweep:
        sensitivity(args.sweep[0], [float(v) for v in args.sweep[1:]])
    else:
        rescore(args.threshold)


if __name__ == "__main__":
    main()

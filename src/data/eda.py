"""
Phase 4 — Exploratory data analysis.

    python -m src.data.eda

Writes figures to artifacts/figures/ and a machine-readable summary of the
findings to artifacts/reports/eda_findings.json.

EDA here is not a gallery of plots. Each question below exists because its
answer changes a later decision: which features to engineer, whether the
classes need rebalancing, and which variables an underwriter will expect to
see in the reason codes.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data.clean import DataCleaner
from src.data.make_dataset import load_raw
from src.features.build_features import build
from src.utils.io import Config, get_logger, load_config, resolve, save_json

logger = get_logger("eda")

INK = "#14181C"
GREEN = "#1B4D3E"
CLAY = "#A6432F"
PAPER = "#FBFAF7"
PALETTE = [GREEN, CLAY, "#B8860B", "#4E7A5E", "#7A6A57", "#2E5E7E"]


def _style() -> None:
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        "figure.facecolor": PAPER, "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#D8D3C7", "grid.color": "#EFEBE2",
        "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK,
        "axes.titlesize": 12, "axes.titleweight": "600",
        "font.size": 10, "savefig.bbox": "tight", "savefig.dpi": 130,
    })


def _save(fig: plt.Figure, name: str, figures_dir) -> None:
    path = figures_dir / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    logger.info("figure -> %s", path.name)


def run(cfg: Config | None = None) -> dict:
    cfg = cfg or load_config()
    _style()
    figures_dir = resolve(cfg.dotted("paths.figures"))
    reports_dir = resolve(cfg.dotted("paths.reports"))
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    raw = load_raw(cfg)
    df = build(DataCleaner(cfg).fit_transform(raw), cfg)
    target = cfg.dotted("project.target", "default")
    findings: dict = {"rows": len(df), "default_rate": round(float(df[target].mean()), 4)}

    # ---------------------------------------------------------------- 1
    # Q: how imbalanced is the target, and does that force a Phase 7 decision?
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    counts = df[target].value_counts().sort_index()
    axes[0].bar(["Repaid", "Defaulted"], counts.values, color=[GREEN, CLAY], width=0.55)
    for i, v in enumerate(counts.values):
        axes[0].text(i, v, f"{v:,}\n({v / len(df):.1%})", ha="center", va="bottom", fontsize=10)
    axes[0].set_title("Class balance")
    axes[0].set_ylim(0, counts.max() * 1.22)

    axes[1].hist(df.loc[df[target] == 0, "credit_score"], bins=40, alpha=0.75,
                 color=GREEN, label="Repaid", density=True)
    axes[1].hist(df.loc[df[target] == 1, "credit_score"], bins=40, alpha=0.75,
                 color=CLAY, label="Defaulted", density=True)
    axes[1].set_title("Bureau score by outcome")
    axes[1].set_xlabel("credit score")
    axes[1].legend(frameon=False)
    fig.suptitle("Who defaults — the headline split", y=1.03, fontsize=13, fontweight="600")
    _save(fig, "01_target_and_score", figures_dir)

    # ---------------------------------------------------------------- 2
    # Q: which categorical segments carry the risk? -> drives feature encoding
    seg_cols = ["occupation", "loan_purpose", "home_ownership", "age_group",
                "job_tenure_bucket", "score_band"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    segment_rates = {}
    for ax, col in zip(axes.ravel(), seg_cols):
        rates = df.groupby(col, observed=True)[target].agg(["mean", "size"])
        rates = rates.sort_values("mean", ascending=False)
        segment_rates[col] = {k: round(float(v), 4) for k, v in rates["mean"].items()}
        ax.barh(rates.index.astype(str), rates["mean"] * 100, color=GREEN, height=0.62)
        ax.axvline(df[target].mean() * 100, color=CLAY, ls="--", lw=1.2)
        ax.set_title(col.replace("_", " ").title())
        ax.set_xlabel("default rate (%)")
        ax.invert_yaxis()
    fig.suptitle("Default rate by segment (dashed line = portfolio average)",
                 y=1.01, fontsize=13, fontweight="600")
    fig.tight_layout()
    _save(fig, "02_default_by_segment", figures_dir)
    findings["default_rate_by_segment"] = segment_rates

    # ---------------------------------------------------------------- 3
    # Q: do the engineered affordability ratios separate the classes better
    #    than the raw inputs they came from? -> justifies Phase 5
    pairs = [("person_income", "monthly_income"), ("monthly_debt", "debt_to_income"),
             ("loan_amount", "loan_to_income"), ("emi", "total_obligation_ratio")]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for idx, (rawc, engc) in enumerate(pairs):
        for row, col in enumerate([rawc, engc]):
            ax = axes[row, idx]
            data = df[col].clip(df[col].quantile(0.005), df[col].quantile(0.995))
            for outcome, colour, label in [(0, GREEN, "Repaid"), (1, CLAY, "Defaulted")]:
                sns.kdeplot(data[df[target] == outcome], ax=ax, color=colour,
                            fill=True, alpha=0.28, linewidth=1.4, label=label)
            ax.set_title(("raw · " if row == 0 else "engineered · ") + col, fontsize=10)
            ax.set_ylabel("")
            ax.set_xlabel("")
            if idx == 0 and row == 0:
                ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Raw inputs (top) vs engineered ratios (bottom) — separation improves",
                 y=1.01, fontsize=13, fontweight="600")
    fig.tight_layout()
    _save(fig, "03_raw_vs_engineered", figures_dir)

    # ---------------------------------------------------------------- 4
    # Q: which numeric drivers correlate with default, and with each other?
    #    -> feeds the correlation pruning in Phase 6
    numeric = ["debt_to_income", "emi_burden", "total_obligation_ratio", "loan_to_income",
               "credit_utilization", "credit_score", "delinquency_index", "employment_length",
               "income_stability", "person_income", "manual_risk_index", "person_age",
               "num_existing_loans", "enquiries_6m", target]
    corr = df[numeric].corr()
    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, cmap="RdYlGn_r", center=0, annot=True, fmt=".2f",
                annot_kws={"size": 7.5}, cbar_kws={"shrink": 0.7}, ax=ax, linewidths=0.4,
                linecolor="#FFFFFF")
    ax.set_title("Correlation matrix — redundancy and target signal", pad=12)
    _save(fig, "04_correlation_matrix", figures_dir)
    findings["correlation_with_target"] = {
        k: round(float(v), 4) for k, v in
        corr[target].drop(target).sort_values(key=abs, ascending=False).items()}

    # ---------------------------------------------------------------- 5
    # Q: is risk conditional? -> the answer decides whether trees can beat a GLM
    df["_dti_band"] = pd.cut(df["total_obligation_ratio"], [0, 0.3, 0.45, 0.6, 10],
                             labels=["<30%", "30-45%", "45-60%", "60%+"])
    pivot = df.pivot_table(index="_dti_band", columns="job_tenure_bucket",
                           values=target, aggfunc="mean", observed=True)
    pivot = pivot.reindex(columns=["<1y", "1-3y", "3-7y", "7y+"])
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    sns.heatmap(pivot * 100, annot=True, fmt=".1f", cmap="RdYlGn_r", ax=axes[0],
                cbar_kws={"label": "default rate (%)"}, linewidths=0.5, linecolor="#FFF")
    axes[0].set_title("Obligation ratio × job tenure")
    axes[0].set_xlabel("years in job")
    axes[0].set_ylabel("total EMIs / income")

    df["_util_band"] = pd.cut(df["credit_utilization"], [0, 0.3, 0.6, 0.8, 3],
                              labels=["<30%", "30-60%", "60-80%", "80%+"])
    df["_hist_band"] = pd.cut(df["credit_history_years"], [-0.01, 3, 7, 12, 100],
                              labels=["<3y", "3-7y", "7-12y", "12y+"])
    pivot2 = df.pivot_table(index="_util_band", columns="_hist_band", values=target,
                            aggfunc="mean", observed=True)
    sns.heatmap(pivot2 * 100, annot=True, fmt=".1f", cmap="RdYlGn_r", ax=axes[1],
                cbar_kws={"label": "default rate (%)"}, linewidths=0.5, linecolor="#FFF")
    axes[1].set_title("Revolving utilisation × length of credit history")
    axes[1].set_xlabel("credit history")
    axes[1].set_ylabel("utilisation")
    fig.suptitle("Risk is conditional, not additive — the case for tree models",
                 y=1.02, fontsize=13, fontweight="600")
    fig.tight_layout()
    _save(fig, "05_interactions", figures_dir)

    interaction = {
        "high_obligation_new_job": float(pivot.loc["60%+", "<1y"]) if "60%+" in pivot.index else None,
        "high_obligation_tenured": float(pivot.loc["60%+", "7y+"]) if "60%+" in pivot.index else None,
    }
    findings["interaction_evidence"] = {k: (round(v, 4) if v is not None else None)
                                        for k, v in interaction.items()}

    # ---------------------------------------------------------------- 6
    # Q: how much money is at stake per applicant? -> sets up Phase 14
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].hist(df["loan_amount"] / 1e5, bins=45, color=GREEN, alpha=0.85)
    axes[0].set_title("Loan size (₹ lakh)")
    axes[1].hist(df["loan_int_rate"] * 100, bins=40, color=GREEN, alpha=0.85)
    axes[1].set_title("Quoted rate (%)")
    sns.boxplot(data=df, x=target, y="total_obligation_ratio", ax=axes[2],
                palette=[GREEN, CLAY], hue=target, legend=False, fliersize=1)
    axes[2].set_ylim(0, 1.6)
    axes[2].set_xticks([0, 1])
    axes[2].set_xticklabels(["Repaid", "Defaulted"])
    axes[2].set_title("Total obligation ratio by outcome")
    axes[2].set_xlabel("")
    fig.suptitle("Exposure profile — what a wrong decision costs",
                 y=1.03, fontsize=13, fontweight="600")
    fig.tight_layout()
    _save(fig, "06_exposure_profile", figures_dir)

    findings["median_loan_amount"] = float(df["loan_amount"].median())
    findings["median_obligation_ratio_repaid"] = round(
        float(df.loc[df[target] == 0, "total_obligation_ratio"].median()), 4)
    findings["median_obligation_ratio_defaulted"] = round(
        float(df.loc[df[target] == 1, "total_obligation_ratio"].median()), 4)

    save_json(findings, reports_dir / "eda_findings.json")
    _log_takeaways(findings)
    return findings


def _log_takeaways(f: dict) -> None:
    logger.info("=" * 68)
    logger.info("EDA TAKEAWAYS")
    logger.info("=" * 68)
    logger.info("1. %.1f%% of applicants default — imbalanced, so Phase 7 rebalancing "
                "and PR-AUC/KS rather than accuracy.", 100 * f["default_rate"])
    top = list(f["correlation_with_target"].items())[:4]
    logger.info("2. Strongest linear signals: %s",
                ", ".join(f"{k} ({v:+.2f})" for k, v in top))
    ie = f.get("interaction_evidence", {})
    if ie.get("high_obligation_new_job") and ie.get("high_obligation_tenured"):
        logger.info("3. Risk is conditional: at 60%%+ obligation ratio, a sub-1-year "
                    "tenure defaults at %.1f%% vs %.1f%% for 7y+ — additive models "
                    "will miss this.", 100 * ie["high_obligation_new_job"],
                    100 * ie["high_obligation_tenured"])
    logger.info("4. Median obligation ratio: %.0f%% (repaid) vs %.0f%% (defaulted) — "
                "affordability is the single most actionable lever.",
                100 * f["median_obligation_ratio_repaid"],
                100 * f["median_obligation_ratio_defaulted"])


if __name__ == "__main__":
    run()

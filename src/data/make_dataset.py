"""
Phase 2 — Data collection.

The public datasets named in the brief (Home Credit, LendingClub, Give Me Some
Credit, German Credit) all sit behind Kaggle/UCI logins, so this module ships a
generator that produces a dataset with the same *shape* and the same causal
structure: income, obligations, bureau history and loan structure jointly drive
a latent creditworthiness, which drives a default draw.

Swap in a real file at any time -- `load_raw()` reads whatever CSV is at
`paths.raw`, so downstream phases never know the difference. See
`docs/using-real-data` notes in the README.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.io import Config, ensure_dir, get_logger, load_config, resolve

logger = get_logger(__name__)

OCCUPATIONS = ["Salaried-Govt", "Salaried-Private", "Self-Employed", "Business-Owner", "Freelancer"]
OCC_P = [0.14, 0.44, 0.20, 0.13, 0.09]
# income multiplier and instability by occupation
OCC_INCOME = {"Salaried-Govt": 1.00, "Salaried-Private": 1.15, "Self-Employed": 1.05,
              "Business-Owner": 1.35, "Freelancer": 0.80}
OCC_RISK = {"Salaried-Govt": -0.35, "Salaried-Private": -0.10, "Self-Employed": 0.20,
            "Business-Owner": 0.15, "Freelancer": 0.45}

PURPOSES = ["Home Renovation", "Education", "Medical", "Debt Consolidation",
            "Vehicle", "Business", "Wedding", "Personal"]
PURPOSE_P = [0.13, 0.11, 0.12, 0.17, 0.14, 0.10, 0.08, 0.15]
PURPOSE_RISK = {"Home Renovation": -0.20, "Education": -0.10, "Medical": 0.15,
                "Debt Consolidation": 0.55, "Vehicle": -0.15, "Business": 0.30,
                "Wedding": 0.25, "Personal": 0.20}

HOME = ["Own", "Mortgage", "Rent", "Family"]
HOME_P = [0.22, 0.26, 0.38, 0.14]
HOME_RISK = {"Own": -0.30, "Mortgage": -0.10, "Rent": 0.20, "Family": 0.05}


def _lognormal_income(rng: np.random.Generator, n: int, age: np.ndarray,
                      occupation: np.ndarray) -> np.ndarray:
    """Annual income in INR: rises with age, shaped by occupation, heavy right tail."""
    base = rng.lognormal(mean=13.15, sigma=0.55, size=n)          # median ~ 5.1L
    age_lift = 1 + 0.022 * np.clip(age - 24, 0, 26)
    occ_lift = np.array([OCC_INCOME[o] for o in occupation])
    income = base * age_lift * occ_lift
    return np.clip(income, 90_000, 9_000_000)


def _emi(principal: np.ndarray, annual_rate: np.ndarray, months: np.ndarray) -> np.ndarray:
    """Standard amortising EMI."""
    r = annual_rate / 12.0
    factor = (1 + r) ** months
    return principal * r * factor / (factor - 1)


def generate(cfg: Config | None = None, n: int | None = None, seed: int | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    n = int(n or cfg.dotted("data.n_samples", 30000))
    rng = np.random.default_rng(seed if seed is not None else cfg.dotted("project.random_seed", 42))

    # ---------------- demographics ----------------
    age = np.clip(rng.gamma(shape=9.0, scale=3.6, size=n) + 19, 21, 74).round().astype(int)
    occupation = rng.choice(OCCUPATIONS, size=n, p=OCC_P)
    income = _lognormal_income(rng, n, age, occupation)
    max_emp = np.clip(age - 21, 0, None)
    employment_length = np.minimum(rng.gamma(2.2, 2.6, size=n), max_emp).round(1)
    home_ownership = rng.choice(HOME, size=n, p=HOME_P)
    city_tier = rng.choice([1, 2, 3], size=n, p=[0.42, 0.34, 0.24])
    dependents = rng.poisson(1.1, size=n).clip(0, 6)

    # ---------------- bureau history ----------------
    credit_history_years = np.clip(rng.gamma(2.6, 2.2, size=n), 0, age - 20).round(1)
    # credit score correlates with history, income and (negatively) with utilisation
    utilisation = np.clip(rng.beta(2.1, 3.4, size=n) + rng.normal(0, 0.06, n), 0.01, 1.35)
    prev_defaults = rng.choice([0, 1, 2, 3], size=n, p=[0.82, 0.12, 0.045, 0.015])
    late_payments_12m = rng.poisson(0.45 + 0.9 * prev_defaults, size=n).clip(0, 12)
    enquiries_6m = rng.poisson(1.3, size=n).clip(0, 15)
    num_existing_loans = rng.poisson(1.15, size=n).clip(0, 8)

    score_latent = (
        665
        + 20 * np.log1p(credit_history_years)
        - 62 * prev_defaults
        - 11 * late_payments_12m
        - 95 * np.clip(utilisation - 0.3, 0, None)
        - 6 * enquiries_6m
        + 18 * np.log1p(income / 500_000)
        + rng.normal(0, 42, n)
    )
    credit_score = np.clip(score_latent, 300, 900).round().astype(int)

    total_credit_limit = np.clip(income * rng.uniform(0.15, 0.9, n), 20_000, 4_000_000)
    monthly_debt = np.clip(
        total_credit_limit * utilisation / 24 + num_existing_loans * income / 12 * rng.uniform(0.02, 0.11, n),
        0, income / 12 * 0.85,
    )

    # ---------------- loan structure ----------------
    loan_term_months = rng.choice([12, 24, 36, 48, 60, 72, 84], size=n,
                                  p=[0.08, 0.16, 0.28, 0.20, 0.16, 0.07, 0.05])
    ask_ratio = np.clip(rng.gamma(2.6, 0.26, size=n), 0.05, 3.2)     # multiple of annual income
    loan_amount = np.clip(income * ask_ratio, 50_000, 5_000_000).round(-3)
    loan_purpose = rng.choice(PURPOSES, size=n, p=PURPOSE_P)

    # rate the applicant was quoted historically (bureau-driven, noisy)
    loan_int_rate = np.clip(
        0.245 - 0.00016 * (credit_score - 300) + 0.004 * prev_defaults + rng.normal(0, 0.012, n),
        0.085, 0.28,
    ).round(4)

    emi = _emi(loan_amount, loan_int_rate, loan_term_months)
    monthly_income = income / 12
    dti = (monthly_debt + emi) / monthly_income
    lti = loan_amount / income

    # ---------------- latent default process ----------------
    # Main effects, then interactions. The interactions matter: without them the
    # log-odds are linear in the engineered features and a logistic regression
    # is unbeatable by construction, which would make the model bake-off a
    # rigged comparison. Real credit risk is full of conditional effects — a
    # stretched debt ratio is far more dangerous on a thin file than on a
    # fifteen-year one — so those belong in the data-generating process.
    thin_file = (credit_history_years < 3).astype(float)
    new_job = (employment_length < 2).astype(float)
    stretched = np.clip(dti - 0.40, 0, None)
    maxed_out = (utilisation > 0.80).astype(float)
    prime = ((credit_score > 750) & (employment_length > 8)).astype(float)

    logit = (
        -2.35
        + 2.35 * np.clip(dti - 0.35, 0, None)
        + 0.42 * np.clip(lti - 1.0, 0, None)
        - 0.0052 * (credit_score - 650)
        + 0.63 * prev_defaults
        + 0.085 * late_payments_12m
        + 0.95 * np.clip(utilisation - 0.55, 0, None)
        - 0.055 * np.minimum(employment_length, 12)
        - 0.28 * np.log1p(income / 400_000)
        + 0.055 * enquiries_6m
        + np.array([OCC_RISK[o] for o in occupation])
        + np.array([PURPOSE_RISK[p] for p in loan_purpose])
        + np.array([HOME_RISK[h] for h in home_ownership])
        + 0.012 * (loan_term_months - 36) / 12
        + 0.09 * dependents
        - 0.014 * np.clip(age - 24, 0, 30)
        # --- interactions ---
        + 1.60 * stretched * new_job              # over-extended and newly employed
        + 0.90 * maxed_out * thin_file            # revolving maxed on a short history
        + 0.30 * (np.array([p == "Debt Consolidation" for p in loan_purpose], dtype=float)
                  * np.clip(num_existing_loans - 2, 0, None))
        - 0.55 * prime                            # clean, tenured files are safer than linear
        + 0.75 * thin_file * np.clip(lti - 1.5, 0, None)
        + rng.normal(0, 0.80, n)                  # irreducible noise -> realistic AUC ceiling
    )
    pd_true = 1 / (1 + np.exp(-logit))
    default = rng.binomial(1, pd_true)

    df = pd.DataFrame({
        "application_id": [f"APP{100000 + i}" for i in range(n)],
        "person_age": age,
        "person_income": income.round(0),
        "occupation": occupation,
        "employment_length": employment_length,
        "home_ownership": home_ownership,
        "city_tier": city_tier,
        "dependents": dependents,
        "loan_amount": loan_amount,
        "loan_int_rate": loan_int_rate,
        "loan_purpose": loan_purpose,
        "loan_term_months": loan_term_months,
        "credit_score": credit_score,
        "credit_history_years": credit_history_years,
        "prev_defaults": prev_defaults,
        "late_payments_12m": late_payments_12m,
        "num_existing_loans": num_existing_loans,
        "enquiries_6m": enquiries_6m,
        "monthly_debt": monthly_debt.round(0),
        "total_credit_limit": total_credit_limit.round(0),
        "credit_utilization": utilisation.round(4),
        "default": default.astype(int),
    })
    return df


def _inject_dirt(df: pd.DataFrame, cfg: Config, rng: np.random.Generator) -> pd.DataFrame:
    """Real applications arrive dirty. Make Phase 3 earn its place."""
    df = df.copy()
    n = len(df)

    miss_rate = cfg.dotted("data.inject_missing_rate", 0.06)
    for col in ["person_income", "employment_length", "credit_score", "credit_utilization",
                "occupation", "home_ownership", "monthly_debt", "credit_history_years"]:
        idx = rng.choice(n, size=int(n * miss_rate * rng.uniform(0.4, 1.0)), replace=False)
        df.loc[df.index[idx], col] = np.nan

    # impossible values a rules engine should catch
    out_rate = cfg.dotted("data.inject_outlier_rate", 0.005)
    k = max(1, int(n * out_rate))
    df.loc[df.index[rng.choice(n, k, replace=False)], "person_age"] = rng.integers(115, 145, k)
    df.loc[df.index[rng.choice(n, k, replace=False)], "person_income"] = -1 * rng.integers(1, 90000, k)
    df.loc[df.index[rng.choice(n, k, replace=False)], "employment_length"] = rng.integers(60, 90, k)
    df.loc[df.index[rng.choice(n, k, replace=False)], "credit_score"] = rng.integers(901, 1200, k)

    # duplicated submissions
    dup_rate = cfg.dotted("data.inject_duplicate_rate", 0.01)
    dups = df.sample(frac=dup_rate, random_state=7)
    df = pd.concat([df, dups], ignore_index=True)
    return df.sample(frac=1.0, random_state=11).reset_index(drop=True)


def build_raw(cfg: Config | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    rng = np.random.default_rng(cfg.dotted("project.random_seed", 42) + 1)
    df = generate(cfg)
    df = _inject_dirt(df, cfg, rng)
    out = ensure_dir(cfg.dotted("paths.raw"))
    df.to_csv(out, index=False)
    logger.info("raw dataset -> %s  rows=%d  default_rate=%.2f%%",
                out, len(df), 100 * df["default"].mean())
    return df


def load_raw(cfg: Config | None = None, force: bool = False) -> pd.DataFrame:
    """
    Read the raw file, generating it on first run.

    Regenerates when the cached file no longer matches the configured size —
    otherwise `--rows 5000` leaves a stale 30k CSV in place and every later run
    silently trains on the wrong dataset.
    """
    cfg = cfg or load_config()
    path = resolve(cfg.dotted("paths.raw"))
    if force or not path.exists():
        return build_raw(cfg)
    df = pd.read_csv(path)
    expected = int(cfg.dotted("data.n_samples", 30000))
    dup = cfg.dotted("data.inject_duplicate_rate", 0.01)
    if abs(len(df) - expected * (1 + dup)) > max(50, 0.02 * expected):
        logger.info("cached dataset has %d rows but config asks for ~%d — regenerating",
                    len(df), expected)
        return build_raw(cfg)
    return df


if __name__ == "__main__":
    build_raw()

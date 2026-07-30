# LoanWise — Risk-Based Loan Approval & Credit Limit Recommendation

An underwriting system, not a default classifier.

Most credit-risk projects stop at *"will this customer default? yes / no"*. That
output cannot actually be used by a lender, because it answers none of the four
questions a credit committee asks:

1. Should we approve this?
2. If so, **how much** should we lend?
3. **What rate** does that risk justify?
4. **Why** — in words we can put in a letter to the applicant?

LoanWise answers all four, and picks its approval cutoff by maximising portfolio
profit rather than accuracy.

```
                       ┌──────────────┐
  application ────────►│  PD model    │────► probability of default
                       └──────┬───────┘
                              │
      ┌───────────────────────┼───────────────────────┐
      ▼                       ▼                       ▼
 ┌──────────┐          ┌─────────────┐         ┌─────────────┐
 │  Risk    │          │  Unit       │         │   SHAP      │
 │  score   │          │  economics  │         │ reason      │
 │  & band  │          │ PD·EAD·LGD  │         │ codes       │
 └────┬─────┘          └──────┬──────┘         └──────┬──────┘
      │                       │                       │
      └───────────┬───────────┴───────────┬───────────┘
                  ▼                       ▼
          ┌───────────────┐      ┌────────────────┐
          │ Credit limit  │      │ Risk-based     │
          │ (risk∧FOIR∧   │      │ price          │
          │  policy)      │      │                │
          └───────┬───────┘      └────────┬───────┘
                  └────────────┬──────────┘
                               ▼
                    APPROVE ₹6,50,000 @ 11.8%
                    expected profit ₹82,000
                    ✔ stable employment  ✔ low debt ratio
```

---

## Quickstart

```bash
pip install -r requirements.txt

python -m src.data.eda        # Phase 4  — figures + findings
python -m src.pipeline        # Phases 2-14 — trains everything (~8 min)
pytest tests/ -q              # 50 tests

uvicorn api.main:app --port 8000     # http://localhost:8000/docs
streamlit run dashboard/app.py       # http://localhost:8501
```

Or `make all`. Or `docker compose up --build`, which trains once and serves both
the API and the dashboard from a shared volume.

To skip the hyperparameter search: `python -m src.pipeline --no-tune` (~1 min).

---

## Results

Held-out test set (6,000 applications), never touched during training, calibration
or threshold selection. Winner: **XGBoost**, isotonic-calibrated, 40 features.
Full run ~4.5 minutes; regenerates on every `python -m src.pipeline`.

| Statistical | | Business (end to end) | |
|---|---|---|---|
| ROC AUC | **0.750** | Approval rate | **70.9%** |
| Gini | 0.501 | Book default rate | **9.8%** (vs 13.5% applied) |
| KS | 0.390 | Profit per application | **₹65,901** |
| Brier | 0.101 | Applicants get of what they asked | 86.0% |
| Calibration error | **0.007** | Good customers declined | 305 (5.9% of good files) |

Top decile of risk defaults at 47.0% against a 13.5% base rate — **3.5× lift**, and
the bottom decile at 3.7%. Default rates rise monotonically across bands, which is
the first thing to check and the first thing to fail if a scorecard is broken.

### The threshold result

The central claim: 0.50 is an artefact of textbooks, not a business decision.
Six policies on the same validation set (`artifacts/reports/policy_comparison.csv`):

| policy | approval rate | book default rate | profit / application | vs no model |
|---|---|---|---|---|
| `breakeven_pd` — approve while this loan's E[profit] > 0 | 79.1% | 8.95% | **₹72,045** | +₹136.0M |
| `profit_optimised` — single cutoff at PD ≤ 0.24 | 89.4% | 9.40% | ₹67,502 | +₹108.7M |
| `max_f1` — what a pure ML workflow picks | 86.4% | 8.92% | ₹66,473 | +₹102.5M |
| `max_accuracy` | 94.9% | 10.80% | ₹64,073 | +₹88.1M |
| `naive_0.50` | 96.4% | 11.41% | ₹62,168 | +₹76.7M |
| `approve_all` — no model at all | 100% | 13.48% | ₹49,386 | — |

Two findings that cut against the usual pitch:

- **The per-loan expected-value rule beats every global cutoff** (₹72,045 vs
  ₹67,502). A ₹50L loan over 84 months needs a cleaner file than a ₹80k loan over
  12 months, so a single PD bar is the wrong shape. `DecisionEngine` applies both:
  the cutoff *and* a per-application profitability guard.
- **The uplift over the naive cutoff is 8.6%, not the 40% these projects usually
  advertise.** Against a *properly calibrated* model, 0.50 is a lax cutoff rather
  than a wrong one, so the damage shows up as credit losses on the tail rather
  than as mass misclassification. Headline numbers much larger than this almost
  always come from comparing against an uncalibrated baseline.

### Two approval rates, and why they differ

The threshold study measures the cutoff **in isolation** (90.3% approved). The
deployed engine applies four more gates, landing at **70.9%**:

| gate | effect |
|---|---|
| PD cutoff (PD ≤ 0.24) | 90.3% pass |
| Very High risk band | 313 declined |
| Policy knock-outs (age, income floor, prior defaults, score) | 448 declined |
| Expected-profit guard | declines loans the price cannot cover |
| FOIR affordability cap | trims sanctions, doesn't decline |

Of approved applicants, exposure was bound by risk appetite for 3,056, by
affordability for 1,165, and by the absolute cap for 35. Reporting only the
cutoff-level number would overstate how much the book actually grows.

### Calibration is load-bearing

Class weighting and SMOTE deliberately distort the base rate, so a rebalanced
model's output is a **ranking, not a probability** — and every rupee downstream is
computed *from* that probability.

Skipping calibration gave an expected calibration error of **0.281** and drove the
"optimal" cutoff to a meaningless PD ≤ 0.77. After isotonic calibration on a
held-out slice: **0.007** on test, and the cutoff landed at 0.24, next to the
actuarial breakeven where it belongs. This is the highest-impact step in the
pipeline and the one most often missing from comparable projects.

### Tuning changed the winner

| model | AUC (default params) | AUC (tuned) | profit / application |
|---|---|---|---|
| logistic_regression | 0.7637 | 0.7636 | ₹67,481 |
| random_forest | 0.7536 | 0.7558 | ₹66,506 |
| **xgboost** | 0.7377 *(4th)* | **0.7570** | **₹67,499** |

XGBoost ranked **fourth** on default hyperparameters — 500 trees at depth 5 was
badly overfitting — and Optuna moved it to 200 trees at depth 3 with heavy
regularisation. Had the pipeline tuned only the top two by AUC, the eventual
winner would never have been tuned at all. That is why `_tuning_contenders`
selects the best model **from each family** rather than the top-N overall.

### Policy changes need no retraining

The model estimates PD. The cutoff, FOIR ceiling, price and exposure caps are
*policy*, and policy changes far more often. `src/business/rescore.py` re-applies
current config to the saved model:

```bash
python -m src.business.rescore --sweep credit_limit.foir_cap 0.40 0.45 0.50 0.55
```

| FOIR cap | approval rate | book default rate | mean sanction | expected profit |
|---|---|---|---|---|
| 40% | 66.5% | 8.73% | ₹5,03,482 | ₹138.6M |
| 45% | 69.4% | 8.82% | ₹5,38,632 | ₹155.9M |
| 50% | 70.9% | 8.95% | ₹5,68,033 | ₹168.8M |
| 55% | 71.9% | 8.97% | ₹5,90,343 | ₹178.2M |

That is the conversation a credit policy committee actually wants to have, and
retraining for it would be actively wrong — it would move the PDs at the same
time, leaving nobody able to say which change moved the portfolio.

## The 17 phases

| Phase | Where | Notes |
|---|---|---|
| 1 · Business understanding | `config/config.yaml` → `economics`, `pricing`, `policy` | Every contestable assumption is a config value, not a magic number |
| 2 · Data collection | `src/data/make_dataset.py` | Generator with real causal structure; swap in a public dataset by pointing `paths.raw` at it |
| 3 · Cleaning | `src/data/clean.py` | Validity rules → imputation → outlier caps, fit on train only |
| 4 · EDA | `src/data/eda.py` | 6 figures + `eda_findings.json` |
| 5 · Feature engineering | `src/features/build_features.py` | ~70 underwriter-legible ratios |
| 6 · Feature selection | `src/models/train.py::select_features` | Variance → correlation → mutual information |
| 7 · Class imbalance | `src/models/zoo.py` | Class weights / SMOTE / ADASYN, applied **inside** the CV fold |
| 8 · Model building | `src/models/zoo.py`, `train_candidates` | LR, decision tree, RF, XGBoost, LightGBM (CatBoost optional) |
| 9 · Tuning | `src/models/tune.py` | Optuna, objective = **profit per application** |
| 10 · Threshold optimisation | `src/business/threshold.py` | Full profit curve + six-policy comparison |
| 11 · Explainable AI | `src/explain/shap_explainer.py` | SHAP + a phrase book that renders adverse-action reasons |
| 12 · Risk score | `src/business/decision.py::risk_score` | Linear (per brief) or log-odds scorecard scaling |
| 13 · Credit limit | `src/business/decision.py::recommend_limit` | Risk ∧ affordability ∧ policy, reporting which one bound |
| 14 · Profit calculator | `src/business/economics.py` | Explicit PD · EAD · LGD · NIM |
| 15 · API | `api/main.py` | FastAPI, 8 endpoints |
| 16 · Dashboard | `dashboard/app.py` | Streamlit underwriting desk |
| 17 · Deployment | `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml` | CI trains a model and **fails the build if AUC or calibration regress** |
| — · Policy reload | `src/business/rescore.py` | Re-apply policy and sweep dials without retraining |

---

## Design decisions worth defending in a viva

**Split discipline.** Train 60% / validation 20% / test 20%. The validation fold
does four jobs — model selection, calibration, threshold choice, policy comparison
— and the test set is touched exactly once, at the end. Choosing the threshold on
the test set is the most common way these projects quietly overstate themselves.

**Calibration method chosen on held-out data.** Isotonic regression can score a
perfect calibration error on its own fitting data, so judging it there would pick
it every time regardless of merit. `pick_calibration` splits the validation fold
again to make the comparison honest.

**Resampling inside the fold.** SMOTE before splitting leaks synthetic minority
points into validation and inflates every number reported afterwards. The samplers
live inside an `imblearn` pipeline so cross-validation resamples per fold.

**One representative per model family gets tuned.** The bake-off runs on default
hyperparameters, which flatter whichever family those defaults suit — logistic
regression has almost nothing to get wrong, while a booster shipped at 500 trees
is usually overfitting. Ranking on that and tuning only the top two would
eliminate an untuned booster before it ever got a fair trial.

**Policy knock-outs run before the model.** If an applicant fails a hard rule, the
model's opinion is irrelevant and the response says so. Auditors ask about this.

**The decision engine refuses to book a loss-making loan** even when the PD is
under the cutoff, because the cutoff is a portfolio-level heuristic and expected
profit is the actual objective.

**Feature engineering is row-local.** No group statistics, so the same function
serves a 30,000-row training set and a single application hitting the API. A test
asserts the two paths agree.

---

## API

```bash
curl -X POST http://localhost:8000/recommend \
  -H 'Content-Type: application/json' \
  -d '{"person_age":34,"person_income":900000,"employment_length":6,
       "loan_amount":650000,"loan_term_months":36,"credit_score":762,
       "monthly_debt":12000,"credit_utilization":0.25}'
```

```json
{
  "decision": "APPROVE",
  "probability_of_default": 0.0614,
  "risk_score": 93.9,
  "risk_band": "Low",
  "requested_amount": 650000.0,
  "recommended_amount": 650000.0,
  "recommended_rate": 0.116,
  "monthly_emi": 21464.0,
  "expected_profit": 82170.0,
  "expected_loss": 23350.0,
  "breakeven_pd": 0.2287,
  "binding_constraint": "risk_appetite",
  "policy_flags": [],
  "key_reasons": [
    "✔ Bureau credit score (762)",
    "✔ Years in current employment (6)",
    "✔ Total EMI burden vs income (45%)",
    "⚠ Watch: Loan size relative to annual income (72%)"
  ]
}
```

| endpoint | purpose |
|---|---|
| `GET /health` | liveness and which model is loaded |
| `POST /predict` | probability of default |
| `POST /risk-score` | score and band |
| `POST /recommend` | full underwriting decision |
| `POST /explain` | SHAP reason codes |
| `POST /batch` | up to 1000 applications with a portfolio summary |
| `GET /metrics` | held-out performance of the deployed model |
| `GET /drivers` | global feature importance |

---

## Using a real dataset

The generator exists because Home Credit, LendingClub, Give Me Some Credit and
German Credit all sit behind a Kaggle or UCI login. To swap one in:

1. Save it as `data/raw/applications.csv`.
2. Rename columns to the schema in `api/schemas.py::Application`, plus a binary
   `default` column. Anything missing gets imputed; extra columns are ignored.
3. Update `VALID_RANGES` in `src/data/clean.py` if your currency or scale differs.
4. Re-run `python -m src.pipeline`.

Nothing downstream knows or cares where the rows came from.

---

## Honest limitations

- **The data is synthetic.** Distributions and interactions are modelled on
  consumer-lending behaviour, but no synthetic dataset can validate a model the
  way real repayment history does. Every number here demonstrates that the
  *machinery* works, not that this specific model is fit to lend with.
- **No fairness audit.** A production system needs disparate-impact testing across
  protected attributes and a documented review of proxy variables. `city_tier`
  and `occupation` in particular deserve scrutiny before anyone ships this.
- **The default-path assumptions are estimates.** `DEFAULT_TIMING`,
  `INTEREST_EARNED_AT_DEFAULT` and `PRINCIPAL_REPAID_AT_DEFAULT` in
  `economics.py` would come from a real collections history. They are the first
  thing to stress-test, since the optimal threshold moves with them.
- **No drift monitoring.** Deployment covers CI and serving, not PSI tracking,
  champion/challenger routing, or scheduled retraining.
- **Recovery rates are modelled as a constant.** In reality LGD varies with
  exposure, tenure and collections capacity.
- **The quoted rate is an input to the PD model.** Realistic — an application
  arrives with a quoted rate attached — but that rate is itself set from the
  bureau score, so `loan_int_rate` and `rate_vs_score` are partly proxies for the
  score rather than independent signal. On real data these should be dropped and
  the AUC re-measured before anyone believes the number.
- **Sensitivity sweeps hold PD fixed.** Loosening the FOIR cap sanctions larger
  amounts, but the PD was estimated against the *requested* amount, so the sweep
  cannot capture borrowers becoming riskier as their EMI grows. It is directionally
  right and quantitatively optimistic at the loose end.
- **The dashboard trusts its inputs.** There is no bureau-pull integration, no
  document verification and no fraud screen — all of which sit upstream of a real
  underwriting decision and catch things a PD model never will.

---

## Layout

```
loanwise/
├── config/config.yaml        every assumption, in one place
├── src/
│   ├── data/                 generation, cleaning, EDA
│   ├── features/             engineering + encoding
│   ├── models/               zoo, training, tuning, evaluation
│   ├── business/             economics, threshold, decision engine
│   ├── explain/              SHAP + reason codes
│   └── pipeline.py           orchestrator
├── api/                      FastAPI service + scoring layer
├── dashboard/app.py          Streamlit underwriting desk
├── tests/                    50 tests
├── artifacts/                models, reports, figures (generated)
└── .github/workflows/ci.yml  test → train → quality gate → build → deploy
```

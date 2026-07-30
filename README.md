# Loan Defalut Prediction — AI-Powered Risk-Based Loan Approval & Credit Limit Recommendation System

An underwriting system, not a default classifier.

---

## Table of contents

1. [Overview](#1-overview)
2. [Problem statement](#2-problem-statement)
3. [Problem breakdown](#3-problem-breakdown)
4. [Project architecture and structure](#4-project-architecture-and-structure)
5. [How the project works](#5-how-the-project-works)
6. [How to run the project](#6-how-to-run-the-project)
7. [Training details and evaluation metrics](#7-training-details-and-evaluation-metrics)
8. [Business insights](#8-business-insights)
9. [Outputs](#9-outputs)
10. [Future improvements](#10-future-improvements)
11. [Troubleshooting](#11-troubleshooting)

---

## 1. Overview

LoanWise takes a consumer loan application and returns a complete underwriting
decision: whether to lend, **how much**, at **what interest rate**, what the bank
expects to **earn or lose**, and **why** — in language that can be put in a letter
to the applicant.

The distinguishing choice is that the approval cutoff is selected to **maximise
portfolio profit**, not classification accuracy. Rejecting a good customer and
approving a bad one cost wildly different amounts, so the threshold that maximises
accuracy is almost never the threshold that maximises money.

```
                        ┌──────────────┐
   application ────────►│   PD model   │────► probability of default
                        └──────┬───────┘
                               │
      ┌────────────────────────┼────────────────────────┐
      ▼                        ▼                        ▼
 ┌──────────┐          ┌──────────────┐          ┌─────────────┐
 │  Risk    │          │     Unit     │          │    SHAP     │
 │  score   │          │  economics   │          │   reason    │
 │  & band  │          │ PD·EAD·LGD   │          │   codes     │
 └────┬─────┘          └───────┬──────┘          └──────┬──────┘
      │                        │                        │
      └────────────┬───────────┴────────────┬───────────┘
                   ▼                        ▼
           ┌───────────────┐        ┌────────────────┐
           │ Credit limit  │        │  Risk-based    │
           │ risk ∧ FOIR ∧ │        │     price      │
           │    policy     │        │                │
           └───────┬───────┘        └────────┬───────┘
                   └────────────┬────────────┘
                                ▼
                   APPROVE  ₹6,50,000  @ 14.6%
                   Expected profit ₹30,184
                   ✔ Stable employment  ✔ Low debt ratio
```

**Headline results** (held-out test set, 6,000 applications):

| Metric | Value |
|---|---|
| ROC-AUC | 0.754 |
| Gini | 0.508 |
| KS statistic | 0.381 |
| Calibration error (ECE) | 0.009 |
| Approval rate (full engine) | 69.0% |
| Book default rate | 9.97% (vs 13.47% of applicants) |
| Profit per application | ₹64,370 |
| Profit uplift vs naive 0.50 cutoff | **+10.9%** (₹40.0M) |

---

## 2. Problem statement

*Derived directly from the project brief supplied with this repository.*

Traditional loan approval systems are built to answer one question: **will this
customer default — yes or no?** That output is a dead end for a lender, because
it creates three concrete business failures:

1. **Good customers are rejected unnecessarily.** A binary flag has no notion of
   *degree* of risk, so applicants who are only marginally risky are turned away
   entirely instead of being offered a smaller loan or a higher rate.

2. **Risky customers are approved,** because a default probability threshold of
   0.50 is inherited from textbooks rather than derived from the economics. The
   two errors are wildly asymmetric — declining a good applicant forfeits perhaps
   ₹50,000 of margin, while approving a bad one destroys several lakh of
   principal — so 0.50 is simply the wrong place to draw the line.

3. **The decision cannot be acted on or defended.** "Default = Yes" does not tell
   a branch manager how much to sanction, what rate to charge, or what to tell
   the applicant. Under fair-lending expectations, a declined applicant is owed
   the *specific principal reasons* for the decision.

A bank actually needs four answers, not one:

> - Should we approve this loan?
> - If yes, how much should we lend?
> - What interest rate should we charge?
> - What factors drove the decision?

### Objective

Build an intelligent loan underwriting system that predicts probability of
default, **optimises the approval threshold to maximise profit rather than
accuracy**, recommends an approval decision, suggests a safe credit limit,
estimates expected profit or loss, and explains every prediction using
explainable AI.

### Target output

Instead of returning `Default = Yes`, the system returns:

```
Customer Risk Score:  93.9 / 100          Risk band: Low
Recommendation:       APPROVE
Suggested Amount:     ₹6,50,000           (requested ₹6,50,000)
Suggested Rate:       14.6%
Monthly EMI:          ₹22,391
Expected Profit:      ₹30,184
Breaks even at:       13.1% PD

Key Reasons
  ✔ Bureau credit score (762)
  ✔ Years in current employment (6)
  ✔ Total EMI burden vs income (45%)
  ⚠ Watch: Loan size relative to annual income (72%)
```

---

## 3. Problem breakdown

The business problem decomposes into six sub-problems, each with its own success
criterion. Solving only the first — as most credit-risk projects do — produces a
model that cannot be deployed.

| # | Sub-problem | Question | Approach | Success criterion |
|---|---|---|---|---|
| **1** | **Risk estimation** | How likely is default? | Supervised binary classification on engineered affordability and bureau features | AUC / KS / Gini; must rank monotonically across risk bands |
| **2** | **Probability calibration** | Does "12%" mean 12%? | Isotonic regression fitted on a held-out fold | ECE < 0.03; predicted rate ≈ observed rate in every decile |
| **3** | **Decision optimisation** | Where do we draw the approval line? | Sweep every cutoff, score each on realised portfolio profit | Beats 0.50, max-F1 and max-accuracy cutoffs on profit |
| **4** | **Exposure sizing** | How much can we safely lend? | Tightest of three constraints: risk-band multiplier, FOIR affordability ceiling, absolute policy cap | Sanction never exceeds request; binding constraint reported |
| **5** | **Pricing** | What rate does this risk justify? | Base rate + annualised expected loss × cushion, capped at policy ceiling | Breakeven PD must exceed actual PD at every risk tier |
| **6** | **Explainability** | Why this decision? | SHAP values mapped through a phrase book into reason codes | Every decision returns ranked, human-readable reasons |

### Key modelling challenges

- **Class imbalance** — 13.5% of applicants default, so accuracy is a useless
  metric (predicting "nobody defaults" scores 86.5%). Handled with class weights
  applied **inside** each cross-validation fold, and measured with PR-AUC and KS.
- **Asymmetric error costs** — a false negative costs roughly 4× what a false
  positive earns. This asymmetry is what drives the threshold work.
- **Calibration under rebalancing** — class weighting deliberately distorts the
  base rate, so the raw output is a *ranking*, not a probability. Since every
  rupee downstream is computed from that probability, calibration is mandatory.
- **Conditional risk** — a stretched debt ratio is far more dangerous on a thin
  file than on a fifteen-year one, so the log-odds are not additive and tree
  models have real interactions to find.

---

## 4. Project architecture and structure

### Layered architecture

```
┌──────────────────────────────────────────────────────────────────┐
│  PRESENTATION      Streamlit dashboard  ·  FastAPI (8 endpoints) │
├──────────────────────────────────────────────────────────────────┤
│  SERVICE           ScoringService — one shared scoring path so   │
│                    screen and API can never disagree             │
├──────────────────────────────────────────────────────────────────┤
│  DECISION          DecisionEngine · credit limit · risk pricer   │
│                    policy knock-outs · profitability guard       │
├──────────────────────────────────────────────────────────────────┤
│  ECONOMICS         PD · EAD · LGD · NIM  ·  threshold optimiser  │
├──────────────────────────────────────────────────────────────────┤
│  MODEL             zoo → training → Optuna → calibration → SHAP  │
├──────────────────────────────────────────────────────────────────┤
│  DATA              generation → cleaning → features → selection  │
├──────────────────────────────────────────────────────────────────┤
│  GOVERNANCE        fairness audit  ·  PSI/CSI drift monitoring   │
└──────────────────────────────────────────────────────────────────┘
```

### Repository structure

```
loan default prediction/
├── config/
│   └── config.yaml              every assumption in one place — economics,
│                                pricing, policy, thresholds, search spaces
├── src/
│   ├── data/
│   │   ├── make_dataset.py      generator with realistic causal structure
│   │   ├── clean.py             validity rules → imputation → outlier caps
│   │   └── eda.py               Phase 4 — six figures + findings JSON
│   ├── features/
│   │   └── build_features.py    ~70 underwriter-legible ratios + encoding
│   ├── models/
│   │   ├── zoo.py               model factory + imbalance strategies
│   │   ├── train.py             splits, selection, bake-off, calibration
│   │   ├── tune.py              Optuna with a profit objective
│   │   ├── evaluate.py          AUC, KS, Gini, decile lift, calibration
│   │   └── error_metrics.py     RMSE / MAE / MAPE on calibration & profit
│   ├── business/
│   │   ├── economics.py         unit economics + risk-based pricer
│   │   ├── threshold.py         profit curve + six-policy comparison
│   │   ├── decision.py          risk score, bands, limits, decision engine
│   │   └── rescore.py           re-apply policy without retraining
│   ├── explain/
│   │   └── shap_explainer.py    SHAP + reason-code phrase book
│   ├── governance/
│   │   ├── fairness.py          adverse impact, calibration parity
│   │   └── drift.py             PSI / CSI monitoring
│   ├── utils/io.py              config, logging, environment manifest
│   └── pipeline.py              orchestrator — runs every phase
├── api/
│   ├── main.py                  FastAPI application
│   ├── service.py               shared scoring service
│   └── schemas.py               Pydantic request/response contracts
├── dashboard/app.py             Streamlit underwriting desk
├── notebooks/01_walkthrough.ipynb
├── tests/                       66 tests
├── artifacts/                   models, reports, figures (generated)
├── Dockerfile · docker-compose.yml · Makefile
└── .github/workflows/ci.yml     test → train → quality gate → build → deploy
```

---

## 5. How the project works

### Phase-by-phase

| Phase | Module | What happens |
|---|---|---|
| **1 · Business understanding** | `config/config.yaml` | Cost of funds, opex, recovery rate, FOIR ceiling and policy floors are declared as configuration, not buried as magic numbers |
| **2 · Data collection** | `data/make_dataset.py` | 30,000 applications generated with genuine causal structure and interaction effects, then deliberately dirtied |
| **3 · Cleaning** | `data/clean.py` | Impossible values voided **before** imputation, duplicates removed, outliers capped — fitted on train only |
| **4 · EDA** | `data/eda.py` | Six figures answering questions that change later decisions |
| **5 · Feature engineering** | `features/build_features.py` | ~70 ratios an underwriter would recognise: EMI burden, FOIR, delinquency index, income stability |
| **6 · Feature selection** | `models/train.py` | Variance → correlation pruning → mutual information; 70 → 40 features |
| **7 · Class imbalance** | `models/zoo.py` | Class weights (or SMOTE/ADASYN) applied inside each CV fold |
| **8 · Model building** | `models/zoo.py` | Logistic regression, decision tree, random forest, XGBoost, LightGBM |
| **9 · Tuning** | `models/tune.py` | Optuna maximising **profit per application**, one contender per model family |
| **10 · Threshold optimisation** | `business/threshold.py` | Full profit curve; six competing policies compared |
| **11 · Explainable AI** | `explain/shap_explainer.py` | Global importance, local contributions, adverse-action reason codes |
| **12 · Risk score** | `business/decision.py` | PD → 0–100 score → band (Low / Medium / High / Very High) |
| **13 · Credit limit** | `business/decision.py` | Tightest of risk appetite ∧ affordability ∧ policy cap |
| **14 · Profit calculator** | `business/economics.py` | Expected profit = (1−PD)·margin − PD·EAD·LGD − opex |
| **15 · API** | `api/main.py` | Eight endpoints with Pydantic validation |
| **16 · Dashboard** | `dashboard/app.py` | Underwriting desk with gauge, money strip, SHAP chart |
| **17 · Deployment** | `Dockerfile`, CI | Containerised; CI fails the build if AUC or calibration regress |
| **+ Governance** | `governance/` | Fairness audit and drift monitoring |

### The decision pipeline for a single application

```
1. Clean & engineer   →  ~70 features from 22 raw fields
2. Score              →  calibrated probability of default
3. Risk score & band  →  100 × (1 − PD), mapped to a band
4. Policy knock-outs  →  age / income / prior defaults / bureau score
                         (a failure here overrides the model entirely)
5. Price the risk     →  base rate + annualised expected loss × cushion
6. Size the exposure  →  min(band multiplier, FOIR headroom, policy cap)
7. Profitability gate →  reject if expected profit ≤ 0, even under the cutoff
8. Explain            →  SHAP → ranked reason codes
```

---

## 6. How to run the project

### Prerequisites

Python 3.9+ (3.11 recommended). Works on Windows, macOS and Linux.

### Installation

```bash
git clone <your-repo-url>
cd loanwise

python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### Running

```bash
# 1. Exploratory analysis — writes six figures to artifacts/figures/
python -m src.data.eda

# 2. Train the full pipeline (~5 min with Optuna tuning)
python -m src.pipeline

#    or skip the hyperparameter search (~1 min)
python -m src.pipeline --no-tune

# 3. Run the tests
pytest tests/ -q                      # 66 tests

# 4. Serve the API              → http://localhost:8000/docs
uvicorn api.main:app --reload --port 8000

# 5. Serve the dashboard        → http://localhost:8501
streamlit run dashboard/app.py        # NOT `python dashboard/app.py`
```

Shortcuts via `make`: `make train`, `make test`, `make api`, `make dashboard`,
`make all`.

### Docker

```bash
docker compose up --build
```

Trains once, then serves the API on `:8000` and the dashboard on `:8501` from a
shared volume.

### Sample API call

```bash
curl -X POST http://localhost:8000/recommend \
  -H 'Content-Type: application/json' \
  -d '{"person_age":34,"person_income":900000,"employment_length":6,
       "loan_amount":650000,"loan_term_months":36,"credit_score":762,
       "monthly_debt":12000,"credit_utilization":0.25}'
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness and which model is loaded |
| `POST /predict` | Probability of default |
| `POST /risk-score` | Score and band |
| `POST /recommend` | Full underwriting decision |
| `POST /explain` | SHAP reason codes |
| `POST /batch` | Up to 1,000 applications with a portfolio summary |
| `GET /metrics` | Held-out performance of the deployed model |
| `GET /drivers` | Global feature importance |

### Policy changes without retraining

```bash
python -m src.business.rescore
python -m src.business.rescore --sweep credit_limit.foir_cap 0.40 0.45 0.50 0.55
```

---

## 7. Training details and evaluation metrics

### Training configuration

| Setting | Value |
|---|---|
| Dataset | 30,000 applications, 22 raw fields, 13.5% default rate |
| Split | Train 60% / Validation 20% / Test 20%, stratified |
| Features | 70 engineered → 40 selected |
| Imbalance strategy | Class weights, applied inside each CV fold |
| Models compared | Logistic regression, decision tree, random forest, XGBoost, LightGBM |
| Tuning | Optuna, 15 trials × 3-fold CV, objective = profit per application |
| Calibration | Isotonic, fitted on a held-out slice of validation |
| Threshold | Swept 0.01–0.95, selected on realised portfolio profit |

**Split discipline:** the validation fold does four jobs — model selection,
calibration, threshold choice and policy comparison. The test set is touched
exactly once, at the very end. Selecting a threshold on the test set is the most
common way projects of this kind quietly overstate themselves.

### Classification metrics (held-out test set)

| Metric | Value | Reading |
|---|---|---|
| **ROC-AUC** | **0.754** | Ranking quality; 0.70–0.80 is the realistic band for consumer credit |
| **Gini** | **0.508** | 2·AUC − 1; the coefficient a credit committee usually asks for |
| **KS statistic** | **0.381** | Maximum separation between good and bad distributions |
| **PR-AUC** | 0.424 | More honest than ROC under 13.5% positives |
| **Brier score** | 0.101 | Mean squared error of the probabilities |
| **Log loss** | 0.346 | |
| **Calibration error (ECE)** | **0.009** | Predicted PD matches observed default rate |

### Error metrics — RMSE, MAE and MAPE_Pct

**A necessary caveat.** RMSE, MAE and MAPE are *regression* metrics, and the
target here is a binary 0/1 default flag. Applying them naively is misleading:

- **RMSE and MAE against the raw label are defined but weakly informative.** RMSE
  on predicted probabilities versus a 0/1 outcome is exactly √Brier, so it is a
  real number — but it cannot distinguish a badly-*ranked* model from a
  badly-*calibrated* one. AUC, KS and Gini remain the primary metrics.
- **MAPE against the raw label is mathematically undefined.** It divides by the
  actual value, and 86.5% of actual values are zero. Any tool returning a MAPE
  here has silently dropped or clipped those rows.

There are, however, **two genuinely continuous quantities** in this system, and
for those all three metrics are meaningful. Both are computed in
`src/models/error_metrics.py` and written to `artifacts/reports/error_metrics.json`.

#### (a) Calibration error — predicted PD vs observed default rate, by decile

The question this answers: *when the model says 12%, do 12% actually default?*

| Metric | Value |
|---|---|
| **RMSE** | **0.0159** (1.59 percentage points) |
| **MAE** | **0.0114** (1.14 percentage points) |
| **MAPE_Pct** | **8.17%** |
| Max absolute error | 0.0328 (3.28 pp) |

Full decile breakdown (`artifacts/reports/calibration_table.csv`):

| Decile | Applicants | Predicted PD | Actual default rate | Abs error | Pct error |
|---|---|---|---|---|---|
| 1 | 600 | 2.73% | 3.00% | 0.27 pp | 8.91% |
| 2 | 600 | 4.66% | 5.00% | 0.34 pp | 6.88% |
| 3 | 600 | 5.31% | 5.17% | 0.15 pp | 2.85% |
| 4 | 600 | 6.61% | 7.83% | 1.22 pp | 15.61% |
| 5 | 600 | 7.76% | 7.83% | 0.07 pp | 0.91% |
| 6 | 600 | 9.42% | 9.00% | 0.42 pp | 4.67% |
| 7 | 600 | 10.65% | 13.17% | 2.52 pp | 19.15% |
| 8 | 600 | 14.97% | 14.17% | 0.81 pp | 5.70% |
| 9 | 600 | 21.48% | 23.83% | 2.35 pp | 9.88% |
| 10 | 600 | 48.94% | 45.67% | 3.28 pp | 7.18% |

Default rates rise monotonically across all ten deciles — the first sanity check
any scorecard must pass. Top decile defaults at **45.7%** against a 13.5% base
rate, a **3.4× lift**; bottom decile at 3.0%.

#### (b) Expected profit forecast — predicted vs realised, per booked loan

The system forecasts a rupee value per loan. Comparing that with what was actually
earned is an ordinary regression problem.

| Metric | Value |
|---|---|
| **RMSE** | **₹2,01,049** |
| **MAE** | **₹84,234** |
| **MAPE_Pct** | **58.8%** |
| Mean predicted profit | ₹77,398 |
| Mean actual profit | ₹70,931 |
| **Portfolio-level bias** | **+9.1%** (₹35.2M optimistic) |

**Why the per-loan MAPE is high, and why that is expected.** Expected profit is a
probability-weighted average of two very different outcomes — roughly +₹150,000 if
the loan is repaid, −₹400,000 if it defaults. The realised value is always one or
the other, never the average. No model can predict a binary realisation accurately
at the individual level, so a per-loan MAPE near 60% is structural rather than a
defect.

**The meaningful figure is the portfolio bias of +9.1%.** Across 5,445 booked
loans the forecast is 9.1% optimistic — small enough to be usable for planning,
large enough to warrant a haircut before the number goes into a budget. This is
the right level at which to read a profit forecast, and quoting per-loan MAPE
without this context would mislead in the pessimistic direction.

#### (c) Against the raw label, for completeness

| Metric | Value | Note |
|---|---|---|
| RMSE | 0.3173 | = √Brier |
| MAE | 0.1955 | |
| MAPE_Pct | *undefined* | Denominator is 0 for every repaying applicant |

### Model comparison

| Model | Validation AUC | KS | PR-AUC | Brier |
|---|---|---|---|---|
| **Logistic regression** | **0.7637** | 0.409 | 0.4239 | 0.1914 |
| Random forest | 0.7561 | 0.401 | 0.4182 | 0.1786 |
| XGBoost | 0.7427 | 0.360 | 0.4023 | 0.1544 |
| LightGBM | 0.7363 | 0.354 | 0.4002 | 0.1336 |
| Decision tree | 0.7292 | 0.371 | 0.3688 | 0.1974 |

*Untuned defaults.* With Optuna enabled, XGBoost climbs from 4th to 1st
(0.7377 → 0.7570) — 500 trees at depth 5 was badly overfitting, and the search
settles on 200 trees at depth 3 with heavy regularisation. This is why the
pipeline tunes the best model **from each family** rather than the top-N overall:
ranking on default hyperparameters would have eliminated the eventual winner
before it was ever given a fair trial.

---

## 8. Business insights

### 1. The 0.50 threshold leaves ~11% of profit on the table

Six decision policies compared on the same validation set:

| Policy | Approval rate | Book default rate | Profit / application | vs no model |
|---|---|---|---|---|
| **`breakeven_pd`** — approve while E[profit] > 0 | 79.8% | 8.98% | **₹71,654** | +₹133.6M |
| **`profit_optimised`** — single cutoff at PD ≤ 0.24 | 89.8% | 9.41% | ₹67,919 | +₹111.2M |
| `max_f1` — what a pure ML workflow picks | 80.7% | 7.99% | ₹65,606 | +₹97.3M |
| `naive_0.50` — the textbook cutoff | 96.7% | 11.55% | ₹61,246 | +₹71.2M |
| `max_accuracy` | 96.7% | 11.55% | ₹61,246 | +₹71.2M |
| `approve_all` — no model at all | 100% | 13.48% | ₹49,386 | — |

**Insight:** moving from the textbook 0.50 cutoff to a profit-optimised one is
worth **₹40.0M (+10.9%)** on this book. Note also that `max_accuracy` and
`naive_0.50` land on *identical* policies — at a 13.5% base rate, accuracy is
maximised by approving almost everyone, which is precisely why accuracy is the
wrong objective for a lender.

### 2. A per-loan rule beats any single global cutoff

`breakeven_pd` — approving whenever that specific loan's expected profit is
positive — earns **₹71,654 per application versus ₹67,919** for the best fixed
cutoff. A ₹50-lakh loan over 84 months needs a cleaner file than an ₹80,000 loan
over 12 months, so one PD bar for all applicants is the wrong shape. The deployed
engine applies both: the cutoff *and* a per-application profitability guard.

### 3. Calibration is the highest-impact step in the pipeline

Uncalibrated, expected calibration error was **0.281** and the "profit-optimal"
cutoff drifted to a meaningless PD ≤ 0.77. After isotonic calibration: **0.009**,
and the cutoff landed at 0.24, next to the actuarial breakeven where it belongs.

Class weighting distorts the base rate *by design*, so a rebalanced model outputs
a **ranking, not a probability** — and expected loss, pricing and the threshold
are all computed *from* that probability. A 30× calibration improvement is worth
more here than any AUC gain.

### 4. The honest uplift is 11%, not the 40% usually advertised

Against a properly calibrated model, 0.50 is a *lax* cutoff rather than a wrong
one, so the damage appears as credit losses on the tail rather than as mass
misclassification. Headline numbers far larger than this almost always come from
comparing against an **uncalibrated** baseline.

### 5. The cutoff is only one of five gates

| Gate | Effect on 6,000 test applications |
|---|---|
| PD cutoff (PD ≤ 0.24) | 90.8% pass |
| Very High risk band | 390 declined |
| Policy knock-outs (age, income, prior defaults, score) | 448 declined |
| Expected-profit guard | declines loans the price cannot cover |
| FOIR affordability cap | trims sanctions rather than declining |
| **Net result** | **69.0% approved** |

Approved applicants receive **85.8%** of what they requested. Exposure was bound
by risk appetite for 2,995 applicants, by affordability for 1,104, and by the
absolute cap for 39.

### 6. Risk is conditional, not additive

At a 60%+ total obligation ratio, an applicant with under one year in their job
defaults at **35.6%**, versus **20.7%** for one with 7+ years — the same debt
burden, 15 percentage points of difference. Additive models miss this entirely.

### 7. Policy dials can be tuned without retraining

| FOIR cap | Approval rate | Book default rate | Mean sanction | Expected profit |
|---|---|---|---|---|
| 40% | 66.5% | 8.73% | ₹5,03,482 | ₹138.6M |
| 45% | 69.4% | 8.82% | ₹5,38,632 | ₹155.9M |
| 50% | 70.9% | 8.95% | ₹5,68,033 | ₹168.8M |
| 55% | 71.9% | 8.97% | ₹5,90,343 | ₹178.2M |

Loosening FOIR from 40% to 55% adds **₹39.6M** of expected profit for only 24bp
more credit risk. Retraining for this would be actively wrong — it would move the
PDs at the same time, leaving nobody able to attribute the change.

### 8. The fairness audit found a real problem

The 50+ age group defaults at **12.2%** — *below* the 13.6% average — yet is
approved at **68.2%**, below the 71.9% average. The same pattern appears for
Salaried-Govt applicants. Lower risk paired with lower access is the signature of
a proxy variable, and the standard four-fifths screen **passes** this case
entirely. It was caught only by an added risk-adjusted parity check.


## 9. Future improvements

### Modelling

- **Validate on a real dataset.** The generator encodes realistic causal
  structure, but no synthetic data can validate a model the way real repayment
  history does. Home Credit or LendingClub would be the natural next step — the
  pipeline reads whatever CSV sits at `paths.raw`, so nothing downstream changes.
- **Drop the quoted rate from the feature set.** `loan_int_rate` is realistic as
  an input, but it is itself set from the bureau score, making it a partial proxy
  rather than independent signal. AUC should be re-measured without it.
- **Survival analysis instead of binary classification.** *When* a borrower
  defaults matters enormously to the economics — a month-6 default costs far more
  than a month-30 default. A Cox model would replace the fixed `DEFAULT_TIMING`
  assumption with an estimate.
- **Two-stage modelling of LGD.** Recovery is currently a constant; in reality it
  varies with exposure, tenure and collections capacity.
- **Reject inference.** The model only ever learns from applicants who were
  approved, which biases it. Standard techniques (parcelling, augmentation) would
  correct for this.

### Business logic

- **Learn the credit limit rather than rule it.** A regression model trained on
  historical repayment behaviour could replace the band-multiplier heuristic.
- **Price elasticity.** The pricer assumes an applicant accepts any rate offered.
  Modelling take-up probability would optimise expected profit rather than profit
  conditional on acceptance.
- **Multi-period portfolio optimisation** under a capital constraint, instead of
  scoring each application independently.

### Governance and fairness

- **Full disparate-impact testing** across gender, religion and caste. These are
  not collected in the current dataset, and "we do not measure it" is not evidence
  of absence — auditing them requires collecting them.
- **Investigate the age and occupation findings** already surfaced: identify which
  features drive the gap and whether it is legitimately explained by risk.
- **Adverse-action letter generation** in plain language, mapped to regulatory
  reason-code taxonomies.

### Engineering and MLOps

- **Champion/challenger routing** so a new model can be shadow-tested on live
  traffic before promotion.
- **Scheduled retraining** triggered by the drift monitor rather than a calendar.
- **Model registry and versioned bundles** in object storage, so the served model
  is decoupled from the code deployment.
- **Native model serialisation** (`save_model()` to JSON) instead of pickling, to
  remove cross-version portability failures entirely.
- **Feature store** so training and serving read identical definitions.
- **Prometheus/Grafana monitoring** of latency, score distribution and approval
  rate, with alerting on PSI breaches.

### Honest limitations

- The data is synthetic; every number demonstrates that the *machinery* works, not
  that this specific model is fit to lend with.
- Default-path assumptions (`DEFAULT_TIMING`, `INTEREST_EARNED_AT_DEFAULT`,
  `PRINCIPAL_REPAID_AT_DEFAULT`) are estimates that would come from a real
  collections history, and the optimal threshold moves with them.
- Sensitivity sweeps hold PD fixed, so they cannot capture borrowers becoming
  riskier as their sanctioned EMI grows.
- There is no bureau-pull integration, document verification or fraud screen — all
  of which sit upstream of a real underwriting decision.

---

## 10. Troubleshooting

**`XGBoostError: input stream corrupted`**

A `.joblib` bundle is a *build artefact*, not source. XGBoost serialises its
booster as a raw byte buffer that cannot be read across major versions. Rebuild:

```bash
python -m src.pipeline --no-tune
```

Every bundle records the versions that produced it, and the loader reports the
specific mismatch rather than surfacing a raw pickle error.

**`missing ScriptRunContext` / `NoSessionContext: Cursor is not set`**

The dashboard was launched with `python`. Streamlit needs its own runner:

```bash
streamlit run dashboard/app.py
```

**`ArrowInvalid: Could not convert ... tried to convert to int64`**

A table column mixed numbers with formatted strings. Fixed in `dashboard/app.py`;
if you add tables of your own, keep one type per column.

**Windows notes**

Paths are resolved with `pathlib` throughout, so no separator changes are needed.
If `lightgbm` fails to import, install the Visual C++ Redistributable.

---

## Tech stack

**ML** — scikit-learn, XGBoost, LightGBM, imbalanced-learn, Optuna, SHAP
**Data** — pandas, NumPy
**Visualisation** — Matplotlib, Seaborn, Plotly
**Serving** — FastAPI, Uvicorn, Pydantic, Streamlit
**Ops** — Docker, GitHub Actions, pytest (66 tests)

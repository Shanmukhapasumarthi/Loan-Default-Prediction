"""
Phase 16 — Underwriting dashboard.

    streamlit run dashboard/app.py

Design intent: this is a working tool for a credit officer, not a landing page.
Numbers are set in a ledger monospace so columns of rupees align; the palette
is a single deep green for "money in", clay for "money at risk", and nothing
else competing for attention. The one decorative element is the decision
strip, because the money path is the thing the user is actually here to read.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.service import ScoringService  # noqa: E402
from src.business.threshold import profit_curve  # noqa: E402
from src.business.economics import Economics  # noqa: E402

INK = "#14181C"
GREEN = "#1B4D3E"
CLAY = "#A6432F"
AMBER = "#B8860B"
PAPER = "#FBFAF7"
RULE = "#D8D3C7"

st.set_page_config(page_title="LoanWise — Underwriting Desk", page_icon="▤",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown(f"""
<style>
  .stApp {{ background: {PAPER}; }}
  h1, h2, h3 {{ letter-spacing: -0.02em; color: {INK}; }}
  .eyebrow {{ font-size: 0.70rem; letter-spacing: 0.16em; text-transform: uppercase;
              color: #6B6B63; font-weight: 600; }}
  .ledger {{ font-family: ui-monospace, "SF Mono", "Cascadia Mono", Menlo, monospace;
             font-variant-numeric: tabular-nums; }}
  .verdict {{ padding: 1.1rem 1.3rem; border-radius: 3px; border-left: 5px solid {GREEN};
              background: #FFFFFF; border-top: 1px solid {RULE};
              border-right: 1px solid {RULE}; border-bottom: 1px solid {RULE}; }}
  .verdict.reject {{ border-left-color: {CLAY}; }}
  .verdict h2 {{ margin: 0; font-size: 1.55rem; }}
  .strip {{ display: flex; gap: 0; border: 1px solid {RULE}; background: #FFF;
            border-radius: 3px; overflow: hidden; margin-top: 0.6rem; }}
  .strip > div {{ flex: 1; padding: 0.85rem 1rem; border-right: 1px solid {RULE}; }}
  .strip > div:last-child {{ border-right: none; }}
  .strip .k {{ font-size: 0.68rem; letter-spacing: 0.12em; text-transform: uppercase;
               color: #6B6B63; font-weight: 600; }}
  .strip .v {{ font-size: 1.32rem; font-weight: 600; color: {INK};
               font-family: ui-monospace, Menlo, monospace; font-variant-numeric: tabular-nums; }}
  .reason {{ padding: 0.42rem 0; border-bottom: 1px dotted {RULE}; font-size: 0.93rem; }}
  .flag {{ background: #FBF3F1; border-left: 3px solid {CLAY}; padding: 0.5rem 0.8rem;
           margin: 0.3rem 0; font-size: 0.9rem; }}
  section[data-testid="stSidebar"] {{ background: #F1EFE9; border-right: 1px solid {RULE}; }}
  div[data-testid="stMetricValue"] {{ font-family: ui-monospace, Menlo, monospace; }}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading model bundle…")
def load_service() -> ScoringService:
    return ScoringService()


def inr(x: float) -> str:
    """Indian digit grouping — a credit officer reads lakh, not thousands."""
    x = float(x)
    sign = "-" if x < 0 else ""
    n = f"{abs(x):.0f}"
    if len(n) <= 3:
        return f"{sign}₹{n}"
    head, tail = n[:-3], n[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return f"{sign}₹{','.join(parts)},{tail}"


def gauge(score: float, band: str) -> go.Figure:
    colour = {"Low": GREEN, "Medium": "#4E7A5E", "High": AMBER, "Very High": CLAY}.get(band, INK)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"font": {"size": 44, "color": INK, "family": "monospace"},
                "suffix": "<span style='font-size:0.9rem;color:#6B6B63'> / 100</span>"},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": RULE,
                     "tickvals": [0, 40, 60, 80, 100]},
            "bar": {"color": colour, "thickness": 0.72},
            "bgcolor": "#FFFFFF",
            "borderwidth": 1,
            "bordercolor": RULE,
            "steps": [
                {"range": [0, 40], "color": "#F6E7E3"},
                {"range": [40, 60], "color": "#FAF0DC"},
                {"range": [60, 80], "color": "#EDF2EC"},
                {"range": [80, 100], "color": "#E2EBE4"},
            ],
        },
    ))
    fig.update_layout(height=210, margin=dict(l=14, r=14, t=8, b=0),
                      paper_bgcolor="rgba(0,0,0,0)")
    return fig


def reasons_chart(explanation: dict) -> go.Figure:
    rows = (explanation["risk_drivers"][:5] + explanation["supporting_factors"][:5])
    rows = sorted(rows, key=lambda r: r["impact"])
    fig = go.Figure(go.Bar(
        x=[r["impact"] for r in rows],
        y=[f"{r['reason']}  ({r['value']})" if r["value"] else r["reason"] for r in rows],
        orientation="h",
        marker_color=[CLAY if r["impact"] > 0 else GREEN for r in rows],
        hovertemplate="%{y}<br>SHAP: %{x:.3f}<extra></extra>",
    ))
    fig.update_layout(
        height=max(300, 34 * len(rows)),
        margin=dict(l=10, r=10, t=28, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF",
        xaxis=dict(title="← reduces risk    ·    increases risk →", gridcolor="#EFEBE2",
                   zerolinecolor=RULE, title_font=dict(size=11)),
        yaxis=dict(gridcolor="#FFFFFF", automargin=True),
        font=dict(color=INK, size=12),
    )
    return fig


# ----------------------------------------------------------------------
svc = load_service()
if not svc.ready:
    st.error("No trained model found. Run `python -m src.pipeline` first, then reload.")
    st.stop()

health = svc.health()

st.markdown('<div class="eyebrow">Risk-based underwriting · consumer lending</div>',
            unsafe_allow_html=True)
st.markdown("# LoanWise Underwriting Desk")
st.caption(f"Model **{health['model']}** · test AUC {health['test_auc']} · "
           f"approval cutoff PD ≤ {health['threshold']} · {health['features']} features · "
           f"trained {health['model_trained_at'][:10]}")

# ----------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="eyebrow">Application</div>', unsafe_allow_html=True)
    with st.form("application"):
        st.markdown("**Applicant**")
        c1, c2 = st.columns(2)
        age = c1.number_input("Age", 18, 100, 34)
        dependents = c2.number_input("Dependents", 0, 10, 1)
        income = st.number_input("Annual income (₹)", 100_000, 20_000_000, 900_000, step=50_000)
        occupation = st.selectbox("Occupation", ["Salaried-Private", "Salaried-Govt",
                                                 "Self-Employed", "Business-Owner", "Freelancer"])
        c1, c2 = st.columns(2)
        employment_length = c1.number_input("Years in job", 0.0, 50.0, 6.0, step=0.5)
        city_tier = c2.selectbox("City tier", [1, 2, 3])
        home = st.selectbox("Housing", ["Rent", "Own", "Mortgage", "Family"])

        st.markdown("**Loan**")
        amount = st.number_input("Amount requested (₹)", 50_000, 5_000_000, 650_000, step=25_000)
        c1, c2 = st.columns(2)
        term = c1.selectbox("Term (months)", [12, 24, 36, 48, 60, 72, 84], index=2)
        quoted = c2.number_input("Quoted rate (%)", 8.0, 30.0, 14.0, step=0.25)
        purpose = st.selectbox("Purpose", ["Personal", "Home Renovation", "Education", "Medical",
                                           "Debt Consolidation", "Vehicle", "Business", "Wedding"])

        st.markdown("**Bureau**")
        credit_score = st.slider("Credit score", 300, 900, 742)
        c1, c2 = st.columns(2)
        prev_defaults = c1.number_input("Prior defaults", 0, 10, 0)
        late = c2.number_input("Late payments (12m)", 0, 30, 0)
        c1, c2 = st.columns(2)
        existing = c1.number_input("Live loans", 0, 20, 1)
        enquiries = c2.number_input("Enquiries (6m)", 0, 20, 1)
        monthly_debt = st.number_input("Existing monthly obligations (₹)", 0, 1_000_000,
                                       12_000, step=1_000)
        c1, c2 = st.columns(2)
        history_years = c1.number_input("Credit history (yrs)", 0.0, 50.0, 7.0, step=0.5)
        total_limit = c2.number_input("Total limit (₹)", 0, 10_000_000, 300_000, step=25_000)
        utilisation = st.slider("Revolving utilisation", 0.0, 1.5, 0.28, step=0.01)

        submitted = st.form_submit_button("Underwrite application", use_container_width=True,
                                          type="primary")

application = {
    "application_id": "APP-DESK-001",
    "person_age": age, "person_income": float(income), "occupation": occupation,
    "employment_length": float(employment_length), "home_ownership": home,
    "city_tier": int(city_tier), "dependents": int(dependents),
    "loan_amount": float(amount), "loan_int_rate": quoted / 100.0,
    "loan_purpose": purpose, "loan_term_months": int(term),
    "credit_score": int(credit_score), "credit_history_years": float(history_years),
    "prev_defaults": int(prev_defaults), "late_payments_12m": int(late),
    "num_existing_loans": int(existing), "enquiries_6m": int(enquiries),
    "monthly_debt": float(monthly_debt), "total_credit_limit": float(total_limit),
    "credit_utilization": float(utilisation),
}

tab_decision, tab_portfolio, tab_model = st.tabs(
    ["Decision", "Portfolio", "Model & policy"])

# ----------------------------------------------------------------------
with tab_decision:
    result = svc.score([application]).iloc[0]
    approved = str(result["decision"]).startswith("APPROVE")

    left, right = st.columns([1.55, 1])
    with left:
        klass = "verdict" if approved else "verdict reject"
        verdict = str(result["decision"]).replace("_", " ").title()
        st.markdown(
            f'<div class="{klass}">'
            f'<div class="eyebrow">Recommendation</div>'
            f'<h2>{"✓" if approved else "✕"} {verdict}</h2>'
            f'<div style="color:#5A5A52;margin-top:.35rem">'
            f'Risk band <b>{result["risk_band"]}</b> · default probability '
            f'<b>{result["probability_of_default"]:.1%}</b> · breaks even at '
            f'<b>{result["breakeven_pd"]:.1%}</b></div></div>',
            unsafe_allow_html=True)

        st.markdown(
            f'<div class="strip">'
            f'<div><div class="k">Requested</div><div class="v">{inr(result["requested_amount"])}</div></div>'
            f'<div><div class="k">Sanctioned</div><div class="v">{inr(result["recommended_amount"])}</div></div>'
            f'<div><div class="k">Rate</div><div class="v">{result["recommended_rate"]*100:.2f}%</div></div>'
            f'<div><div class="k">Monthly EMI</div><div class="v">{inr(result["monthly_emi"])}</div></div>'
            f'<div><div class="k">Expected profit</div><div class="v">{inr(result["expected_profit"])}</div></div>'
            f'</div>', unsafe_allow_html=True)

        if result["policy_flags"]:
            for flag in str(result["policy_flags"]).split(" | "):
                if flag:
                    st.markdown(f'<div class="flag"><b>Policy knock-out:</b> {flag}</div>',
                                unsafe_allow_html=True)
        elif approved and result["recommended_amount"] < result["requested_amount"]:
            shortfall = result["requested_amount"] - result["recommended_amount"]
            reason = {"affordability": "the FOIR ceiling on total EMIs",
                      "risk_appetite": "the risk band's exposure multiplier",
                      "policy_cap": "the absolute exposure cap"}.get(
                          str(result["binding_constraint"]), str(result["binding_constraint"]))
            st.info(f"Sanction trimmed by {inr(shortfall)} — bound by {reason}.")

    with right:
        st.markdown('<div class="eyebrow">Risk score</div>', unsafe_allow_html=True)
        st.plotly_chart(gauge(float(result["risk_score"]), str(result["risk_band"])),
                        use_container_width=True, config={"displayModeBar": False})

    st.divider()
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown('<div class="eyebrow">Why — SHAP contribution</div>', unsafe_allow_html=True)
        try:
            explanation = svc.explain(application)
            st.plotly_chart(reasons_chart(explanation), use_container_width=True,
                            config={"displayModeBar": False})
        except Exception as exc:
            st.warning(f"Explanation unavailable: {exc}")
            explanation = None

    with c2:
        st.markdown('<div class="eyebrow">Adverse-action reasons</div>', unsafe_allow_html=True)
        if explanation:
            for line in explanation["narrative"]:
                st.markdown(f'<div class="reason">{line}</div>', unsafe_allow_html=True)

        st.markdown('<div class="eyebrow" style="margin-top:1.2rem">Unit economics</div>',
                    unsafe_allow_html=True)
        econ = Economics.from_config(svc.cfg)
        cf = econ.loan_cashflows(np.array([max(result["recommended_amount"], 1)]),
                                 np.array([result["recommended_rate"]]),
                                 np.array([float(application["loan_term_months"])]))
        book = pd.DataFrame({
            "Line": ["Interest income (net of prepayment)", "Cost of funds",
                     "Operating cost", "— Profit if repaid",
                     "Expected credit loss (PD × EAD × LGD)", "= Expected profit"],
            "Amount": [inr(cf["gross_interest"][0] * (1 - econ.prepayment_rate * 0.45)),
                       inr(-cf["funding_cost"][0]),
                       inr(-econ.opex_per_loan),
                       inr(cf["profit_if_repaid"][0]),
                       inr(-result["expected_loss"]),
                       inr(result["expected_profit"])],
        })
        st.dataframe(book, hide_index=True, use_container_width=True)

# ----------------------------------------------------------------------
with tab_portfolio:
    st.markdown('<div class="eyebrow">Held-out test portfolio</div>', unsafe_allow_html=True)
    metrics = svc.portfolio_metrics()
    biz = metrics.get("business", {})
    c = st.columns(5)
    c[0].metric("Approval rate", f"{biz.get('approval_rate', 0):.1%}")
    c[1].metric("Book default rate", f"{biz.get('portfolio_default_rate', 0):.2%}")
    c[2].metric("Profit / application", inr(biz.get("profit_per_application", 0)))
    c[3].metric("Disbursed", inr(biz.get("disbursed", 0)))
    c[4].metric("Good customers declined", f"{biz.get('good_customers_rejected', 0):,}")

    decisions_path = ROOT / "artifacts" / "reports" / "test_decisions.csv"
    curve_path = ROOT / "artifacts" / "reports" / "threshold_curve.csv"
    policy_path = ROOT / "artifacts" / "reports" / "policy_comparison.csv"

    if curve_path.exists():
        curve = pd.read_csv(curve_path)
        st.markdown('<div class="eyebrow">Profit vs approval cutoff</div>',
                    unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=curve["threshold"], y=curve["total_profit"],
                                 mode="lines", line=dict(color=GREEN, width=2.5),
                                 name="Portfolio profit"))
        best_t = float(health["threshold"])
        fig.add_vline(x=best_t, line=dict(color=CLAY, dash="dot", width=2),
                      annotation_text=f"chosen cutoff {best_t:.2f}", annotation_position="top")
        fig.add_vline(x=0.5, line=dict(color="#9A968C", dash="dash", width=1),
                      annotation_text="textbook 0.50", annotation_position="bottom")
        fig.update_layout(height=330, margin=dict(l=10, r=10, t=30, b=10),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF",
                          xaxis=dict(title="approve if PD ≤ threshold", gridcolor="#EFEBE2"),
                          yaxis=dict(title="portfolio profit (₹)", gridcolor="#EFEBE2"),
                          showlegend=False, font=dict(color=INK))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    if policy_path.exists():
        st.markdown('<div class="eyebrow">Decision policies compared</div>',
                    unsafe_allow_html=True)
        st.dataframe(pd.read_csv(policy_path), hide_index=True, use_container_width=True)

    if decisions_path.exists():
        dec = pd.read_csv(decisions_path)
        c1, c2 = st.columns(2)
        with c1:
            mix = dec["risk_band"].value_counts().reindex(
                ["Low", "Medium", "High", "Very High"]).fillna(0)
            fig = go.Figure(go.Bar(x=mix.index, y=mix.values,
                                   marker_color=[GREEN, "#4E7A5E", AMBER, CLAY]))
            fig.update_layout(title="Applications by risk band", height=300,
                              margin=dict(l=10, r=10, t=40, b=10),
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF",
                              yaxis=dict(gridcolor="#EFEBE2"), font=dict(color=INK))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        with c2:
            obs = dec.groupby("risk_band", observed=True)["actual_default"].mean().reindex(
                ["Low", "Medium", "High", "Very High"]).fillna(0)
            fig = go.Figure(go.Bar(x=obs.index, y=obs.values * 100,
                                   marker_color=[GREEN, "#4E7A5E", AMBER, CLAY]))
            fig.update_layout(title="Observed default rate by band (%)", height=300,
                              margin=dict(l=10, r=10, t=40, b=10),
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF",
                              yaxis=dict(gridcolor="#EFEBE2"), font=dict(color=INK))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.caption("Monotone default rates across bands is the ranking sanity check: "
                   "each worse band must default more often than the one above it.")

# ----------------------------------------------------------------------
with tab_model:
    metrics = svc.portfolio_metrics()
    stats = metrics.get("statistical", {})
    c = st.columns(5)
    c[0].metric("ROC AUC", f"{stats.get('roc_auc', 0):.4f}")
    c[1].metric("Gini", f"{stats.get('gini', 0):.3f}")
    c[2].metric("KS", f"{stats.get('ks', 0):.3f}")
    c[3].metric("Brier", f"{stats.get('brier', 0):.4f}")
    c[4].metric("Calibration error", f"{stats.get('calibration_error', 0):.4f}")

    st.markdown('<div class="eyebrow">Global drivers (mean |SHAP|)</div>', unsafe_allow_html=True)
    imp = svc.global_importance().head(15).iloc[::-1]
    if not imp.empty:
        fig = go.Figure(go.Bar(x=imp["mean_abs_shap"], y=imp["label"], orientation="h",
                               marker_color=GREEN))
        fig.update_layout(height=440, margin=dict(l=10, r=10, t=10, b=10),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF",
                          xaxis=dict(gridcolor="#EFEBE2"), yaxis=dict(automargin=True),
                          font=dict(color=INK, size=12))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    st.markdown('<div class="eyebrow">Policy in force</div>', unsafe_allow_html=True)
    pol = svc.cfg.get("policy", {})
    lim = svc.cfg.get("credit_limit", {})
    st.dataframe(pd.DataFrame({
        "Rule": ["Minimum age", "Maximum age", "Minimum annual income", "Maximum prior defaults",
                 "Minimum bureau score", "FOIR ceiling", "Maximum exposure",
                 "Approval cutoff (PD)"],
        "Value": [pol.get("min_age"), pol.get("max_age"),
                  inr(pol.get("min_annual_income", 0)), pol.get("max_prev_defaults"),
                  pol.get("min_credit_score"), f"{lim.get('foir_cap', 0):.0%}",
                  inr(lim.get("absolute_max", 0)), f"{health['threshold']:.2f}"],
    }), hide_index=True, use_container_width=True)

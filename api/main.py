"""
Phase 15 — Serving layer.

    uvicorn api.main:app --reload --port 8000
    open http://localhost:8000/docs

Endpoints:
    GET  /health        liveness + which model is loaded
    POST /predict       probability of default only
    POST /risk-score    score and band
    POST /recommend     the full underwriting decision
    POST /explain       SHAP reason codes for one application
    POST /batch         score up to 1000 applications at once
    GET  /metrics       held-out performance of the deployed model
    GET  /drivers       global feature importance
"""
from __future__ import annotations

import time
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.schemas import (Application, BatchRequest, ExplainResponse, HealthResponse,
                         PredictResponse, RecommendResponse, RiskScoreResponse)
from api.service import ModelNotTrained, get_service
from src.utils.io import get_logger

logger = get_logger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        svc = get_service()
        logger.info("service ready: %s", svc.health())
    except Exception as exc:  # pragma: no cover
        logger.error("startup failed: %s", exc)
    yield


app = FastAPI(
    title="LoanWise — Risk-Based Loan Underwriting API",
    description=("Probability of default, risk grade, credit limit, risk-based price "
                 "and SHAP reason codes for consumer loan applications."),
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])


@app.middleware("http")
async def timing(request: Request, call_next):
    started = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Response-Time-ms"] = f"{(time.perf_counter() - started) * 1000:.1f}"
    return response


@app.exception_handler(ModelNotTrained)
async def model_missing(request: Request, exc: ModelNotTrained):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


def _band_definition(band: str) -> str:
    return {
        "Low": "Score 80-100 — approve at full requested amount",
        "Medium": "Score 60-79 — approve at a reduced limit",
        "High": "Score 40-59 — approve only on restricted terms",
        "Very High": "Score below 40 — decline",
    }.get(band, "")


# ----------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health():
    return get_service().health()


@app.post("/predict", response_model=PredictResponse, tags=["scoring"])
def predict(application: Application):
    svc = get_service()
    payload = application.model_dump()
    cleaned, pd_hat = svc.predict_proba([payload])
    from src.business.decision import risk_band, risk_score
    score = risk_score(pd_hat, svc.cfg)
    return PredictResponse(
        application_id=payload["application_id"],
        probability_of_default=round(float(pd_hat[0]), 4),
        risk_score=float(score[0]),
        risk_band=str(risk_band(score, svc.cfg)[0]),
        model=svc.bundle["model_name"],
        threshold=round(float(svc.bundle["threshold"]), 4),
    )


@app.post("/risk-score", response_model=RiskScoreResponse, tags=["scoring"])
def risk_score_endpoint(application: Application):
    svc = get_service()
    row = svc.risk_only([application.model_dump()]).iloc[0]
    return RiskScoreResponse(
        application_id=str(row["application_id"]),
        risk_score=float(row["risk_score"]),
        risk_band=str(row["risk_band"]),
        probability_of_default=float(row["probability_of_default"]),
        band_definition=_band_definition(str(row["risk_band"])),
    )


@app.post("/recommend", response_model=RecommendResponse, tags=["decision"])
def recommend(application: Application):
    svc = get_service()
    payload = application.model_dump()
    row = svc.score([payload]).iloc[0]
    try:
        reasons = svc.explain(payload)["narrative"]
    except Exception as exc:  # explanation must never block a decision
        logger.warning("explanation unavailable: %s", exc)
        reasons = []
    return RecommendResponse(
        application_id=str(row["application_id"]),
        decision=str(row["decision"]),
        probability_of_default=float(row["probability_of_default"]),
        risk_score=float(row["risk_score"]),
        risk_band=str(row["risk_band"]),
        requested_amount=float(row["requested_amount"]),
        recommended_amount=float(row["recommended_amount"]),
        recommended_rate=float(row["recommended_rate"]),
        monthly_emi=float(row["monthly_emi"]),
        expected_profit=float(row["expected_profit"]),
        expected_loss=float(row["expected_loss"]),
        breakeven_pd=float(row["breakeven_pd"]),
        binding_constraint=str(row["binding_constraint"]),
        policy_flags=[f for f in str(row["policy_flags"]).split(" | ") if f],
        key_reasons=reasons,
    )


@app.post("/explain", response_model=ExplainResponse, tags=["decision"])
def explain(application: Application):
    svc = get_service()
    try:
        result = svc.explain(application.model_dump())
    except ModelNotTrained:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"explanation failed: {exc}") from exc
    return ExplainResponse(**result)


@app.post("/batch", tags=["scoring"])
def batch(request: BatchRequest):
    svc = get_service()
    payload = [a.model_dump() for a in request.applications]
    decisions = svc.score(payload)
    approved = decisions["decision"].str.startswith("APPROVE")
    return {
        "count": len(decisions),
        "summary": {
            "approval_rate": round(float(approved.mean()), 4),
            "total_recommended_amount": float(decisions["recommended_amount"].sum()),
            "total_expected_profit": float(decisions["expected_profit"].sum()),
            "average_risk_score": round(float(decisions["risk_score"].mean()), 2),
            "band_mix": decisions["risk_band"].value_counts().to_dict(),
        },
        "decisions": decisions.replace({np.nan: None}).to_dict("records"),
    }


@app.get("/metrics", tags=["ops"])
def metrics():
    return get_service().portfolio_metrics()


@app.get("/drivers", tags=["ops"])
def drivers(top: int = 15):
    df = get_service().global_importance().head(top)
    return {"drivers": df.to_dict("records")}


if __name__ == "__main__":  # pragma: no cover
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)

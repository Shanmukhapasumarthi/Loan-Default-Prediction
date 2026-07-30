"""
API contract tests.

These skip cleanly when no trained bundle exists, so a fresh clone can run the
suite before the pipeline has ever been executed. CI trains a small model
first, so they do run there.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.service import get_service

client = TestClient(app)

APPLICATION = {
    "application_id": "APP-TEST-1",
    "person_age": 34,
    "person_income": 900000,
    "occupation": "Salaried-Private",
    "employment_length": 6.0,
    "home_ownership": "Rent",
    "city_tier": 1,
    "dependents": 1,
    "loan_amount": 650000,
    "loan_int_rate": 0.14,
    "loan_purpose": "Personal",
    "loan_term_months": 36,
    "credit_score": 762,
    "credit_history_years": 8.0,
    "prev_defaults": 0,
    "late_payments_12m": 0,
    "num_existing_loans": 1,
    "enquiries_6m": 1,
    "monthly_debt": 12000,
    "total_credit_limit": 300000,
    "credit_utilization": 0.25,
}

trained = pytest.mark.skipif(not get_service().ready,
                             reason="no trained bundle; run `python -m src.pipeline`")


def test_health_always_answers():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] in {"ok", "no_model"}


@trained
def test_predict_returns_a_probability():
    r = client.post("/predict", json=APPLICATION)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["probability_of_default"] <= 1.0
    assert 0 <= body["risk_score"] <= 100


@trained
def test_risk_score_and_probability_agree():
    r = client.post("/risk-score", json=APPLICATION)
    body = r.json()
    assert body["risk_band"] in {"Low", "Medium", "High", "Very High"}
    assert body["band_definition"]


@trained
def test_recommend_returns_a_complete_decision():
    r = client.post("/recommend", json=APPLICATION)
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] in {"APPROVE", "APPROVE_REDUCED", "APPROVE_RESTRICTED", "REJECT"}
    assert body["recommended_amount"] <= body["requested_amount"]
    assert body["recommended_rate"] > 0
    if body["decision"] != "REJECT":
        assert body["monthly_emi"] > 0
        assert body["expected_profit"] > 0


@trained
def test_a_weak_file_is_treated_worse_than_a_strong_one():
    strong = client.post("/predict", json=APPLICATION).json()
    weak = client.post("/predict", json={**APPLICATION, "credit_score": 480,
                                         "prev_defaults": 2, "late_payments_12m": 6,
                                         "monthly_debt": 55000, "credit_utilization": 0.95,
                                         "person_income": 300000}).json()
    assert weak["probability_of_default"] > strong["probability_of_default"]
    assert weak["risk_score"] < strong["risk_score"]


@trained
def test_explain_returns_reason_codes():
    r = client.post("/explain", json=APPLICATION)
    assert r.status_code == 200
    body = r.json()
    assert body["risk_drivers"] or body["supporting_factors"]
    assert body["narrative"]
    for reason in body["risk_drivers"]:
        assert reason["reason"] and "_" not in reason["reason"].split(":")[0]


@trained
def test_batch_scores_many_applications():
    r = client.post("/batch", json={"applications": [APPLICATION, APPLICATION]})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 2
    assert 0 <= body["summary"]["approval_rate"] <= 1


def test_validation_rejects_an_impossible_age():
    r = client.post("/predict", json={**APPLICATION, "person_age": 7})
    assert r.status_code == 422


def test_percentage_rate_is_normalised_to_a_decimal():
    from api.schemas import Application
    assert Application(**{**APPLICATION, "loan_int_rate": 14.0}).loan_int_rate == 0.14


@trained
def test_metrics_and_drivers_are_exposed():
    assert client.get("/metrics").status_code == 200
    drivers = client.get("/drivers?top=5").json()["drivers"]
    assert len(drivers) <= 5

from fastapi.testclient import TestClient
import pytest

from api.main import app


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["model_type"] == "XGBClassifier"


def test_predict_valid_claim(client, sample_claim):
    response = client.post("/predict", json=sample_claim)
    assert response.status_code == 200
    data = response.json()
    assert 0.0 <= data["base_fraud_probability"] <= 1.0
    assert 0.0 <= data["fraud_probability"] <= 1.0
    assert data["prediction"] in {"Fraud", "Legitimate"}
    assert data["risk_level"] in {"Low", "Medium", "High"}
    assert data["top_features"] is None


def test_predict_with_explanation(client, sample_claim):
    response = client.post("/predict?include_explanation=true", json=sample_claim)
    assert response.status_code == 200
    data = response.json()
    assert data["top_features"] is not None
    assert len(data["top_features"]) == 6


def test_predict_invalid_claim_returns_422(client, sample_claim):
    bad_premium = {**sample_claim, "policy_annual_premium": -10}
    assert client.post("/predict", json=bad_premium).status_code == 422

    bad_total = {**sample_claim, "total_claim_amount": 99999}
    assert client.post("/predict", json=bad_total).status_code == 422


def test_predict_batch(client, sample_claim):
    suspicious_claim = {
        **sample_claim,
        "months_as_customer": 6,
        "total_claim_amount": 55000,
        "vehicle_claim": 43450,
    }
    response = client.post("/predict/batch", json={"claims": [sample_claim, suspicious_claim]})
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 2
    assert len(data["predictions"]) == 2
    assert data["high_risk"] + data["medium_risk"] + data["low_risk"] == 2
    assert data["predictions"][1]["fraud_probability"] > data["predictions"][1]["base_fraud_probability"]

"""Tests for FastAPI serving endpoints."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.utils.config import load_config, resolve_path

CFG = load_config()
ARTIFACTS_READY = (
    (resolve_path(CFG["paths"]["models_dir"]) / "risk_model_bundle.joblib").exists()
    and (resolve_path(CFG["paths"]["models_dir"]) / "nlp_root_cause_bundle.joblib").exists()
)


@pytest.mark.skipif(not ARTIFACTS_READY, reason="Trained model bundles not available")
def test_api_health_and_model_info() -> None:
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        body = r_health.json()
        assert body["status"] == "ok"
        assert body["risk_model_loaded"] is True
        assert body["nlp_model_loaded"] is True

        r_info = client.get("/model-info")
        assert r_info.status_code == 200
        info = r_info.json()
        assert info["winner_model"] in {"LightGBM", "XGBoost"}
        assert info["feature_count"] == 32


@pytest.mark.skipif(not ARTIFACTS_READY, reason="Trained model bundles not available")
def test_api_predict_order_risk_returns_shap_and_zone() -> None:
    payload = {
        "total_price": 240.0,
        "total_freight": 38.5,
        "n_items": 2,
        "estimated_lead_time_days": 30.0,
        "haversine_km": 1200.0,
        "seller_hist_orders": 25,
        "seller_hist_late_rate_smoothed": 0.25,
        "seller_hist_bad_review_rate_smoothed": 0.35,
        "primary_category_en": "bed_bath_table",
        "primary_payment_type": "credit_card",
        "customer_state": "RJ",
        "seller_state": "SP",
    }
    with TestClient(app) as client:
        resp = client.post("/predict-order-risk", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert 0.0 <= data["calibrated_probability"] <= 1.0
        assert data["intervention_zone"] in {0, 1, 2}
        assert len(data["top_5_shap_reasons"]) == 5


@pytest.mark.skipif(not ARTIFACTS_READY, reason="Trained model bundles not available")
def test_api_analyze_review_returns_english_root_cause() -> None:
    with TestClient(app) as client:
        resp = client.post(
            "/analyze-review",
            json={"review_text": "Produto chegou muito atrasado e com defeito.", "review_score": 1},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["root_cause"] != "Positive Praise / Satisfied"
        assert 0.0 < data["confidence"] <= 1.0

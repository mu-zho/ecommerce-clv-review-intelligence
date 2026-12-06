"""Tests for FastAPI serving endpoints (real models locally or fast fixture fallback in CI)."""

from __future__ import annotations

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
import shap
from fastapi.testclient import TestClient

import src.api.main as api_main
from src.features.build_star_schema import PRE_DISPATCH_FEATURES
from src.models.calibration import ProbabilityCalibrator
from src.models.risk_model import prepare_feature_matrix
from src.utils.config import load_config, load_metrics_summary, resolve_path


def _build_ci_risk_bundle() -> dict[str, object]:
    """Build a lightweight LightGBM bundle for CI when models/risk_model_bundle.joblib is gitignored."""
    rng = np.random.default_rng(42)
    n = 120
    df = pd.DataFrame(
        {
            "total_price": rng.uniform(30.0, 500.0, n),
            "total_freight": rng.uniform(8.0, 65.0, n),
            "freight_to_price_ratio": rng.uniform(0.05, 0.5, n),
            "total_payment_value": rng.uniform(40.0, 560.0, n),
            "payment_to_price_ratio": rng.uniform(1.0, 1.3, n),
            "n_items": rng.integers(1, 5, n),
            "n_unique_products": rng.integers(1, 3, n),
            "n_unique_sellers": rng.integers(1, 2, n),
            "payment_installments": rng.integers(1, 10, n),
            "n_payment_types": rng.integers(1, 2, n),
            "estimated_lead_time_days": rng.uniform(7.0, 35.0, n),
            "approval_lag_hours": rng.uniform(0.1, 24.0, n),
            "total_weight_g": rng.uniform(150.0, 4000.0, n),
            "total_volume_cm3": rng.uniform(500.0, 20000.0, n),
            "avg_photos_qty": rng.uniform(1.0, 6.0, n),
            "avg_desc_length": rng.uniform(100.0, 1500.0, n),
            "haversine_km": rng.uniform(20.0, 2200.0, n),
            "geo_missing_flag": rng.integers(0, 2, n),
            "is_cross_state": rng.integers(0, 2, n),
            "purchase_dow": rng.integers(0, 7, n),
            "purchase_hour": rng.integers(0, 24, n),
            "purchase_month": rng.integers(1, 13, n),
            "is_weekend": rng.integers(0, 2, n),
            "seller_hist_orders": rng.integers(0, 80, n),
            "seller_hist_late_rate_smoothed": rng.uniform(0.02, 0.35, n),
            "seller_hist_avg_delay_days": rng.uniform(0.0, 4.0, n),
            "seller_hist_review_orders": rng.integers(0, 75, n),
            "seller_hist_bad_review_rate_smoothed": rng.uniform(0.04, 0.45, n),
            "primary_category_en": rng.choice(["bed_bath_table", "health_beauty", "watches_gifts"], n),
            "primary_payment_type": rng.choice(["credit_card", "boleto"], n),
            "customer_state": rng.choice(["SP", "RJ", "MG"], n),
            "seller_state": rng.choice(["SP", "PR"], n),
        }
    )
    y = (
        df["seller_hist_bad_review_rate_smoothed"].to_numpy()
        + 0.005 * df["estimated_lead_time_days"].to_numpy()
        > 0.34
    ).astype(int)
    X, enc, med = prepare_feature_matrix(df, fit=True)
    clf = lgb.LGBMClassifier(n_estimators=12, num_leaves=7, random_state=42, verbosity=-1)
    clf.fit(X, y)
    metrics = load_metrics_summary()
    opt_t = metrics.get("intervention", {}).get("optimized_thresholds", {})
    return {
        "winner_name": "LightGBM",
        "model": clf,
        "calibrator": ProbabilityCalibrator(method="raw"),
        "encoder": enc,
        "medians": med,
        "feature_names": list(PRE_DISPATCH_FEATURES),
        "t_low": float(opt_t.get("t_low", 0.1961)),
        "t_high": float(opt_t.get("t_high", 0.4834)),
        "intervention_params": metrics.get("intervention", {}).get("unit_economics", {}),
    }


@pytest.fixture(autouse=True)
def _ensure_api_artifacts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use real bundles when trained locally, or fall back seamlessly to CI fixture + app/data NLP bundle."""
    cfg = load_config()
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    risk_exists = (models_dir / "risk_model_bundle.joblib").exists()
    if risk_exists:
        yield
        return

    ci_bundle = _build_ci_risk_bundle()
    nlp_path = resolve_path("app/data/nlp_root_cause_bundle.joblib")

    def _ci_load() -> None:
        api_main.state.cfg = cfg
        api_main.state.metrics_summary = load_metrics_summary()
        api_main.state.risk_bundle = ci_bundle
        api_main.state.explainer = shap.TreeExplainer(ci_bundle["model"])
        api_main.state.nlp_bundle = joblib.load(nlp_path)

    monkeypatch.setattr(api_main, "load_artifacts", _ci_load)
    _ci_load()
    yield


def test_api_health_and_model_info() -> None:
    with TestClient(api_main.app) as client:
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
    with TestClient(api_main.app) as client:
        resp = client.post("/predict-order-risk", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert 0.0 <= data["calibrated_probability"] <= 1.0
        assert data["intervention_zone"] in {0, 1, 2}
        assert len(data["top_5_shap_reasons"]) == 5


def test_api_analyze_review_returns_english_root_cause() -> None:
    with TestClient(api_main.app) as client:
        resp = client.post(
            "/analyze-review",
            json={"review_text": "Produto chegou muito atrasado e com defeito.", "review_score": 1},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["root_cause"] != "Positive Praise / Satisfied"
        assert 0.0 < data["confidence"] <= 1.0


def test_api_rejects_invalid_payload() -> None:
    with TestClient(api_main.app) as client:
        resp = client.post("/predict-order-risk", json={"total_price": -10.0, "total_freight": 10.0})
        assert resp.status_code == 422

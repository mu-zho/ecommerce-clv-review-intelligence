"""FastAPI serving service for Pre-Dispatch Bad-Review Risk & Portuguese Review Root-Cause NLP."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.models.intervention_engine import assign_intervention_zones
from src.models.risk_model import extract_top_shap_reasons, prepare_feature_matrix
from src.nlp.root_cause import analyze_review_text
from src.utils.config import load_config, load_metrics_summary, resolve_path


class OrderRiskRequest(BaseModel):
    """Pre-dispatch order payload (strictly pre-dispatch features only)."""

    total_price: float = Field(..., ge=0.0, examples=[149.90])
    total_freight: float = Field(..., ge=0.0, examples=[28.50])
    total_payment_value: float | None = Field(default=None, ge=0.0)
    n_items: int = Field(default=1, ge=1)
    n_unique_products: int = Field(default=1, ge=1)
    n_unique_sellers: int = Field(default=1, ge=1)
    payment_installments: int = Field(default=1, ge=0)
    n_payment_types: int = Field(default=1, ge=1)
    estimated_lead_time_days: float = Field(default=22.0, ge=0.0)
    approval_lag_hours: float = Field(default=0.5, ge=0.0)
    total_weight_g: float = Field(default=850.0, ge=0.0)
    total_volume_cm3: float = Field(default=4500.0, ge=0.0)
    avg_photos_qty: float = Field(default=2.0, ge=0.0)
    avg_desc_length: float = Field(default=600.0, ge=0.0)
    haversine_km: float = Field(default=450.0, ge=0.0)
    geo_missing_flag: int = Field(default=0, ge=0, le=1)
    purchase_dow: int = Field(default=2, ge=0, le=6)
    purchase_hour: int = Field(default=14, ge=0, le=23)
    purchase_month: int = Field(default=6, ge=1, le=12)
    seller_hist_orders: int = Field(default=15, ge=0)
    seller_hist_late_rate_smoothed: float = Field(default=0.08, ge=0.0, le=1.0)
    seller_hist_avg_delay_days: float = Field(default=0.5, ge=0.0)
    seller_hist_review_orders: int = Field(default=12, ge=0)
    seller_hist_bad_review_rate_smoothed: float = Field(default=0.14, ge=0.0, le=1.0)
    primary_category_en: str = Field(default="bed_bath_table")
    primary_payment_type: str = Field(default="credit_card")
    customer_state: str = Field(default="SP", min_length=2, max_length=20)
    seller_state: str = Field(default="SP", min_length=2, max_length=20)


class ShapReason(BaseModel):
    feature: str
    label: str
    feature_value: float | str
    shap_value: float
    direction: str


class OrderRiskResponse(BaseModel):
    raw_probability: float
    calibrated_probability: float
    risk_tier: str
    intervention_zone: int
    recommended_action: str
    expected_unmitigated_loss_brl: float
    expected_intervention_cost_brl: float
    expected_net_benefit_brl: float
    top_5_shap_reasons: list[ShapReason]


class ReviewAnalyzeRequest(BaseModel):
    review_text: str = Field(..., min_length=1, examples=["Produto chegou muito atrasado e a caixa veio amassada."])
    review_score: int | None = Field(default=None, ge=1, le=5)


class ReviewAnalyzeResponse(BaseModel):
    root_cause: str
    confidence: float
    severity: str
    matched_keywords: list[str]
    cleaned_text: str


class AppState:
    cfg: dict[str, Any] = {}
    metrics_summary: dict[str, Any] = {}
    risk_bundle: dict[str, Any] | None = None
    nlp_bundle: dict[str, Any] | None = None
    explainer: shap.TreeExplainer | None = None


state = AppState()


def load_artifacts() -> None:
    """Load configuration, model bundles, SHAP explainer, and metrics summary."""
    state.cfg = load_config()
    state.metrics_summary = load_metrics_summary()
    models_dir = resolve_path(state.cfg["paths"]["models_dir"])

    risk_path = models_dir / "risk_model_bundle.joblib"
    if risk_path.exists():
        state.risk_bundle = joblib.load(risk_path)
        state.explainer = shap.TreeExplainer(state.risk_bundle["model"])

    nlp_path = models_dir / "nlp_root_cause_bundle.joblib"
    if not nlp_path.exists():
        nlp_path = resolve_path("app/data/nlp_root_cause_bundle.joblib")
    if nlp_path.exists():
        state.nlp_bundle = joblib.load(nlp_path)


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_artifacts()
    yield


app = FastAPI(
    title="Olist CLV, Risk & Review Root-Cause Intelligence API",
    description="REST API for pre-dispatch bad-review risk scoring (calibrated LightGBM + SHAP) and Portuguese review root-cause classification.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, Any]:
    """Service liveness and artifact readiness endpoint."""
    return {
        "status": "ok",
        "risk_model_loaded": state.risk_bundle is not None,
        "nlp_model_loaded": state.nlp_bundle is not None,
        "metrics_loaded": bool(state.metrics_summary),
    }


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    """Return deployed model metadata, calibration summary, thresholds, and evaluation metrics."""
    if not state.risk_bundle:
        load_artifacts()
    if not state.risk_bundle:
        raise HTTPException(status_code=503, detail="Risk model bundle not found.")
    risk_summary = state.metrics_summary.get("risk_model", {})
    interv_summary = state.metrics_summary.get("intervention", {})
    return {
        "winner_model": state.risk_bundle["winner_name"],
        "calibration_method": risk_summary.get("calibration_selection_val", {}).get("selected_method"),
        "feature_count": len(state.risk_bundle["feature_names"]),
        "temporal_splits": risk_summary.get("temporal_splits", {}),
        "holdout_test_metrics": risk_summary.get("holdout_test_metrics", {}),
        "optimized_thresholds": {
            "t_low": state.risk_bundle.get("t_low"),
            "t_high": state.risk_bundle.get("t_high"),
        },
        "intervention_summary_test": interv_summary.get("holdout_test_policy", {}),
        "top_10_shap_features": risk_summary.get("top_10_shap_features", []),
    }


@app.post("/predict-order-risk", response_model=OrderRiskResponse)
def predict_order_risk(payload: OrderRiskRequest) -> OrderRiskResponse:
    """Score pre-dispatch bad-review probability with Top-5 SHAP reasons and 3-zone ROI action."""
    if not state.risk_bundle or not state.explainer:
        load_artifacts()
    if not state.risk_bundle or not state.explainer:
        raise HTTPException(status_code=503, detail="Risk model bundle not loaded.")

    bundle = state.risk_bundle
    total_pay = (
        payload.total_payment_value
        if payload.total_payment_value is not None
        else payload.total_price + payload.total_freight
    )
    row = {
        "total_price": payload.total_price,
        "total_freight": payload.total_freight,
        "freight_to_price_ratio": payload.total_freight / max(payload.total_price, 1.0),
        "total_payment_value": total_pay,
        "payment_to_price_ratio": total_pay / max(payload.total_price, 1.0),
        "n_items": payload.n_items,
        "n_unique_products": payload.n_unique_products,
        "n_unique_sellers": payload.n_unique_sellers,
        "payment_installments": payload.payment_installments,
        "n_payment_types": payload.n_payment_types,
        "estimated_lead_time_days": payload.estimated_lead_time_days,
        "approval_lag_hours": payload.approval_lag_hours,
        "total_weight_g": payload.total_weight_g,
        "total_volume_cm3": payload.total_volume_cm3,
        "avg_photos_qty": payload.avg_photos_qty,
        "avg_desc_length": payload.avg_desc_length,
        "haversine_km": payload.haversine_km,
        "geo_missing_flag": payload.geo_missing_flag,
        "is_cross_state": int(payload.customer_state.upper() != payload.seller_state.upper()),
        "purchase_dow": payload.purchase_dow,
        "purchase_hour": payload.purchase_hour,
        "purchase_month": payload.purchase_month,
        "is_weekend": int(payload.purchase_dow >= 5),
        "seller_hist_orders": payload.seller_hist_orders,
        "seller_hist_late_rate_smoothed": payload.seller_hist_late_rate_smoothed,
        "seller_hist_avg_delay_days": payload.seller_hist_avg_delay_days,
        "seller_hist_review_orders": payload.seller_hist_review_orders,
        "seller_hist_bad_review_rate_smoothed": payload.seller_hist_bad_review_rate_smoothed,
        "primary_category_en": payload.primary_category_en,
        "primary_payment_type": payload.primary_payment_type,
        "customer_state": payload.customer_state.upper(),
        "seller_state": payload.seller_state.upper(),
    }

    df_row = pd.DataFrame([row])
    X_row, _, _ = prepare_feature_matrix(
        df_row,
        encoder=bundle["encoder"],
        medians=bundle["medians"],
        fit=False,
    )

    raw_prob = float(bundle["model"].predict_proba(X_row)[0, 1])
    cal_prob = float(bundle["calibrator"].predict(np.array([raw_prob]))[0])

    shap_raw = state.explainer.shap_values(X_row)
    if isinstance(shap_raw, list):
        shap_vec = np.asarray(shap_raw[-1], dtype=np.float64)[0]
    elif getattr(shap_raw, "ndim", 2) == 3:
        shap_vec = np.asarray(shap_raw[:, :, -1], dtype=np.float64)[0]
    else:
        shap_vec = np.asarray(shap_raw, dtype=np.float64)[0]

    reasons = extract_top_shap_reasons(shap_vec, X_row.iloc[0], bundle["feature_names"], top_k=5)

    t_low = float(bundle.get("t_low", 0.16))
    t_high = float(bundle.get("t_high", 0.25))
    params = bundle.get("intervention_params", state.cfg.get("intervention", {}))

    zone = int(assign_intervention_zones(np.array([cal_prob]), t_low, t_high)[0])
    zone_labels = {
        0: ("Low Risk", "Zone 0: No Action"),
        1: ("Elevated Risk", "Zone 1: Proactive CS Alert"),
        2: ("High Risk", "Zone 2: Voucher + Priority Logistics"),
    }
    risk_tier, rec_action = zone_labels[zone]

    loss_mult = float(params.get("bad_review_direct_loss_rate", 0.30)) + (
        float(params.get("gross_margin_rate", 0.22))
        * float(params.get("reputation_churn_multiplier", 0.35))
    )
    exp_loss = cal_prob * total_pay * loss_mult
    if zone == 2:
        cost = float(params.get("zone2_voucher_logistics_cost_brl", 18.0))
        mitig = float(params.get("zone2_mitigation_rate", 0.42))
    elif zone == 1:
        cost = float(params.get("zone1_cs_cost_brl", 2.5))
        mitig = float(params.get("zone1_mitigation_rate", 0.18))
    else:
        cost = 0.0
        mitig = 0.0

    exp_net = exp_loss * mitig - cost

    return OrderRiskResponse(
        raw_probability=round(raw_prob, 4),
        calibrated_probability=round(cal_prob, 4),
        risk_tier=risk_tier,
        intervention_zone=zone,
        recommended_action=rec_action,
        expected_unmitigated_loss_brl=round(exp_loss, 2),
        expected_intervention_cost_brl=round(cost, 2),
        expected_net_benefit_brl=round(exp_net, 2),
        top_5_shap_reasons=[ShapReason(**r) for r in reasons],
    )


@app.post("/analyze-review", response_model=ReviewAnalyzeResponse)
def analyze_review(payload: ReviewAnalyzeRequest) -> ReviewAnalyzeResponse:
    """Classify a Portuguese customer review into an English root-cause category."""
    if not state.nlp_bundle:
        load_artifacts()
    if not state.nlp_bundle:
        raise HTTPException(status_code=503, detail="NLP root-cause bundle not loaded.")

    res = analyze_review_text(
        payload.review_text,
        state.nlp_bundle,
        review_score=payload.review_score,
    )
    return ReviewAnalyzeResponse(
        root_cause=res["root_cause"],
        confidence=res["confidence"],
        severity=res["severity"],
        matched_keywords=res["matched_keywords"],
        cleaned_text=res["cleaned_text"],
    )

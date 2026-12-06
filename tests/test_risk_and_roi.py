"""Tests for Pre-Dispatch Risk calibration, SHAP explanations, and 3-Zone Intervention ROI."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest

from src.models.intervention_engine import (
    assign_intervention_zones,
    evaluate_policy,
    optimize_thresholds,
)
from src.models.risk_model import compute_ece, extract_top_shap_reasons
from src.utils.config import load_config, load_metrics_summary, resolve_path

CFG = load_config()
BUNDLE_PATH = resolve_path(CFG["paths"]["models_dir"]) / "risk_model_bundle.joblib"
_LOCAL_PREDS = resolve_path(CFG["paths"]["processed_dir"]) / "test_risk_predictions.parquet"
TEST_PREDS_PATH = _LOCAL_PREDS if _LOCAL_PREDS.exists() else resolve_path("app/data/test_risk_predictions.parquet")


def test_compute_ece_zero_for_perfect_predictions() -> None:
    y = np.array([0, 0, 1, 1])
    p = np.array([0.0, 0.0, 1.0, 1.0])
    assert compute_ece(y, p, n_bins=5) == pytest.approx(0.0, abs=1e-9)


def test_optimize_thresholds_respects_capacity_constraints() -> None:
    rng = np.random.default_rng(12)
    probs = rng.beta(2.0, 10.0, size=1000)
    values = rng.uniform(50.0, 400.0, size=1000)
    params = CFG["intervention"]

    t_low, t_high, res = optimize_thresholds(probs, values, params)
    assert t_low < t_high
    assert res["total_intervened_share_pct"] <= 100.0 * params["max_total_intervention_rate"] + 0.5
    assert res["zone2_share_pct"] <= 100.0 * params["max_zone2_intervention_rate"] + 0.5


def test_assign_intervention_zones_and_evaluate_policy() -> None:
    probs = np.array([0.05, 0.25, 0.60])
    vals = np.array([100.0, 200.0, 300.0])
    zones = assign_intervention_zones(probs, t_low=0.15, t_high=0.45)
    assert list(zones) == [0, 1, 2]
    res = evaluate_policy(probs, vals, 0.15, 0.45, CFG["intervention"])
    assert res["zone0_no_action_count"] == 1
    assert res["zone1_cs_alert_count"] == 1
    assert res["zone2_voucher_priority_count"] == 1


def test_extract_top_shap_reasons_returns_five_items() -> None:
    feats = ["f1", "f2", "f3", "f4", "f5", "f6"]
    shap_row = np.array([0.5, -0.1, 0.8, 0.02, -0.4, 0.3])
    feat_row = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], index=feats)
    reasons = extract_top_shap_reasons(shap_row, feat_row, feats, top_k=5)
    assert len(reasons) == 5
    assert reasons[0]["feature"] == "f3"
    assert reasons[0]["direction"] == "increases_risk"


def test_holdout_predictions_calibrated_and_roi_positive() -> None:
    if BUNDLE_PATH.exists():
        bundle = joblib.load(BUNDLE_PATH)
        t_low = float(bundle["t_low"])
        t_high = float(bundle["t_high"])
    else:
        opt_t = load_metrics_summary()["intervention"]["optimized_thresholds"]
        t_low = float(opt_t["t_low"])
        t_high = float(opt_t["t_high"])

    df = pd.read_parquet(TEST_PREDS_PATH)
    assert df["pred_prob_calibrated"].between(0.0, 1.0).all()
    ece = compute_ece(df["is_bad_review"].to_numpy(), df["pred_prob_calibrated"].to_numpy())
    assert 0.0 <= ece < 0.10

    res = evaluate_policy(
        df["pred_prob_calibrated"].to_numpy(),
        df["total_payment_value"].to_numpy(),
        t_low,
        t_high,
        CFG["intervention"],
        y_true=df["is_bad_review"].to_numpy(),
    )
    assert res["realized_net_benefit_brl"] > 0.0
    assert res["total_intervened_share_pct"] <= 25.0

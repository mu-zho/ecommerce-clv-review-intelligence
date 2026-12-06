"""Evidently AI temporal data & prediction drift report (2017/early-2018 Train vs 2018 Holdout)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from src.models.risk_model import prepare_feature_matrix
from src.utils.config import load_config, resolve_path, update_metrics_summary

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

MONITORED_FEATURES: list[str] = [
    "total_price",
    "total_freight",
    "freight_to_price_ratio",
    "total_payment_value",
    "estimated_lead_time_days",
    "approval_lag_hours",
    "haversine_km",
    "is_cross_state",
    "n_items",
    "payment_installments",
    "total_weight_g",
    "seller_hist_orders",
    "seller_hist_late_rate_smoothed",
    "seller_hist_bad_review_rate_smoothed",
    "primary_category_en",
    "primary_payment_type",
    "customer_state",
    "seller_state",
]


def run_drift_report(config_path: str | Path | None = None) -> dict[str, Any]:
    """Compare Train reference window vs Holdout Test window using Evidently DataDriftPreset."""
    cfg = load_config(config_path)
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    drift_html_path = resolve_path(cfg["paths"]["drift_report_path"])
    drift_html_path.parent.mkdir(parents=True, exist_ok=True)

    mart = pd.read_parquet(processed_dir / "mart_order_risk_features.parquet")
    mart["purchase_ts"] = pd.to_datetime(mart["purchase_ts"])
    df = mart[mart["review_score"].notna()].copy()

    train_end = pd.Timestamp(cfg["temporal_splits"]["train_end"])
    val_end = pd.Timestamp(cfg["temporal_splits"]["val_end"])

    ref_df = df[df["purchase_ts"] < train_end].copy()
    cur_df = df[df["purchase_ts"] >= val_end].copy()

    # Include calibrated predicted risk score for prediction drift monitoring
    bundle = joblib.load(models_dir / "risk_model_bundle.joblib")
    X_ref, _, _ = prepare_feature_matrix(
        ref_df, encoder=bundle["encoder"], medians=bundle["medians"], fit=False
    )
    X_cur, _, _ = prepare_feature_matrix(
        cur_df, encoder=bundle["encoder"], medians=bundle["medians"], fit=False
    )
    ref_df["predicted_bad_review_risk"] = bundle["calibrator"].predict(
        bundle["model"].predict_proba(X_ref)[:, 1]
    )
    cur_df["predicted_bad_review_risk"] = bundle["calibrator"].predict(
        bundle["model"].predict_proba(X_cur)[:, 1]
    )

    cols = MONITORED_FEATURES + ["predicted_bad_review_risk"]
    ref_sub = ref_df[cols].copy()
    cur_sub = cur_df[cols].copy()

    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(reference_data=ref_sub, current_data=cur_sub)
    snapshot.save_html(str(drift_html_path))

    snap_dict = snapshot.dict()
    drifted_count = 0
    drift_share = 0.0
    column_drifts: list[dict[str, Any]] = []

    for m in snap_dict.get("metrics", []):
        m_cfg = m.get("config", {})
        m_type = str(m_cfg.get("type", ""))
        if "DriftedColumnsCount" in m_type:
            val = m.get("value", {})
            drifted_count = int(round(float(val.get("count", 0))))
            drift_share = round(float(val.get("share", 0.0)), 4)
        elif "ValueDrift" in m_type:
            col = str(m_cfg.get("column", ""))
            method = str(m_cfg.get("method", ""))
            thresh = float(m_cfg.get("threshold", 0.05))
            stat_val = float(m.get("value", 0.0))
            is_p_val = "p_value" in method.lower()
            is_drifted = (stat_val < thresh) if is_p_val else (stat_val >= thresh)

            # Compute interpretable distribution shift summary
            if pd.api.types.is_numeric_dtype(ref_sub[col]):
                ref_mean = round(float(ref_sub[col].mean()), 3)
                cur_mean = round(float(cur_sub[col].mean()), 3)
                shift_info = f"{ref_mean} -> {cur_mean}"
            else:
                ref_top = str(ref_sub[col].mode().iloc[0]) if len(ref_sub) else "n/a"
                cur_top = str(cur_sub[col].mode().iloc[0]) if len(cur_sub) else "n/a"
                shift_info = f"top: {ref_top} -> {cur_top}"

            column_drifts.append(
                {
                    "column": col,
                    "method": method,
                    "threshold": thresh,
                    "stat_value": round(stat_val, 5),
                    "drifted": bool(is_drifted),
                    "shift_summary": shift_info,
                }
            )

    column_drifts.sort(key=lambda r: (not r["drifted"], -r["stat_value"] if "p_value" not in r["method"].lower() else r["stat_value"]))

    drift_metrics: dict[str, Any] = {
        "reference_window": f"< {cfg['temporal_splits']['train_end']}",
        "current_window": f">= {cfg['temporal_splits']['val_end']}",
        "reference_rows": int(len(ref_sub)),
        "current_rows": int(len(cur_sub)),
        "monitored_columns": len(cols),
        "drifted_columns_count": drifted_count,
        "drift_share_pct": round(100.0 * drift_share, 2),
        "html_report_path": str(cfg["paths"]["drift_report_path"]),
        "column_drifts": column_drifts,
    }

    update_metrics_summary("monitoring", drift_metrics, cfg["paths"]["metrics_summary_path"])
    logger.info(
        "Evidently drift report saved to %s | Drifted %d/%d columns (%.1f%%)",
        drift_html_path,
        drifted_count,
        len(cols),
        100.0 * drift_share,
    )
    return drift_metrics


if __name__ == "__main__":
    run_drift_report()

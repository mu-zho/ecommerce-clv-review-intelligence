"""Pre-Dispatch Bad-Review Risk Model (LightGBM vs XGBoost, Optuna, MLflow, Calibration, SHAP)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import optuna
import pandas as pd
import shap
import xgboost as xgb
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import OrdinalEncoder

from src.features.build_star_schema import (
    FORBIDDEN_POST_DISPATCH_COLUMNS,
    PRE_DISPATCH_CATEGORICAL_FEATURES,
    PRE_DISPATCH_FEATURES,
    PRE_DISPATCH_NUMERIC_FEATURES,
)
from src.models.calibration import ProbabilityCalibrator
from src.utils.config import load_config, resolve_path, update_metrics_summary

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

FEATURE_HUMAN_LABELS: dict[str, str] = {
    "total_price": "Order Merchandise Value (BRL)",
    "total_freight": "Shipping Freight Fee (BRL)",
    "freight_to_price_ratio": "Freight-to-Price Ratio",
    "total_payment_value": "Total Payment Value (BRL)",
    "payment_to_price_ratio": "Payment-to-Price Ratio",
    "n_items": "Total Items in Order",
    "n_unique_products": "Distinct Products Count",
    "n_unique_sellers": "Distinct Sellers Count",
    "payment_installments": "Installments Count",
    "n_payment_types": "Payment Methods Count",
    "estimated_lead_time_days": "Promised Delivery Lead Time (Days)",
    "approval_lag_hours": "Payment Approval Lag (Hours)",
    "total_weight_g": "Total Package Weight (g)",
    "total_volume_cm3": "Total Package Volume (cm3)",
    "avg_photos_qty": "Average Product Photos",
    "avg_desc_length": "Average Product Description Length",
    "haversine_km": "Seller-to-Customer Distance (km)",
    "geo_missing_flag": "Missing Zip Geolocation Flag",
    "is_cross_state": "Cross-State Shipment Flag",
    "purchase_dow": "Purchase Day of Week",
    "purchase_hour": "Purchase Hour of Day",
    "purchase_month": "Purchase Month",
    "is_weekend": "Weekend Purchase Flag",
    "seller_hist_orders": "Seller Prior Observable Orders",
    "seller_hist_late_rate_smoothed": "Seller Historical Late Rate (As-Of)",
    "seller_hist_avg_delay_days": "Seller Historical Avg Delay Days (As-Of)",
    "seller_hist_review_orders": "Seller Prior Reviewed Orders (As-Of)",
    "seller_hist_bad_review_rate_smoothed": "Seller Historical Bad-Review Rate (As-Of)",
    "primary_category_en": "Product Category",
    "primary_payment_type": "Primary Payment Method",
    "customer_state": "Customer State",
    "seller_state": "Seller State",
}


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over uniform [0, 1] bins."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        low, high = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (p >= low) & (p <= high)
        else:
            mask = (p >= low) & (p < high)
        if np.any(mask):
            acc = float(np.mean(y[mask]))
            conf = float(np.mean(p[mask]))
            ece += (float(np.sum(mask)) / max(n, 1)) * abs(acc - conf)
    return float(ece)


def compute_lift_at_k(y_true: np.ndarray, y_prob: np.ndarray, top_frac: float) -> float:
    """Compute precision@top_frac divided by overall base rate."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    k = max(1, int(len(y) * top_frac))
    order = np.argsort(-p)[:k]
    base_rate = float(np.mean(y))
    return float(np.mean(y[order]) / max(base_rate, 1e-9))


def prepare_feature_matrix(
    df: pd.DataFrame,
    encoder: OrdinalEncoder | None = None,
    medians: dict[str, float] | None = None,
    fit: bool = False,
) -> tuple[pd.DataFrame, OrdinalEncoder, dict[str, float]]:
    """Build strictly pre-dispatch feature matrix with train-only imputation & encoding."""
    # Safety assertion: zero forbidden post-dispatch columns allowed
    overlap = set(PRE_DISPATCH_FEATURES) & FORBIDDEN_POST_DISPATCH_COLUMNS
    if overlap:
        raise AssertionError(f"Leakage detected! Forbidden columns in features: {overlap}")

    x = df[PRE_DISPATCH_FEATURES].copy()

    if fit or medians is None:
        medians = {
            col: float(pd.to_numeric(x[col], errors="coerce").median())
            for col in PRE_DISPATCH_NUMERIC_FEATURES
        }
    for col in PRE_DISPATCH_NUMERIC_FEATURES:
        x[col] = pd.to_numeric(x[col], errors="coerce").fillna(medians[col]).astype(np.float64)

    for col in PRE_DISPATCH_CATEGORICAL_FEATURES:
        x[col] = x[col].fillna("unknown").astype(str)

    if fit or encoder is None:
        encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-1,
        )
        x[PRE_DISPATCH_CATEGORICAL_FEATURES] = encoder.fit_transform(
            x[PRE_DISPATCH_CATEGORICAL_FEATURES]
        )
    else:
        x[PRE_DISPATCH_CATEGORICAL_FEATURES] = encoder.transform(
            x[PRE_DISPATCH_CATEGORICAL_FEATURES]
        )

    for col in PRE_DISPATCH_CATEGORICAL_FEATURES:
        x[col] = x[col].astype(np.float64)

    return x, encoder, medians


def extract_top_shap_reasons(
    shap_row: np.ndarray,
    feature_row: pd.Series,
    feature_names: list[str],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Format top-k SHAP contributors for a single order prediction."""
    idx_sorted = np.argsort(-np.abs(shap_row))[:top_k]
    reasons: list[dict[str, Any]] = []
    for idx in idx_sorted:
        fname = feature_names[int(idx)]
        sval = float(shap_row[int(idx)])
        fval = feature_row[fname]
        reasons.append(
            {
                "feature": fname,
                "label": FEATURE_HUMAN_LABELS.get(fname, fname),
                "feature_value": float(fval) if isinstance(fval, (int, float, np.number)) else str(fval),
                "shap_value": round(sval, 5),
                "direction": "increases_risk" if sval > 0 else "reduces_risk",
            }
        )
    return reasons


def run_risk_modeling(config_path: str | Path | None = None) -> dict[str, Any]:
    """Train, tune, calibrate, explain, and evaluate Pre-Dispatch Bad-Review Risk models."""
    cfg = load_config(config_path)
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)

    mart = pd.read_parquet(processed_dir / "mart_order_risk_features.parquet")
    mart["purchase_ts"] = pd.to_datetime(mart["purchase_ts"])

    # Include ALL reviewed orders (do NOT filter to order_status == 'delivered' -> avoid selection bias)
    df = mart[mart["review_score"].notna()].copy()
    df["is_bad_review"] = (df["review_score"] <= cfg["risk_model"]["bad_review_threshold"]).astype(int)

    train_end = pd.Timestamp(cfg["temporal_splits"]["train_end"])
    val_end = pd.Timestamp(cfg["temporal_splits"]["val_end"])

    train_df = df[df["purchase_ts"] < train_end].copy()
    val_df = df[(df["purchase_ts"] >= train_end) & (df["purchase_ts"] < val_end)].copy()
    test_df = df[df["purchase_ts"] >= val_end].copy()

    # Strict temporal ordering assertions
    assert train_df["purchase_ts"].max() < val_df["purchase_ts"].min()
    assert val_df["purchase_ts"].max() < test_df["purchase_ts"].min()

    X_train, encoder, medians = prepare_feature_matrix(train_df, fit=True)
    X_val, _, _ = prepare_feature_matrix(val_df, encoder=encoder, medians=medians, fit=False)
    X_test, _, _ = prepare_feature_matrix(test_df, encoder=encoder, medians=medians, fit=False)

    y_train = train_df["is_bad_review"].to_numpy(dtype=np.int32)
    y_val = val_df["is_bad_review"].to_numpy(dtype=np.int32)
    y_test = test_df["is_bad_review"].to_numpy(dtype=np.int32)

    seed = int(cfg["risk_model"]["random_seed"])
    n_trials = int(cfg["risk_model"]["optuna_trials"])
    pos_weight = float((len(y_train) - y_train.sum()) / max(y_train.sum(), 1))

    mlruns_dir = resolve_path(cfg["paths"]["mlflow_tracking_uri"])
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    mlflow_db = mlruns_dir / "mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{mlflow_db.as_posix()}")
    mlflow.set_experiment(cfg["risk_model"]["mlflow_experiment"])

    # Optuna tuning for LightGBM
    def lgb_objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 150, 500),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "min_child_samples": trial.suggest_int("min_child_samples", 30, 150),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "random_state": seed,
            "n_jobs": -1,
            "verbose": -1,
        }
        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        p_val = model.predict_proba(X_val)[:, 1]
        return float(average_precision_score(y_val, p_val))

    lgb_study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    lgb_study.optimize(lgb_objective, n_trials=n_trials)

    best_lgb = lgb.LGBMClassifier(
        **lgb_study.best_params,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    best_lgb.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    lgb_val_prob = best_lgb.predict_proba(X_val)[:, 1]
    lgb_val_metrics = {
        "roc_auc": round(float(roc_auc_score(y_val, lgb_val_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_val, lgb_val_prob)), 4),
        "brier": round(float(brier_score_loss(y_val, lgb_val_prob)), 4),
        "logloss": round(float(log_loss(y_val, lgb_val_prob)), 4),
    }

    with mlflow.start_run(run_name="lightgbm_best"):
        mlflow.log_params(lgb_study.best_params)
        mlflow.log_param("pos_weight_reference", round(pos_weight, 2))
        mlflow.log_metrics({f"val_{k}": v for k, v in lgb_val_metrics.items()})

    # Optuna tuning for XGBoost
    def xgb_objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 150, 500),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "min_child_weight": trial.suggest_int("min_child_weight", 10, 100),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "random_state": seed,
            "n_jobs": -1,
            "eval_metric": "aucpr",
            "early_stopping_rounds": 30,
            "tree_method": "hist",
        }
        model = xgb.XGBClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        p_val = model.predict_proba(X_val)[:, 1]
        return float(average_precision_score(y_val, p_val))

    xgb_study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    xgb_study.optimize(xgb_objective, n_trials=n_trials)

    best_xgb = xgb.XGBClassifier(
        **xgb_study.best_params,
        random_state=seed,
        n_jobs=-1,
        eval_metric="aucpr",
        early_stopping_rounds=30,
        tree_method="hist",
    )
    best_xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    xgb_val_prob = best_xgb.predict_proba(X_val)[:, 1]
    xgb_val_metrics = {
        "roc_auc": round(float(roc_auc_score(y_val, xgb_val_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_val, xgb_val_prob)), 4),
        "brier": round(float(brier_score_loss(y_val, xgb_val_prob)), 4),
        "logloss": round(float(log_loss(y_val, xgb_val_prob)), 4),
    }

    with mlflow.start_run(run_name="xgboost_best"):
        mlflow.log_params(xgb_study.best_params)
        mlflow.log_metrics({f"val_{k}": v for k, v in xgb_val_metrics.items()})

    # Select winner strictly on validation PR-AUC
    if lgb_val_metrics["pr_auc"] >= xgb_val_metrics["pr_auc"]:
        winner_name = "LightGBM"
        winner_model = best_lgb
        val_raw_prob = lgb_val_prob
    else:
        winner_name = "XGBoost"
        winner_model = best_xgb
        val_raw_prob = xgb_val_prob

    # Leakage-free calibration selection using temporal split inside validation
    val_mid_ts = val_df["purchase_ts"].quantile(0.5)
    cal_fit_mask = (val_df["purchase_ts"] <= val_mid_ts).to_numpy()
    cal_sel_mask = ~cal_fit_mask

    calib_comparison: dict[str, dict[str, float]] = {}
    best_method = "isotonic"
    best_sel_ece = float("inf")
    for method in ["raw", "platt", "isotonic"]:
        cal = ProbabilityCalibrator(method=method).fit(val_raw_prob[cal_fit_mask], y_val[cal_fit_mask])
        p_sel = cal.predict(val_raw_prob[cal_sel_mask])
        ece_sel = compute_ece(y_val[cal_sel_mask], p_sel)
        brier_sel = float(brier_score_loss(y_val[cal_sel_mask], p_sel))
        calib_comparison[method] = {"val_select_ece": round(ece_sel, 5), "val_select_brier": round(brier_sel, 5)}
        if ece_sel < best_sel_ece:
            best_sel_ece = ece_sel
            best_method = method

    final_calibrator = ProbabilityCalibrator(method=best_method).fit(val_raw_prob, y_val)
    val_cal_prob = final_calibrator.predict(val_raw_prob)

    # Evaluate out-of-sample on untouched holdout test (>= 2018-05-01)
    test_raw_prob = winner_model.predict_proba(X_test)[:, 1]
    test_cal_prob = final_calibrator.predict(test_raw_prob)

    raw_ece_test = compute_ece(y_test, test_raw_prob)
    cal_ece_test = compute_ece(y_test, test_cal_prob)
    raw_brier_test = float(brier_score_loss(y_test, test_raw_prob))
    cal_brier_test = float(brier_score_loss(y_test, test_cal_prob))
    test_roc_auc = float(roc_auc_score(y_test, test_cal_prob))
    test_pr_auc = float(average_precision_score(y_test, test_cal_prob))
    lift_10 = compute_lift_at_k(y_test, test_cal_prob, 0.10)
    lift_20 = compute_lift_at_k(y_test, test_cal_prob, 0.20)

    # SHAP TreeExplainer on winning tree model
    explainer = shap.TreeExplainer(winner_model)
    shap_values_raw = explainer.shap_values(X_test)
    if isinstance(shap_values_raw, list):
        shap_matrix = np.asarray(shap_values_raw[-1], dtype=np.float64)
    elif getattr(shap_values_raw, "ndim", 2) == 3:
        shap_matrix = np.asarray(shap_values_raw[:, :, -1], dtype=np.float64)
    else:
        shap_matrix = np.asarray(shap_values_raw, dtype=np.float64)

    mean_abs_shap = np.mean(np.abs(shap_matrix), axis=0)
    global_shap_df = (
        pd.DataFrame(
            {
                "feature": PRE_DISPATCH_FEATURES,
                "label": [FEATURE_HUMAN_LABELS.get(f, f) for f in PRE_DISPATCH_FEATURES],
                "mean_abs_shap": mean_abs_shap,
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    # Top-5 reason codes for Test predictions
    top5_strings: list[str] = []
    for i in range(len(X_test)):
        reasons = extract_top_shap_reasons(shap_matrix[i], X_test.iloc[i], PRE_DISPATCH_FEATURES, top_k=5)
        top5_strings.append(
            " | ".join(f"{r['label']} ({'+' if r['shap_value'] > 0 else ''}{r['shap_value']:.3f})" for r in reasons)
        )

    # Save Validation & Test predictions for Intervention Engine & Dashboard
    val_preds_out = val_df[
        ["order_id", "customer_unique_id", "primary_seller_id", "primary_category_en", "customer_state", "purchase_ts", "total_payment_value", "review_score", "is_bad_review"]
    ].copy()
    val_preds_out["pred_prob_raw"] = val_raw_prob
    val_preds_out["pred_prob_calibrated"] = val_cal_prob
    val_preds_out.to_parquet(processed_dir / "val_risk_predictions.parquet", index=False)

    test_preds_out = test_df[
        ["order_id", "customer_unique_id", "primary_seller_id", "primary_category_en", "customer_state", "purchase_ts", "total_payment_value", "haversine_km", "estimated_lead_time_days", "freight_to_price_ratio", "seller_hist_late_rate_smoothed", "review_score", "is_bad_review"]
    ].copy()
    test_preds_out["pred_prob_raw"] = test_raw_prob
    test_preds_out["pred_prob_calibrated"] = test_cal_prob
    test_preds_out["top5_shap_reasons"] = top5_strings
    test_preds_out.to_parquet(processed_dir / "test_risk_predictions.parquet", index=False)
    global_shap_df.to_parquet(processed_dir / "global_shap_importance.parquet", index=False)

    with mlflow.start_run(run_name=f"{winner_name.lower()}_final_holdout_eval"):
        mlflow.log_params({"winner_model": winner_name, "calibration_method": best_method})
        mlflow.log_metrics(
            {
                "test_roc_auc": round(test_roc_auc, 4),
                "test_pr_auc": round(test_pr_auc, 4),
                "test_ece_raw": round(raw_ece_test, 5),
                "test_ece_calibrated": round(cal_ece_test, 5),
                "test_brier_calibrated": round(cal_brier_test, 5),
                "test_lift_top10": round(lift_10, 3),
            }
        )

    bundle = {
        "winner_name": winner_name,
        "model": winner_model,
        "calibrator": final_calibrator,
        "encoder": encoder,
        "medians": medians,
        "feature_names": PRE_DISPATCH_FEATURES,
        "numeric_features": PRE_DISPATCH_NUMERIC_FEATURES,
        "categorical_features": PRE_DISPATCH_CATEGORICAL_FEATURES,
        "human_labels": FEATURE_HUMAN_LABELS,
        "train_end": str(cfg["temporal_splits"]["train_end"]),
        "val_end": str(cfg["temporal_splits"]["val_end"]),
    }
    joblib.dump(bundle, models_dir / "risk_model_bundle.joblib", compress=3)

    risk_metrics: dict[str, Any] = {
        "temporal_splits": {
            "train_end": str(cfg["temporal_splits"]["train_end"]),
            "val_end": str(cfg["temporal_splits"]["val_end"]),
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "train_bad_review_rate_pct": round(100.0 * float(y_train.mean()), 2),
            "val_bad_review_rate_pct": round(100.0 * float(y_val.mean()), 2),
            "test_bad_review_rate_pct": round(100.0 * float(y_test.mean()), 2),
        },
        "model_comparison_val": {
            "LightGBM": lgb_val_metrics,
            "XGBoost": xgb_val_metrics,
            "winner": winner_name,
        },
        "calibration_selection_val": {
            "selected_method": best_method,
            "candidates": calib_comparison,
        },
        "holdout_test_metrics": {
            "roc_auc": round(test_roc_auc, 4),
            "pr_auc": round(test_pr_auc, 4),
            "base_bad_review_rate": round(float(y_test.mean()), 4),
            "lift_at_top_10_pct": round(lift_10, 2),
            "lift_at_top_20_pct": round(lift_20, 2),
            "brier_raw": round(raw_brier_test, 5),
            "brier_calibrated": round(cal_brier_test, 5),
            "ece_raw": round(raw_ece_test, 5),
            "ece_calibrated": round(cal_ece_test, 5),
            "ece_reduction_pct": round(
                100.0 * (raw_ece_test - cal_ece_test) / max(raw_ece_test, 1e-9), 2
            ),
        },
        "top_10_shap_features": [
            {
                "feature": str(r["feature"]),
                "label": str(r["label"]),
                "mean_abs_shap": round(float(r["mean_abs_shap"]), 5),
            }
            for _, r in global_shap_df.head(10).iterrows()
        ],
    }

    update_metrics_summary("risk_model", risk_metrics, cfg["paths"]["metrics_summary_path"])
    logger.info(
        "Risk Model complete (%s + %s) | Test ROC-AUC=%.4f | PR-AUC=%.4f | ECE %.4f -> %.4f | Lift@10%%=%.2fx",
        winner_name,
        best_method,
        test_roc_auc,
        test_pr_auc,
        raw_ece_test,
        cal_ece_test,
        lift_10,
    )
    return risk_metrics


if __name__ == "__main__":
    run_risk_modeling()

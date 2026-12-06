"""Proactive 3-Zone Intervention ROI Optimization & Simulation Engine."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.utils.config import load_config, resolve_path, update_metrics_summary

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def assign_intervention_zones(
    probs: np.ndarray,
    t_low: float,
    t_high: float,
) -> np.ndarray:
    """Assign each order to Zone 0 (No Action), Zone 1 (CS Alert), or Zone 2 (Voucher + Priority)."""
    p = np.asarray(probs, dtype=np.float64)
    return np.where(p >= t_high, 2, np.where(p >= t_low, 1, 0))


def evaluate_policy(
    probs: np.ndarray,
    order_values: np.ndarray,
    t_low: float,
    t_high: float,
    params: dict[str, Any],
    y_true: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate expected (and optionally realized) financial outcomes for a 3-zone policy."""
    if t_low >= t_high:
        raise ValueError(f"t_low ({t_low}) must be strictly less than t_high ({t_high})")

    p = np.asarray(probs, dtype=np.float64)
    v = np.maximum(np.asarray(order_values, dtype=np.float64), 0.0)
    zones = assign_intervention_zones(p, t_low, t_high)

    loss_multiplier = float(params["bad_review_direct_loss_rate"]) + (
        float(params["gross_margin_rate"]) * float(params["reputation_churn_multiplier"])
    )
    expected_unmitigated_loss = p * v * loss_multiplier

    c1 = float(params["zone1_cs_cost_brl"])
    m1 = float(params["zone1_mitigation_rate"])
    c2 = float(params["zone2_voucher_logistics_cost_brl"])
    m2 = float(params["zone2_mitigation_rate"])

    costs = np.where(zones == 2, c2, np.where(zones == 1, c1, 0.0))
    mitigation = np.where(zones == 2, m2, np.where(zones == 1, m1, 0.0))

    gross_savings = expected_unmitigated_loss * mitigation
    net_benefit = gross_savings - costs

    n_orders = max(len(p), 1)
    n_z0 = int(np.sum(zones == 0))
    n_z1 = int(np.sum(zones == 1))
    n_z2 = int(np.sum(zones == 2))
    total_intervened = n_z1 + n_z2
    total_cost = float(np.sum(costs))
    total_gross = float(np.sum(gross_savings))
    total_net = float(np.sum(net_benefit))
    roi_pct = 100.0 * total_net / max(total_cost, 1e-6) if total_cost > 0 else 0.0

    result: dict[str, Any] = {
        "t_low": round(float(t_low), 4),
        "t_high": round(float(t_high), 4),
        "n_orders": int(len(p)),
        "zone0_no_action_count": n_z0,
        "zone1_cs_alert_count": n_z1,
        "zone2_voucher_priority_count": n_z2,
        "zone1_share_pct": round(100.0 * n_z1 / n_orders, 2),
        "zone2_share_pct": round(100.0 * n_z2 / n_orders, 2),
        "total_intervened_share_pct": round(100.0 * total_intervened / n_orders, 2),
        "baseline_expected_loss_brl": round(float(np.sum(expected_unmitigated_loss)), 2),
        "intervention_cost_brl": round(total_cost, 2),
        "expected_gross_savings_brl": round(total_gross, 2),
        "expected_net_benefit_brl": round(total_net, 2),
        "expected_roi_pct": round(roi_pct, 2),
    }

    if y_true is not None:
        y = np.asarray(y_true, dtype=np.float64)
        realized_loss = y * v * loss_multiplier
        realized_gross = float(np.sum(realized_loss * mitigation))
        realized_net = realized_gross - total_cost
        result["realized_gross_savings_brl"] = round(realized_gross, 2)
        result["realized_net_benefit_brl"] = round(realized_net, 2)
        result["realized_roi_pct"] = round(
            100.0 * realized_net / max(total_cost, 1e-6) if total_cost > 0 else 0.0, 2
        )

    return result


def optimize_thresholds(
    probs: np.ndarray,
    order_values: np.ndarray,
    params: dict[str, Any],
) -> tuple[float, float, dict[str, Any]]:
    """Grid-search (t_low, t_high) maximizing Expected Net Benefit under capacity constraints."""
    p = np.asarray(probs, dtype=np.float64)
    max_total = float(params["max_total_intervention_rate"])
    max_z2 = float(params["max_zone2_intervention_rate"])

    # Candidate threshold grids based on empirical quantiles & fixed probability anchors
    q_grid = np.unique(
        np.round(
            np.concatenate(
                [
                    np.linspace(0.08, 0.45, 38),
                    np.quantile(p, np.linspace(0.70, 0.99, 30)),
                ]
            ),
            4,
        )
    )

    best_net = -float("inf")
    best_pair = (0.18, 0.35)
    best_eval: dict[str, Any] | None = None

    for t_low in q_grid:
        total_rate = float(np.mean(p >= t_low))
        if total_rate > max_total or total_rate <= 0.01:
            continue
        for t_high in q_grid:
            if t_high <= t_low + 0.02:
                continue
            z2_rate = float(np.mean(p >= t_high))
            if z2_rate > max_z2:
                continue
            res = evaluate_policy(p, order_values, float(t_low), float(t_high), params)
            if res["expected_net_benefit_brl"] > best_net:
                best_net = res["expected_net_benefit_brl"]
                best_pair = (float(t_low), float(t_high))
                best_eval = res

    if best_eval is None:
        # Fallback to exact quantile cutoffs matching capacity constraints
        t_low_fb = float(np.quantile(p, 1.0 - max_total))
        t_high_fb = float(np.quantile(p, 1.0 - max_z2))
        if t_high_fb <= t_low_fb:
            t_high_fb = min(0.95, t_low_fb + 0.05)
        best_pair = (t_low_fb, t_high_fb)
        best_eval = evaluate_policy(p, order_values, t_low_fb, t_high_fb, params)

    return best_pair[0], best_pair[1], best_eval


def run_intervention_engine(config_path: str | Path | None = None) -> dict[str, Any]:
    """Optimize 3-zone thresholds on Validation split and evaluate out-of-sample on Test."""
    cfg = load_config(config_path)
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    params = cfg["intervention"]

    val_preds = pd.read_parquet(processed_dir / "val_risk_predictions.parquet")
    test_preds = pd.read_parquet(processed_dir / "test_risk_predictions.parquet")

    t_low, t_high, val_policy = optimize_thresholds(
        val_preds["pred_prob_calibrated"].to_numpy(),
        val_preds["total_payment_value"].to_numpy(),
        params,
    )

    test_policy = evaluate_policy(
        test_preds["pred_prob_calibrated"].to_numpy(),
        test_preds["total_payment_value"].to_numpy(),
        t_low,
        t_high,
        params,
        y_true=test_preds["is_bad_review"].to_numpy(),
    )

    # Random targeting baseline at identical intervention shares for fair comparison
    rng = np.random.default_rng(int(cfg["risk_model"]["random_seed"]))
    n_test = len(test_preds)
    z1_n = test_policy["zone1_cs_alert_count"]
    z2_n = test_policy["zone2_voucher_priority_count"]
    perm = rng.permutation(n_test)
    rand_zones = np.zeros(n_test, dtype=int)
    rand_zones[perm[:z2_n]] = 2
    rand_zones[perm[z2_n : z2_n + z1_n]] = 1

    loss_mult = float(params["bad_review_direct_loss_rate"]) + (
        float(params["gross_margin_rate"]) * float(params["reputation_churn_multiplier"])
    )
    realized_loss = (
        test_preds["is_bad_review"].to_numpy()
        * test_preds["total_payment_value"].to_numpy()
        * loss_mult
    )
    rand_cost = float(
        np.sum(
            np.where(
                rand_zones == 2,
                float(params["zone2_voucher_logistics_cost_brl"]),
                np.where(rand_zones == 1, float(params["zone1_cs_cost_brl"]), 0.0),
            )
        )
    )
    rand_gross = float(
        np.sum(
            realized_loss
            * np.where(
                rand_zones == 2,
                float(params["zone2_mitigation_rate"]),
                np.where(rand_zones == 1, float(params["zone1_mitigation_rate"]), 0.0),
            )
        )
    )
    rand_net = rand_gross - rand_cost

    # Sensitivity analysis grid across mitigation & cost shocks
    sensitivity_rows: list[dict[str, Any]] = []
    for scenario, m_mult, c_mult in [
        ("Conservative (-25% uplift, +15% cost)", 0.75, 1.15),
        ("Base Case (Config Default)", 1.00, 1.00),
        ("Optimistic (+20% uplift, -10% cost)", 1.20, 0.90),
    ]:
        sc_params = dict(params)
        sc_params["zone1_mitigation_rate"] = float(params["zone1_mitigation_rate"]) * m_mult
        sc_params["zone2_mitigation_rate"] = float(params["zone2_mitigation_rate"]) * m_mult
        sc_params["zone1_cs_cost_brl"] = float(params["zone1_cs_cost_brl"]) * c_mult
        sc_params["zone2_voucher_logistics_cost_brl"] = (
            float(params["zone2_voucher_logistics_cost_brl"]) * c_mult
        )
        sc_res = evaluate_policy(
            test_preds["pred_prob_calibrated"].to_numpy(),
            test_preds["total_payment_value"].to_numpy(),
            t_low,
            t_high,
            sc_params,
            y_true=test_preds["is_bad_review"].to_numpy(),
        )
        sensitivity_rows.append(
            {
                "scenario": scenario,
                "expected_net_benefit_brl": sc_res["expected_net_benefit_brl"],
                "realized_net_benefit_brl": sc_res["realized_net_benefit_brl"],
                "realized_roi_pct": sc_res["realized_roi_pct"],
            }
        )

    # Save zone assignments back onto test_risk_predictions.parquet & update model bundle
    test_preds["intervention_zone"] = assign_intervention_zones(
        test_preds["pred_prob_calibrated"].to_numpy(), t_low, t_high
    )
    zone_map = {
        0: "Zone 0: No Action",
        1: "Zone 1: Proactive CS Alert",
        2: "Zone 2: Voucher + Priority Logistics",
    }
    test_preds["intervention_action"] = test_preds["intervention_zone"].map(zone_map)
    test_preds.to_parquet(processed_dir / "test_risk_predictions.parquet", index=False)

    bundle_path = models_dir / "risk_model_bundle.joblib"
    if bundle_path.exists():
        bundle = joblib.load(bundle_path)
        bundle["t_low"] = round(t_low, 4)
        bundle["t_high"] = round(t_high, 4)
        bundle["intervention_params"] = params
        joblib.dump(bundle, bundle_path, compress=3)

    intervention_metrics: dict[str, Any] = {
        "unit_economics": params,
        "optimized_thresholds": {
            "t_low": round(t_low, 4),
            "t_high": round(t_high, 4),
        },
        "validation_policy": val_policy,
        "holdout_test_policy": test_policy,
        "random_baseline_test": {
            "intervention_cost_brl": round(rand_cost, 2),
            "realized_gross_savings_brl": round(rand_gross, 2),
            "realized_net_benefit_brl": round(rand_net, 2),
            "realized_roi_pct": round(100.0 * rand_net / max(rand_cost, 1e-6), 2),
        },
        "net_lift_over_random_brl": round(test_policy["realized_net_benefit_brl"] - rand_net, 2),
        "sensitivity_scenarios": sensitivity_rows,
    }

    update_metrics_summary("intervention", intervention_metrics, cfg["paths"]["metrics_summary_path"])
    logger.info(
        "Intervention ROI Engine complete | Thresholds (%.3f, %.3f) | Test Realized Net=R$%.2f (ROI=%.1f%%) vs Random=R$%.2f",
        t_low,
        t_high,
        test_policy["realized_net_benefit_brl"],
        test_policy["realized_roi_pct"],
        rand_net,
    )
    return intervention_metrics


if __name__ == "__main__":
    run_intervention_engine()

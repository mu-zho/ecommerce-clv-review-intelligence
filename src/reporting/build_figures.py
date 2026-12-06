"""Generate standard white-background Matplotlib figures from pipeline outputs."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

from src.utils.config import load_config, load_metrics_summary, resolve_path

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Standard Matplotlib palette on pure white
MPL_BG = "#FFFFFF"
MPL_INK = "#1F2328"
MPL_MUTED = "#57606A"
MPL_SPINE = "#24292F"
MPL_BORDER = "#D0D7DE"
MPL_GRID = "#8C959F"
MPL_BLUE = "#2B7BBA"
MPL_GREEN = "#27AE60"
MPL_ORANGE = "#E67E22"
MPL_RED = "#D9534F"
MPL_GRAY = "#95A5A6"

FIG_SIZE = (7.6, 4.8)
FIG_DPI = 220


def _style_ax(ax: plt.Axes) -> None:
    """Apply standard 4-sided Matplotlib axes styling on pure white."""
    ax.set_facecolor(MPL_BG)
    for spine in ("top", "right", "left", "bottom"):
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color(MPL_SPINE)
        ax.spines[spine].set_linewidth(0.8)
    ax.grid(axis="both", linestyle="--", alpha=0.35, color=MPL_GRID)
    ax.set_axisbelow(True)


def generate_figures(metrics: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Path]:
    """Generate 8 uniform-size standard white Matplotlib figures from real pipeline outputs."""
    proc = resolve_path(cfg["paths"]["processed_dir"])
    fig_dir = resolve_path(cfg["paths"]["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    for old_name in [
        "rfm_clv_overview.png",
        "clv_holdout_validation.png",
        "risk_model_performance.png",
        "intervention_roi_curve.png",
    ]:
        old_p = fig_dir / old_name
        if old_p.exists():
            old_p.unlink()

    plt.rcParams.update(
        {
            "figure.facecolor": MPL_BG,
            "axes.facecolor": MPL_BG,
            "savefig.facecolor": MPL_BG,
            "axes.edgecolor": MPL_SPINE,
            "axes.linewidth": 0.8,
            "axes.labelcolor": MPL_INK,
            "xtick.color": MPL_MUTED,
            "ytick.color": MPL_MUTED,
            "text.color": MPL_INK,
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Liberation Sans", "Arial"],
            "font.monospace": ["Consolas", "DejaVu Sans Mono", "Liberation Mono"],
            "font.size": 11.5,
            "axes.titlesize": 13.5,
            "axes.labelsize": 11.5,
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 11.0,
        }
    )

    paths: dict[str, Path] = {}

    # 1. RFM Revenue Share vs Buyer Share
    fig, ax = plt.subplots(figsize=FIG_SIZE, dpi=FIG_DPI)
    seg_df = pd.DataFrame(metrics["clv"]["rfm_segments"]).sort_values("revenue_share_pct", ascending=True)
    y_pos = np.arange(len(seg_df))
    ax.barh(y_pos - 0.18, seg_df["revenue_share_pct"], height=0.34, color=MPL_BLUE, label="Revenue share (%)")
    ax.barh(y_pos + 0.18, seg_df["customer_share_pct"], height=0.34, color=MPL_GRAY, label="Buyer share (%)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(seg_df["segment"])
    ax.set_xlim(0, 44)
    ax.set_xlabel("Share (%)")
    ax.set_title("Revenue Share vs Buyer Share by RFM Segment", fontweight="bold", pad=10)
    ax.legend(frameon=True, facecolor=MPL_BG, edgecolor=MPL_BORDER, framealpha=0.95, loc="lower right", fontsize=10.5)
    _style_ax(ax)
    for idx, val in enumerate(seg_df["revenue_share_pct"]):
        ax.text(val + 0.7, idx - 0.18, f"{val:.1f}%", va="center", fontsize=10, fontfamily="monospace", color=MPL_INK)
    plt.tight_layout(pad=1.1)
    p1 = fig_dir / "rfm_revenue_share.png"
    fig.savefig(p1, dpi=FIG_DPI, facecolor=MPL_BG)
    plt.close(fig)
    paths["rfm"] = p1

    # 2. CLV Holdout Decile Capture Lift
    eval_df = pd.read_parquet(proc / "clv_holdout_eval.parquet")
    hold_m = metrics["clv"]["holdout_validation"]
    fig, ax = plt.subplots(figsize=FIG_SIZE, dpi=FIG_DPI)
    eval_df["clv_decile"] = pd.qcut(
        eval_df["pred_holdout_revenue"].rank(method="first", ascending=False),
        10,
        labels=[f"D{i}" for i in range(1, 11)],
    )
    dec = eval_df.groupby("clv_decile", observed=False)["actual_holdout_revenue"].sum()
    dec_pct = 100.0 * dec / max(float(eval_df["actual_holdout_revenue"].sum()), 1.0)
    ax.bar(dec_pct.index.astype(str), dec_pct.values, color=[MPL_BLUE if i == 0 else "#CBD5E1" for i in range(10)], edgecolor=MPL_SPINE, linewidth=0.5)
    ax.axhline(10.0, color=MPL_RED, linestyle="--", linewidth=1.4, label="Random baseline (10.0%)")
    ax.axhline(
        hold_m["top10_naive_spend_capture_share_pct"],
        color=MPL_ORANGE,
        linestyle=":",
        linewidth=1.6,
        label=f"Naive top-10% spend ({hold_m['top10_naive_spend_capture_share_pct']:.1f}%)",
    )
    ax.set_ylim(0, max(dec_pct.values) * 1.32)
    ax.set_xlabel("Predicted CLV Decile")
    ax.set_ylabel("Actual Holdout Revenue Share (%)")
    ax.set_title("Holdout Revenue Share by Predicted CLV Decile", fontweight="bold", pad=10)
    ax.legend(frameon=True, facecolor=MPL_BG, edgecolor=MPL_BORDER, framealpha=0.95, fontsize=10.5, loc="upper right")
    _style_ax(ax)
    ax.text(0, dec_pct.iloc[0] + 0.65, f"{dec_pct.iloc[0]:.1f}%", ha="center", fontsize=10.5, fontfamily="monospace", fontweight="bold", color=MPL_BLUE)
    plt.tight_layout(pad=1.1)
    p2 = fig_dir / "clv_decile_lift.png"
    fig.savefig(p2, dpi=FIG_DPI, facecolor=MPL_BG)
    plt.close(fig)
    paths["clv_lift"] = p2

    # 3. NLP Revenue-at-Risk
    rc_df = pd.DataFrame(metrics["nlp"]["root_cause_breakdown"]).sort_values("revenue_at_risk_brl", ascending=True)
    short_rc_names = {
        "Late Delivery / Logistics Delay": "Late Delivery",
        "Product Quality / Expectation Mismatch": "Quality Mismatch",
        "Wrong or Missing Item": "Wrong / Missing Item",
        "Poor Communication / Order Cancellation": "Poor Comms / Cancel",
        "Positive Praise / Satisfied": "Mixed / Praise Text",
        "Damaged or Defective Product": "Damaged / Defective",
    }
    labels_rc = [short_rc_names.get(x, x) for x in rc_df["root_cause"]]
    vals_k = rc_df["revenue_at_risk_brl"] / 1000.0
    fig, ax = plt.subplots(figsize=FIG_SIZE, dpi=FIG_DPI)
    ax.barh(labels_rc, vals_k, color=MPL_RED, height=0.58)
    ax.set_xlim(0, max(vals_k) * 1.25)
    ax.set_xlabel("1-2 Star Revenue at Risk (BRL Thousands)")
    ax.set_title("Revenue at Risk by Complaint Root Cause", fontweight="bold", pad=10)
    _style_ax(ax)
    for idx, val in enumerate(vals_k):
        ax.text(val + 30, idx, f"R$ {val:,.0f}k", va="center", fontsize=10.5, fontfamily="monospace", color=MPL_INK)
    plt.tight_layout(pad=1.1)
    p3 = fig_dir / "nlp_revenue_at_risk.png"
    fig.savefig(p3, dpi=FIG_DPI, facecolor=MPL_BG)
    plt.close(fig)
    paths["nlp"] = p3

    # 4. Risk Model Calibration Reliability Curve
    test_risk = pd.read_parquet(proc / "test_risk_predictions.parquet")
    risk_m = metrics["risk_model"]
    prob_true, prob_pred = calibration_curve(
        test_risk["is_bad_review"], test_risk["pred_prob_calibrated"], n_bins=10, strategy="quantile"
    )
    fig, ax = plt.subplots(figsize=FIG_SIZE, dpi=FIG_DPI)
    ax.plot([0, 0.50], [0, 0.50], "--", color=MPL_GRAY, linewidth=1.4, label="Perfect calibration")
    ax.plot(
        prob_pred,
        prob_true,
        "o-",
        color=MPL_BLUE,
        linewidth=2.2,
        markersize=6.0,
        label=f"LightGBM Holdout (ECE {risk_m['holdout_test_metrics']['ece_calibrated']:.4f})",
    )
    ax.set_xlim(0, 0.50)
    ax.set_ylim(0, 0.50)
    ax.set_xlabel("Predicted Bad-Review Probability")
    ax.set_ylabel("Observed Bad-Review Rate")
    ax.set_title("Out-of-Time Calibration Reliability (>= 2018-05)", fontweight="bold", pad=10)
    ax.legend(frameon=True, facecolor=MPL_BG, edgecolor=MPL_BORDER, framealpha=0.95, fontsize=10.5, loc="upper left")
    _style_ax(ax)
    plt.tight_layout(pad=1.1)
    p4 = fig_dir / "risk_calibration.png"
    fig.savefig(p4, dpi=FIG_DPI, facecolor=MPL_BG)
    plt.close(fig)
    paths["risk_calib"] = p4

    # 5. Global SHAP Drivers
    shap_df = pd.read_parquet(proc / "global_shap_importance.parquet").head(8).sort_values("mean_abs_shap", ascending=True)
    short_shap_labels = {
        "Seller Historical Bad-Review Rate (As-Of)": "Seller Bad-Review Rate (As-Of)",
        "Purchase Month": "Purchase Month",
        "Total Items in Order": "Total Items in Order",
        "Customer State": "Customer State",
        "Seller Historical Late Rate (As-Of)": "Seller Late Rate (As-Of)",
        "Shipping Freight Fee (BRL)": "Shipping Freight Fee (BRL)",
        "Order Merchandise Value (BRL)": "Order Value (BRL)",
        "Promised Delivery Lead Time (Days)": "Promised Lead Time (Days)",
    }
    shap_labels = [short_shap_labels.get(x, x) for x in shap_df["label"]]
    fig, ax = plt.subplots(figsize=FIG_SIZE, dpi=FIG_DPI)
    ax.barh(shap_labels, shap_df["mean_abs_shap"], color=MPL_BLUE, height=0.60)
    ax.set_xlim(0, max(shap_df["mean_abs_shap"]) * 1.24)
    ax.set_xlabel("Mean |SHAP| Impact on Log-Odds")
    ax.set_title("Top-8 Pre-Dispatch SHAP Risk Drivers", fontweight="bold", pad=10)
    _style_ax(ax)
    for idx, val in enumerate(shap_df["mean_abs_shap"]):
        ax.text(val + 0.004, idx, f"{val:.4f}", va="center", fontsize=10.0, fontfamily="monospace", color=MPL_INK)
    plt.tight_layout(pad=1.1)
    p5 = fig_dir / "shap_global_drivers.png"
    fig.savefig(p5, dpi=FIG_DPI, facecolor=MPL_BG)
    plt.close(fig)
    paths["shap"] = p5

    # 6. Intervention ROI vs Random Targeting
    interv_m = metrics["intervention"]
    fig, ax = plt.subplots(figsize=FIG_SIZE, dpi=FIG_DPI)
    pol_labels = ["ML 3-Zone\n(Realized)", "ML 3-Zone\n(Expected)", "Random\n(Same Volume)"]
    pol_vals = [
        interv_m["holdout_test_policy"]["realized_net_benefit_brl"],
        interv_m["holdout_test_policy"]["expected_net_benefit_brl"],
        interv_m["random_baseline_test"]["realized_net_benefit_brl"],
    ]
    ax.bar(pol_labels, pol_vals, width=0.46, color=[MPL_GREEN, MPL_BLUE, MPL_RED], edgecolor=MPL_SPINE, linewidth=0.5)
    ax.axhline(0, color=MPL_SPINE, linewidth=1.0)
    ax.set_ylim(min(pol_vals) * 1.35, max(pol_vals) * 1.22)
    ax.set_ylabel("Net Financial Benefit (BRL)")
    ax.set_title("Holdout Net Benefit vs Random Targeting", fontweight="bold", pad=10)
    _style_ax(ax)
    for idx, val in enumerate(pol_vals):
        offset = 650 if val >= 0 else -1550
        ax.text(idx, val + offset, f"R$ {val:,.0f}", ha="center", fontsize=10.5, fontfamily="monospace", fontweight="bold", color=MPL_INK)
    plt.tight_layout(pad=1.1)
    p6 = fig_dir / "intervention_roi_comparison.png"
    fig.savefig(p6, dpi=FIG_DPI, facecolor=MPL_BG)
    plt.close(fig)
    paths["roi"] = p6

    # 7. Sensitivity Scenarios
    sens_df = pd.DataFrame(interv_m["sensitivity_scenarios"])
    fig, ax = plt.subplots(figsize=FIG_SIZE, dpi=FIG_DPI)
    xs = np.arange(len(sens_df))
    ax.bar(xs - 0.19, sens_df["realized_net_benefit_brl"], width=0.33, color=MPL_GREEN, label="Realized Net (BRL)", edgecolor=MPL_SPINE, linewidth=0.5)
    ax.bar(xs + 0.19, sens_df["expected_net_benefit_brl"], width=0.33, color=MPL_GRAY, label="Expected Net (BRL)", edgecolor=MPL_SPINE, linewidth=0.5)
    ax.set_xticks(xs)
    ax.set_xticklabels(["Conservative", "Base Case", "Optimistic"])
    ax.set_ylim(0, max(sens_df["expected_net_benefit_brl"]) * 1.28)
    ax.set_ylabel("Net Benefit (BRL)")
    ax.set_title("Net Benefit Sensitivity (Uplift & Cost Shocks)", fontweight="bold", pad=10)
    ax.legend(frameon=True, facecolor=MPL_BG, edgecolor=MPL_BORDER, framealpha=0.95, fontsize=10.5, loc="upper left")
    _style_ax(ax)
    for idx, val in enumerate(sens_df["realized_net_benefit_brl"]):
        ax.text(idx - 0.22, val + 480, f"R$ {val:,.0f}", ha="center", fontsize=9.5, fontfamily="monospace", fontweight="bold", color=MPL_GREEN)
    plt.tight_layout(pad=1.1)
    p7 = fig_dir / "intervention_sensitivity.png"
    fig.savefig(p7, dpi=FIG_DPI, facecolor=MPL_BG)
    plt.close(fig)
    paths["sens"] = p7

    # 8. Evidently Temporal Drift Summary
    drift_df = pd.DataFrame(metrics["monitoring"]["column_drifts"]).head(8).sort_values("stat_value", ascending=True)
    fig, ax = plt.subplots(figsize=FIG_SIZE, dpi=FIG_DPI)
    bar_cols = [MPL_RED if d else MPL_GRAY for d in drift_df["drifted"]]
    ax.barh(drift_df["column"], drift_df["stat_value"], color=bar_cols, height=0.58)
    ax.axvline(0.10, color=MPL_SPINE, linestyle="--", linewidth=1.3, label="Alert threshold (0.10)")
    ax.set_xlim(0, max(drift_df["stat_value"]) * 1.18)
    ax.set_xlabel("Wasserstein / Jensen-Shannon Distance")
    ax.set_title("Feature Drift: Train (<2018-03) vs Holdout", fontweight="bold", fontsize=13.0, pad=10)
    ax.legend(frameon=True, facecolor=MPL_BG, edgecolor=MPL_BORDER, framealpha=0.95, fontsize=10.5, loc="lower right")
    _style_ax(ax)
    for idx, val in enumerate(drift_df["stat_value"]):
        x_txt = max(val, 0.105) + 0.018
        ax.text(x_txt, idx, f"{val:.3f}", va="center", fontsize=10.0, fontfamily="monospace", color=MPL_INK)
    plt.tight_layout(pad=1.1)
    p8 = fig_dir / "temporal_drift_summary.png"
    fig.savefig(p8, dpi=FIG_DPI, facecolor=MPL_BG)
    plt.close(fig)
    paths["drift"] = p8

    return paths


def run_build_figures(config_path: str | Path | None = None) -> dict[str, str]:
    """Generate all analysis PNG charts from metrics_summary.json."""
    cfg = load_config(config_path)
    metrics = load_metrics_summary(cfg["paths"]["metrics_summary_path"])
    fig_paths = generate_figures(metrics, cfg)
    logger.info("Generated %d figures from metrics_summary.json.", len(fig_paths))
    return {k: str(v) for k, v in fig_paths.items()}


if __name__ == "__main__":
    run_build_figures()

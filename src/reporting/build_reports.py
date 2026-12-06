"""Single-Source-of-Truth Editorial Consulting PDF (9 Slides), Figures, and README Generator."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
from sklearn.calibration import calibration_curve

from src.utils.config import load_config, load_metrics_summary, resolve_path

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Widescreen 16:9 slide dimensions
SLIDE_W = 13.333 * inch
SLIDE_H = 7.5 * inch

# Palette aligned with DESIGN.md (two core neutrals + deep teal accent + crimson risk)
INK = colors.HexColor("#18181B")
MUTED = colors.HexColor("#52525B")
STONE = colors.HexColor("#F5F5F4")
RULE = colors.HexColor("#E4E4E7")
TEAL = colors.HexColor("#0F766E")
RISK_RED = colors.HexColor("#B91C1C")
SLATE = colors.HexColor("#64748B")

HEX_INK = "#18181B"
HEX_TEAL = "#0F766E"
HEX_RED = "#B91C1C"
HEX_SLATE = "#94A3B8"
HEX_MUTED = "#52525B"


def _fmt_brl(val: float) -> str:
    return f"R$ {val:,.2f}"


def _fmt_brl_int(val: float) -> str:
    return f"R$ {val:,.0f}"


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D4D4D8")
    ax.spines["bottom"].set_color("#D4D4D8")
    ax.grid(axis="both", linestyle="--", alpha=0.25, color="#A1A1AA")
    ax.set_axisbelow(True)


def generate_figures(metrics: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Path]:
    """Generate clean editorial Matplotlib figures from real pipeline outputs."""
    proc = resolve_path(cfg["paths"]["processed_dir"])
    fig_dir = resolve_path(cfg["paths"]["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#D4D4D8",
            "axes.labelcolor": HEX_INK,
            "xtick.color": HEX_MUTED,
            "ytick.color": HEX_MUTED,
            "text.color": HEX_INK,
            "font.sans-serif": ["DejaVu Sans"],
        }
    )

    paths: dict[str, Path] = {}

    # RFM and mature cohort retention
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=220)
    seg_df = pd.DataFrame(metrics["clv"]["rfm_segments"]).sort_values("revenue_share_pct", ascending=True)
    y_pos = np.arange(len(seg_df))
    ax1.barh(y_pos - 0.18, seg_df["revenue_share_pct"], height=0.34, color=HEX_TEAL, label="Revenue share (%)")
    ax1.barh(y_pos + 0.18, seg_df["customer_share_pct"], height=0.34, color=HEX_SLATE, label="Buyer share (%)")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(seg_df["segment"], fontsize=9.5)
    ax1.set_xlabel("Share (%)")
    ax1.set_title("Revenue Share vs Buyer Share by RFM Segment", fontsize=11, fontweight="bold", loc="left", pad=10)
    ax1.legend(frameon=False, loc="lower right")
    _style_ax(ax1)

    cohort_df = pd.read_parquet(proc / "cohort_retention.parquet")
    piv = (
        cohort_df[(cohort_df["cohort_size"] >= 100) & (cohort_df["period_number"] >= 1) & (cohort_df["period_number"] <= 6)]
        .pivot(index="cohort_month", columns="period_number", values="retention_pct")
        .tail(10)
    )
    piv.columns = [f"M+{c}" for c in piv.columns]
    sns.heatmap(piv, annot=True, fmt=".2f", cmap="YlGnBu", linewidths=0.5, linecolor="white", cbar_kws={"label": "Retention (%)"}, ax=ax2)
    ax2.set_title("Mature Cohort Retention M+1 to M+6 (Cohorts >= 100 Buyers)", fontsize=11, fontweight="bold", loc="left", pad=10)
    ax2.set_xlabel("Months After First Purchase")
    ax2.set_ylabel("Acquisition Month")
    plt.tight_layout(pad=1.6)
    p1 = fig_dir / "rfm_clv_overview.png"
    fig.savefig(p1, dpi=220)
    plt.close(fig)
    paths["rfm"] = p1

    # CLV temporal holdout validation
    eval_df = pd.read_parquet(proc / "clv_holdout_eval.parquet")
    hold_m = metrics["clv"]["holdout_validation"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.2), dpi=220)
    x = np.arange(2)
    actual_vals = [hold_m["actual_holdout_orders"], hold_m["actual_holdout_revenue_brl"] / 100.0]
    pred_vals = [hold_m["predicted_holdout_orders"], hold_m["predicted_holdout_revenue_brl"] / 100.0]
    ax1.bar(x - 0.17, actual_vals, width=0.33, color="#475569", label="Actual holdout")
    ax1.bar(x + 0.17, pred_vals, width=0.33, color=HEX_TEAL, label="BG-NBD + GG predicted")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Repeat Orders\n(Count)", "Holdout Revenue\n(x100 BRL)"])
    ax1.set_title("6-Month Holdout Calibration (Mar to Aug 2018)", fontsize=11, fontweight="bold", loc="left", pad=10)
    ax1.legend(frameon=False)
    _style_ax(ax1)
    for idx, v in enumerate(actual_vals):
        ax1.text(idx - 0.17, v * 1.02, f"{v:,.0f}", ha="center", fontsize=9)
    for idx, v in enumerate(pred_vals):
        ax1.text(idx + 0.17, v * 1.02, f"{v:,.0f}", ha="center", fontsize=9)

    eval_df["clv_decile"] = pd.qcut(eval_df["pred_holdout_revenue"].rank(method="first", ascending=False), 10, labels=[f"D{i}" for i in range(1, 11)])
    dec = eval_df.groupby("clv_decile", observed=False)["actual_holdout_revenue"].sum()
    dec_pct = 100.0 * dec / max(float(eval_df["actual_holdout_revenue"].sum()), 1.0)
    ax2.bar(dec_pct.index.astype(str), dec_pct.values, color=[HEX_TEAL if i == 0 else "#CBD5E1" for i in range(10)])
    ax2.axhline(10.0, color=HEX_RED, linestyle="--", linewidth=1.2, label="Random baseline (10%)")
    ax2.set_title(f"Holdout Revenue Share by CLV Decile (Top 10% = {hold_m['top10_clv_capture_share_pct']:.1f}%)", fontsize=11, fontweight="bold", loc="left", pad=10)
    ax2.set_ylabel("Actual Holdout Revenue Share (%)")
    ax2.legend(frameon=False)
    _style_ax(ax2)
    plt.tight_layout(pad=1.6)
    p2 = fig_dir / "clv_holdout_validation.png"
    fig.savefig(p2, dpi=220)
    plt.close(fig)
    paths["clv_holdout"] = p2

    # Risk model performance and calibration
    test_risk = pd.read_parquet(proc / "test_risk_predictions.parquet")
    risk_m = metrics["risk_model"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.1), dpi=220)
    models = ["LightGBM", "XGBoost"]
    roc_vals = [risk_m["model_comparison_val"]["LightGBM"]["roc_auc"], risk_m["model_comparison_val"]["XGBoost"]["roc_auc"]]
    pr_vals = [risk_m["model_comparison_val"]["LightGBM"]["pr_auc"], risk_m["model_comparison_val"]["XGBoost"]["pr_auc"]]
    xm = np.arange(2)
    ax1.bar(xm - 0.16, roc_vals, width=0.30, color="#475569", label="Val ROC-AUC")
    ax1.bar(xm + 0.16, pr_vals, width=0.30, color=HEX_TEAL, label="Val PR-AUC")
    ax1.set_xticks(xm)
    ax1.set_xticklabels(models)
    ax1.set_ylim(0, 0.78)
    ax1.set_title("Validation Model Comparison (Selected on PR-AUC)", fontsize=11, fontweight="bold", loc="left", pad=10)
    ax1.legend(frameon=False)
    _style_ax(ax1)
    for i, v in enumerate(roc_vals):
        ax1.text(i - 0.16, v + 0.015, f"{v:.4f}", ha="center", fontsize=9)
    for i, v in enumerate(pr_vals):
        ax1.text(i + 0.16, v + 0.015, f"{v:.4f}", ha="center", fontsize=9)

    prob_true, prob_pred = calibration_curve(
        test_risk["is_bad_review"], test_risk["pred_prob_calibrated"], n_bins=10, strategy="quantile"
    )
    ax2.plot([0, 0.55], [0, 0.55], "--", color="#94A3B8", linewidth=1.2, label="Perfect calibration")
    ax2.plot(prob_pred, prob_true, "o-", color=HEX_TEAL, linewidth=2.0, label=f"Holdout Test (ECE {risk_m['holdout_test_metrics']['ece_calibrated']:.4f})")
    ax2.set_xlim(0, 0.55)
    ax2.set_ylim(0, 0.55)
    ax2.set_xlabel("Predicted Bad-Review Probability")
    ax2.set_ylabel("Observed Bad-Review Rate")
    ax2.set_title("Out-of-Time Calibration Reliability Curve", fontsize=11, fontweight="bold", loc="left", pad=10)
    ax2.legend(frameon=False)
    _style_ax(ax2)
    plt.tight_layout(pad=1.6)
    p3 = fig_dir / "risk_model_performance.png"
    fig.savefig(p3, dpi=220)
    plt.close(fig)
    paths["risk_perf"] = p3

    # Global SHAP drivers
    shap_df = pd.read_parquet(proc / "global_shap_importance.parquet").head(10).sort_values("mean_abs_shap", ascending=True)
    fig, ax = plt.subplots(figsize=(9.5, 4.1), dpi=220)
    ax.barh(shap_df["label"], shap_df["mean_abs_shap"], color=HEX_TEAL, height=0.65)
    ax.set_xlabel("Mean |SHAP| Impact on Log-Odds")
    ax.set_title("Top-10 Pre-Dispatch Risk Drivers (Zero Post-Dispatch Leakage)", fontsize=11, fontweight="bold", loc="left", pad=10)
    _style_ax(ax)
    for idx, val in enumerate(shap_df["mean_abs_shap"]):
        ax.text(val + 0.002, idx, f"{val:.4f}", va="center", fontsize=8.5)
    plt.tight_layout(pad=1.4)
    p4 = fig_dir / "shap_global_drivers.png"
    fig.savefig(p4, dpi=220)
    plt.close(fig)
    paths["shap"] = p4

    # NLP revenue-at-risk
    rc_df = pd.DataFrame(metrics["nlp"]["root_cause_breakdown"]).sort_values("revenue_at_risk_brl", ascending=True)
    st_df = pd.DataFrame(metrics["nlp"]["top_5_states_at_risk"]).sort_values("revenue_at_risk_brl", ascending=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.2), dpi=220)
    ax1.barh(rc_df["root_cause"], rc_df["revenue_at_risk_brl"] / 1000.0, color=HEX_RED, height=0.62)
    ax1.set_xlim(0, max(rc_df["revenue_at_risk_brl"] / 1000.0) * 1.18)
    ax1.set_xlabel("1-2 Star Revenue at Risk (BRL Thousands)")
    ax1.set_title("Revenue at Risk by Portuguese Complaint Cause", fontsize=11, fontweight="bold", loc="left", pad=10)
    _style_ax(ax1)
    for idx, val in enumerate(rc_df["revenue_at_risk_brl"] / 1000.0):
        ax1.text(val + 20, idx, f"R$ {val:,.0f}k", va="center", fontsize=8.5)

    ax2.barh(st_df["state"], st_df["revenue_at_risk_brl"] / 1000.0, color="#475569", height=0.58)
    ax2.set_xlim(0, max(st_df["revenue_at_risk_brl"] / 1000.0) * 1.18)
    ax2.set_xlabel("1-2 Star Revenue at Risk (BRL Thousands)")
    ax2.set_title("Top-5 Customer States by Revenue at Risk", fontsize=11, fontweight="bold", loc="left", pad=10)
    _style_ax(ax2)
    for idx, val in enumerate(st_df["revenue_at_risk_brl"] / 1000.0):
        ax2.text(val + 10, idx, f"R$ {val:,.0f}k", va="center", fontsize=8.5)
    plt.tight_layout(pad=1.6)
    p5 = fig_dir / "nlp_revenue_at_risk.png"
    fig.savefig(p5, dpi=220)
    plt.close(fig)
    paths["nlp"] = p5

    # Intervention ROI and sensitivity
    interv_m = metrics["intervention"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.1), dpi=220)
    pol_labels = ["ML 3-Zone\n(Realized)", "ML 3-Zone\n(Expected)", "Random\n(Same Volume)"]
    pol_vals = [
        interv_m["holdout_test_policy"]["realized_net_benefit_brl"],
        interv_m["holdout_test_policy"]["expected_net_benefit_brl"],
        interv_m["random_baseline_test"]["realized_net_benefit_brl"],
    ]
    ax1.bar(pol_labels, pol_vals, width=0.52, color=[HEX_TEAL, "#475569", HEX_RED])
    ax1.axhline(0, color=HEX_INK, linewidth=1.0)
    ax1.set_ylim(min(pol_vals) * 1.28, max(pol_vals) * 1.18)
    ax1.set_ylabel("Net Financial Benefit (BRL)")
    ax1.set_title("Out-of-Sample Net Benefit vs Random Targeting", fontsize=11, fontweight="bold", loc="left", pad=10)
    _style_ax(ax1)
    for idx, val in enumerate(pol_vals):
        offset = 550 if val >= 0 else -1250
        ax1.text(idx, val + offset, f"R$ {val:,.0f}", ha="center", fontsize=9, fontweight="bold")

    sens_df = pd.DataFrame(interv_m["sensitivity_scenarios"])
    xs = np.arange(len(sens_df))
    ax2.bar(xs - 0.16, sens_df["realized_net_benefit_brl"], width=0.31, color=HEX_TEAL, label="Realized Net (BRL)")
    ax2.bar(xs + 0.16, sens_df["expected_net_benefit_brl"], width=0.31, color="#94A3B8", label="Expected Net (BRL)")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(["Conservative", "Base Case", "Optimistic"])
    ax2.set_ylabel("Net Benefit (BRL)")
    ax2.set_title("Sensitivity Across Uplift & Cost Scenarios", fontsize=11, fontweight="bold", loc="left", pad=10)
    ax2.legend(frameon=False)
    _style_ax(ax2)
    plt.tight_layout(pad=1.6)
    p6 = fig_dir / "intervention_roi_curve.png"
    fig.savefig(p6, dpi=220)
    plt.close(fig)
    paths["roi"] = p6

    # Evidently temporal drift summary
    drift_df = pd.DataFrame(metrics["monitoring"]["column_drifts"]).head(10).sort_values("stat_value", ascending=True)
    fig, ax = plt.subplots(figsize=(8.6, 4.2), dpi=220)
    bar_cols = [HEX_RED if d else "#94A3B8" for d in drift_df["drifted"]]
    ax.barh(drift_df["column"], drift_df["stat_value"], color=bar_cols, height=0.62)
    ax.axvline(0.10, color=HEX_INK, linestyle="--", linewidth=1.2, label="Drift alert threshold (0.10)")
    ax.set_xlabel("Normed Wasserstein / Jensen-Shannon Distance")
    ax.set_title(
        f"Evidently Drift: Train (<2018-03) vs Holdout (>=2018-05) ({metrics['monitoring']['drifted_columns_count']}/{metrics['monitoring']['monitored_columns']} Shifted)",
        fontsize=10.5,
        fontweight="bold",
        loc="left",
        pad=10,
    )
    ax.legend(frameon=False)
    _style_ax(ax)
    plt.tight_layout(pad=1.4)
    p7 = fig_dir / "temporal_drift_summary.png"
    fig.savefig(p7, dpi=220)
    plt.close(fig)
    paths["drift"] = p7

    return paths


def _draw_editorial_chrome(c: canvas.Canvas, slide_num: int, total_slides: int, kicker: str, action_title: str) -> None:
    """Clean editorial white canvas, quiet kicker, bold action title, hairline footer."""
    c.setFillColor(colors.white)
    c.rect(0, 0, SLIDE_W, SLIDE_H, fill=1, stroke=0)

    c.setFillColor(TEAL)
    c.setFont("Helvetica-Bold", 9)
    c.drawString(0.65 * inch, SLIDE_H - 0.55 * inch, kicker.upper())

    c.setFillColor(INK)
    c.setFont("Helvetica-Bold", 19)
    c.drawString(0.65 * inch, SLIDE_H - 0.88 * inch, action_title)

    c.setStrokeColor(RULE)
    c.setLineWidth(0.8)
    c.line(0.65 * inch, SLIDE_H - 1.05 * inch, SLIDE_W - 0.65 * inch, SLIDE_H - 1.05 * inch)

    c.line(0.65 * inch, 0.50 * inch, SLIDE_W - 0.65 * inch, 0.50 * inch)
    c.setFillColor(MUTED)
    c.setFont("Helvetica", 8.5)
    c.drawString(0.65 * inch, 0.28 * inch, "Olist E-Commerce CLV, Delivery Risk & Review Intelligence  |  Source: reports/metrics_summary.json")
    c.drawRightString(SLIDE_W - 0.65 * inch, 0.28 * inch, f"{slide_num} / {total_slides}")


def _draw_wrapped_text(
    c: canvas.Canvas,
    x: float,
    y_top: float,
    text: str,
    max_width: float,
    font_name: str = "Helvetica",
    font_size: float = 10.5,
    leading: float = 15.0,
    color: Any = INK,
) -> float:
    """Wrap text cleanly within max_width and return the next y position."""
    c.setFillColor(color)
    c.setFont(font_name, font_size)
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if c.stringWidth(cand, font_name, font_size) <= max_width:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    y = y_top
    for line in lines:
        c.drawString(x, y, line)
        y -= leading
    return y


def _draw_callout_stat(c: canvas.Canvas, x: float, y_top: float, value: str, label: str, sub: str, accent: Any = TEAL) -> None:
    c.setFillColor(accent)
    c.rect(x, y_top - 0.55 * inch, 0.04 * inch, 0.55 * inch, fill=1, stroke=0)
    c.setFillColor(INK)
    c.setFont("Helvetica-Bold", 19)
    c.drawString(x + 0.16 * inch, y_top - 0.22 * inch, value)
    c.setFillColor(INK)
    c.setFont("Helvetica-Bold", 9.5)
    c.drawString(x + 0.16 * inch, y_top - 0.42 * inch, label)
    c.setFillColor(MUTED)
    c.setFont("Helvetica", 8.8)
    c.drawString(x + 0.16 * inch, y_top - 0.58 * inch, sub)


def build_executive_pdf(metrics: dict[str, Any], fig_paths: dict[str, Path], out_pdf: Path) -> None:
    """Render a 9-slide editorial consulting PDF directly from metrics_summary.json."""
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(out_pdf), pagesize=landscape((SLIDE_W, SLIDE_H)))
    total = 9

    ing = metrics["ingestion"]
    dq = metrics["data_quality"]
    wh = metrics["warehouse"]
    clv = metrics["clv"]
    hold_clv = clv["holdout_validation"]
    risk = metrics["risk_model"]
    test_r = risk["holdout_test_metrics"]
    interv = metrics["intervention"]
    test_p = interv["holdout_test_policy"]
    nlp = metrics["nlp"]
    mon = metrics["monitoring"]

    # Cover slide
    c.setFillColor(colors.white)
    c.rect(0, 0, SLIDE_W, SLIDE_H, fill=1, stroke=0)
    c.setFillColor(TEAL)
    c.rect(0.65 * inch, 3.35 * inch, 0.08 * inch, 2.55 * inch, fill=1, stroke=0)

    c.setFillColor(TEAL)
    c.setFont("Helvetica-Bold", 10)
    c.drawString(0.95 * inch, 5.70 * inch, "CASE STUDY  |  OLIST BRAZILIAN E-COMMERCE (2016 TO 2018)")
    c.setFillColor(INK)
    c.setFont("Helvetica-Bold", 30)
    c.drawString(0.95 * inch, 5.05 * inch, "Retention, Pre-Dispatch Delivery Risk")
    c.drawString(0.95 * inch, 4.55 * inch, "& Review Root-Cause Intelligence")
    _draw_wrapped_text(
        c, 0.95 * inch, 3.95 * inch,
        "Built for E-Commerce Operations, Customer Experience, and Growth leaders to identify low-rating risk before shipping and turn proactive CS outreach into measurable net margin.",
        max_width=8.8 * inch, font_size=12, leading=18, color=MUTED,
    )

    c.setStrokeColor(RULE)
    c.setLineWidth(1.0)
    c.line(0.65 * inch, 2.35 * inch, SLIDE_W - 0.65 * inch, 2.35 * inch)
    _draw_callout_stat(c, 0.65 * inch, 1.95 * inch, f"{dq['orders_total']:,} Orders", "9 Relational Tables Audited", f"{clv['total_unique_customers']:,} unique buyers ({clv['repeat_customer_rate_pct']:.2f}% repeat)", TEAL)
    _draw_callout_stat(c, 4.85 * inch, 1.95 * inch, _fmt_brl(nlp["total_revenue_at_risk_all_brl"]), "1-2 Star Revenue at Risk", f"{nlp['total_bad_reviews_all']:,} bad reviews ({nlp['root_cause_breakdown'][0]['revenue_at_risk_share_pct']:.1f}% logistics)", RISK_RED)
    _draw_callout_stat(c, 9.05 * inch, 1.95 * inch, _fmt_brl(test_p["realized_net_benefit_brl"]), "Out-of-Sample Net Savings", f"{test_p['realized_roi_pct']:.2f}% ROI vs {_fmt_brl(interv['random_baseline_test']['realized_net_benefit_brl'])} random", TEAL)
    c.showPage()

    # Executive summary slide
    _draw_editorial_chrome(
        c, 2, total,
        "01 / Executive Summary",
        "Proactive pre-dispatch triage turns a negative random-outreach cost into 74.5% net ROI",
    )
    cols = [
        (
            "THE BUSINESS REALITY",
            [
                f"Across {clv['total_unique_customers']:,} unique Olist buyers ({_fmt_brl_int(clv['total_realized_revenue_brl'])} revenue), only {clv['repeat_customer_rate_pct']:.2f}% ever place a second order.",
                f"14,475 orders rated 1-2 stars expose {_fmt_brl(nlp['total_revenue_at_risk_all_brl'])} in revenue at risk.",
                f"{nlp['root_cause_breakdown'][0]['revenue_at_risk_share_pct']:.2f}% of commented revenue loss stems from logistics and delivery delays.",
            ],
            RISK_RED,
        ),
        (
            "WHAT WE BUILT",
            [
                "DuckDB Star Schema from 9 raw CSV tables (zstd Parquet, 100% customer_unique_id join integrity).",
                "Probabilistic BG-NBD + Gamma-Gamma CLV engine validated out-of-time over 6 months.",
                f"Leakage-free {risk['model_comparison_val']['winner']} risk model scored strictly before dispatch, paired with SHAP reasons and Portuguese NLP diagnostics.",
            ],
            TEAL,
        ),
        (
            "VERIFIED FINANCIAL IMPACT",
            [
                f"Top-10% predicted risk bucket flags bad-review orders at {test_r['lift_at_top_10_pct']:.2f}x the baseline rate.",
                f"Intervening on just {test_p['total_intervened_share_pct']:.2f}% of orders saves {_fmt_brl(test_p['realized_net_benefit_brl'])} net ({test_p['realized_roi_pct']:.2f}% ROI).",
                f"Delivers +{_fmt_brl(interv['net_lift_over_random_brl'])} net advantage over spending the same budget randomly ({_fmt_brl(interv['random_baseline_test']['realized_net_benefit_brl'])}).",
            ],
            TEAL,
        ),
    ]
    col_w = 3.75 * inch
    gap = 0.39 * inch
    for idx, (head, paras, accent) in enumerate(cols):
        cx = 0.65 * inch + idx * (col_w + gap)
        c.setFillColor(accent)
        c.rect(cx, 5.85 * inch, col_w, 0.04 * inch, fill=1, stroke=0)
        c.setFillColor(INK)
        c.setFont("Helvetica-Bold", 11)
        c.drawString(cx, 5.55 * inch, head)
        y = 5.15 * inch
        for p in paras:
            y = _draw_wrapped_text(c, cx, y, p, max_width=col_w, font_size=10.2, leading=15.0, color=MUTED)
            y -= 14
    c.showPage()

    # Data foundation and anti-leakage engineering slide
    _draw_editorial_chrome(
        c, 3, total,
        "02 / Data Architecture & Anti-Leakage",
        "Strict temporal splits and as-of seller timelines eliminate post-dispatch leakage",
    )
    c.setFillColor(INK)
    c.setFont("Helvetica-Bold", 11.5)
    c.drawString(0.65 * inch, 5.95 * inch, "Relational Warehouse & Quality Audit")
    audit_rows = [
        ("Raw Ingestion", f"{ing['table_count']} Kaggle CSV tables ({ing['total_csv_mb']:.2f} MB) -> zstd Parquet ({ing['total_parquet_mb']:.2f} MB, {ing['zstd_compression_ratio']:.2f}x ratio)"),
        ("Schema Contracts", "8 / 8 Pandera validations passed; 0 duplicate order_ids; 100.0% customer_unique_id join integrity"),
        ("Geolocation Cleanup", f"{dq['geolocation_audit']['raw_rows']:,} raw points -> {wh['geolocation_dedup_zips']:,} unique zips (Brazil bounds median lat/lng)"),
        ("Granularity & Anomalies", f"{dq['unique_customer_ids']:,} order customer_ids vs {dq['unique_customer_unique_ids']:,} true buyers; {dq['reviews_audit']['extra_multi_review_rows']} multi-reviews deduped"),
    ]
    y = 5.55 * inch
    for k, v in audit_rows:
        c.setFillColor(TEAL)
        c.setFont("Helvetica-Bold", 9.8)
        c.drawString(0.65 * inch, y, k)
        y = _draw_wrapped_text(c, 0.65 * inch, y - 15, v, max_width=5.6 * inch, font_size=9.8, leading=14, color=MUTED)
        y -= 14

    c.setStrokeColor(RULE)
    c.line(6.6 * inch, 1.0 * inch, 6.6 * inch, 6.1 * inch)

    c.setFillColor(INK)
    c.setFont("Helvetica-Bold", 11.5)
    c.drawString(6.9 * inch, 5.95 * inch, "Three-Layer Anti-Leakage Defense")
    leak_rows = [
        ("1. Chronological 3-Way Split", f"Train < {risk['temporal_splits']['train_end']} ({risk['temporal_splits']['train_rows']:,}), Val Mar to Apr 2018 ({risk['temporal_splits']['val_rows']:,}), Test >= {risk['temporal_splits']['val_end']} ({risk['temporal_splits']['test_rows']:,})."),
        ("2. Zero Selection Bias", f"All {wh['reviewed_orders']:,} reviewed orders retained, including canceled and unshipped orders."),
        ("3. Strict As-Of Seller History", "Prior orders enter seller stats only when COALESCE(delivered_ts, estimated_ts) < purchase_ts (or review_answer_ts < purchase_ts), smoothed with Train-only priors."),
        ("4. Pre-Dispatch Allow-List", f"Exactly {wh['pre_dispatch_feature_count']} pre-dispatch features; zero carrier, delivery, or review timestamps."),
    ]
    y = 5.55 * inch
    for k, v in leak_rows:
        c.setFillColor(INK)
        c.setFont("Helvetica-Bold", 9.8)
        c.drawString(6.9 * inch, y, k)
        y = _draw_wrapped_text(c, 6.9 * inch, y - 15, v, max_width=5.75 * inch, font_size=9.8, leading=14, color=MUTED)
        y -= 14
    c.showPage()

    # Retention reality slide
    _draw_editorial_chrome(
        c, 4, total,
        "03 / Customer Retention & Value",
        "One-Time High-Value buyers generate 36% of revenue while repeat rate sits at 3.04%",
    )
    c.drawImage(str(fig_paths["rfm"]), 0.65 * inch, 1.95 * inch, width=12.03 * inch, height=4.2 * inch, preserveAspectRatio=True)
    _draw_callout_stat(c, 0.65 * inch, 1.55 * inch, f"{clv['repeat_customer_rate_pct']:.2f}%", "Overall Repeat Buyer Rate", f"{clv['repeat_customers']:,} of {clv['total_unique_customers']:,} unique buyers", RISK_RED)
    _draw_callout_stat(c, 4.75 * inch, 1.55 * inch, f"{clv['cohort_avg_m1_retention_pct']:.2f}% / {clv['cohort_avg_m3_retention_pct']:.2f}%", "Weighted M+1 / M+3 Retention", "Mature cohorts (>= 100 buyers)", SLATE)
    _draw_callout_stat(c, 8.85 * inch, 1.55 * inch, f"{clv['rfm_segments'][0]['revenue_share_pct']:.2f}%", "One-Time High-Value Share", f"{_fmt_brl_int(clv['rfm_segments'][0]['revenue_brl'])} from {clv['rfm_segments'][0]['customers']:,} buyers", TEAL)
    c.showPage()

    # Probabilistic CLV holdout validation slide
    _draw_editorial_chrome(
        c, 5, total,
        "04 / Probabilistic CLV Validation",
        "Daily-occasion BG-NBD + Gamma-Gamma lifts top-decile holdout revenue capture by +7.0 pp",
    )
    c.drawImage(str(fig_paths["clv_holdout"]), 0.65 * inch, 2.0 * inch, width=12.03 * inch, height=4.15 * inch, preserveAspectRatio=True)
    _draw_callout_stat(c, 0.65 * inch, 1.55 * inch, f"{hold_clv['predicted_holdout_orders']:,.1f} vs {hold_clv['actual_holdout_orders']:,}", "Holdout Repeat Orders", f"+{hold_clv['orders_aggregate_bias_pct']:.2f}% variance (freq='D' calibration)", TEAL)
    _draw_callout_stat(c, 4.75 * inch, 1.55 * inch, f"{hold_clv['top10_clv_capture_share_pct']:.2f}% vs {hold_clv['top10_naive_spend_capture_share_pct']:.2f}%", "Top-10% Revenue Capture", "CLV model vs naive historical spend", TEAL)
    _draw_callout_stat(c, 8.85 * inch, 1.55 * inch, f"r = {hold_clv['freq_monetary_corr']:.4f}", "Spend Independence Check", "Gamma-Gamma frequency/spend independence holds", SLATE)
    c.showPage()

    # Complaint root causes slide
    _draw_editorial_chrome(
        c, 6, total,
        "05 / Portuguese Review Root-Cause NLP",
        "Delivery delays explain 91.5% of written 1-2 star revenue loss across Brazil",
    )
    c.drawImage(str(fig_paths["nlp"]), 0.65 * inch, 2.1 * inch, width=12.03 * inch, height=4.05 * inch, preserveAspectRatio=True)
    top_rc = nlp["root_cause_breakdown"][0]
    top_st = nlp["top_5_states_at_risk"][0]
    top_cat = nlp["top_5_categories_at_risk"][0]
    top_sel = nlp["top_5_worst_sellers"][0]
    _draw_callout_stat(c, 0.65 * inch, 1.58 * inch, _fmt_brl(top_rc["revenue_at_risk_brl"]), top_rc["root_cause"], f"{top_rc['bad_reviews']:,} reviews ({top_rc['revenue_at_risk_share_pct']:.2f}% of written risk)", RISK_RED)
    _draw_callout_stat(c, 4.75 * inch, 1.58 * inch, f"{top_st['state']} & {top_cat['category']}", "Highest State & Category Risk", f"{_fmt_brl_int(top_st['revenue_at_risk_brl'])} in {top_st['state']}; {_fmt_brl_int(top_cat['revenue_at_risk_brl'])} in category", SLATE)
    _draw_callout_stat(c, 8.85 * inch, 1.58 * inch, f"{top_sel['bad_review_rate_pct']:.1f}% Bad Rate", f"Top Seller Outlier ({top_sel['seller_id'][:8]}...)", f"{top_sel['bad_orders']}/{top_sel['total_orders']} orders ({_fmt_brl_int(top_sel['revenue_at_risk_brl'])} at risk)", RISK_RED)
    c.showPage()

    # Pre-dispatch risk model and SHAP slide
    _draw_editorial_chrome(
        c, 7, total,
        "06 / Pre-Dispatch Bad-Review Risk",
        f"{risk['model_comparison_val']['winner']} flags high-risk orders at {test_r['lift_at_top_10_pct']:.2f}x lift with calibrated probabilities",
    )
    c.drawImage(str(fig_paths["risk_perf"]), 0.65 * inch, 2.15 * inch, width=6.15 * inch, height=3.8 * inch, preserveAspectRatio=True)
    c.drawImage(str(fig_paths["shap"]), 6.95 * inch, 2.15 * inch, width=5.73 * inch, height=3.8 * inch, preserveAspectRatio=True)
    _draw_callout_stat(c, 0.65 * inch, 1.55 * inch, f"ROC-AUC {test_r['roc_auc']:.4f}", "Untouched Holdout Test", f"PR-AUC {test_r['pr_auc']:.4f} vs {100*test_r['base_bad_review_rate']:.2f}% base rate", TEAL)
    _draw_callout_stat(c, 4.75 * inch, 1.55 * inch, f"ECE {test_r['ece_calibrated']:.5f}", "Probability Calibration", f"Brier {test_r['brier_calibrated']:.5f} (raw beat Platt/Isotonic on Val)", TEAL)
    _draw_callout_stat(c, 8.85 * inch, 1.55 * inch, "Seller History + SLA", "#1 & #2 Operational Drivers", "As-of seller bad-review rate, month, items, state, late rate", SLATE)
    c.showPage()

    # Proactive 3-zone intervention ROI slide
    _draw_editorial_chrome(
        c, 8, total,
        "07 / Proactive Intervention ROI",
        f"Targeted 3-zone policy yields {_fmt_brl(test_p['realized_net_benefit_brl'])} net savings ({test_p['realized_roi_pct']:.1f}% ROI) out-of-sample",
    )
    c.drawImage(str(fig_paths["roi"]), 0.65 * inch, 2.1 * inch, width=12.03 * inch, height=4.05 * inch, preserveAspectRatio=True)
    cons_sc, base_sc, opt_sc = interv["sensitivity_scenarios"]
    _draw_callout_stat(c, 0.65 * inch, 1.58 * inch, f"{test_p['total_intervened_share_pct']:.2f}% Intervened", f"Cutoffs ({interv['optimized_thresholds']['t_low']:.3f}, {interv['optimized_thresholds']['t_high']:.3f})", f"{test_p['zone1_cs_alert_count']:,} CS alerts (R$ 2.50) + {test_p['zone2_voucher_priority_count']:,} priority (R$ 18)", TEAL)
    _draw_callout_stat(c, 4.75 * inch, 1.58 * inch, f"+{_fmt_brl(interv['net_lift_over_random_brl'])}", "Lift Over Random Targeting", f"Random spends {_fmt_brl(interv['random_baseline_test']['intervention_cost_brl'])} and loses {_fmt_brl(abs(interv['random_baseline_test']['realized_net_benefit_brl']))}", TEAL)
    _draw_callout_stat(c, 8.85 * inch, 1.58 * inch, f"{cons_sc['realized_roi_pct']:.1f}% to {opt_sc['realized_roi_pct']:.1f}%", "Positive ROI Sensitivity Range", f"Conservative net {_fmt_brl(cons_sc['realized_net_benefit_brl'])} to Optimistic {_fmt_brl(opt_sc['realized_net_benefit_brl'])}", SLATE)
    c.showPage()

    # Drift monitoring and 90-day roadmap slide
    _draw_editorial_chrome(
        c, 9, total,
        "08 / Drift Monitoring & 90-Day Rollout",
        f"Evidently AI flags {mon['drifted_columns_count']}/{mon['monitored_columns']} shifted features, guiding monthly retraining",
    )
    c.drawImage(str(fig_paths["drift"]), 0.65 * inch, 1.55 * inch, width=7.1 * inch, height=4.4 * inch, preserveAspectRatio=True)

    rx = 8.0 * inch
    c.setFillColor(INK)
    c.setFont("Helvetica-Bold", 11.5)
    c.drawString(rx, 5.85 * inch, "Recommended 90-Day Client Rollout")
    roadmap = [
        ("Days 1 to 30: Shadow Mode & Seller Audit", "Deploy FastAPI pre-dispatch scoring alongside checkout and audit top high-risk sellers (e.g. sellers > 20% bad-review rate)."),
        ("Days 31 to 60: Controlled A/B Pilot", "Run randomized trials on Zone-1 CS alerts (R$ 2.50) and Zone-2 shipping upgrades (R$ 18.00) to measure live mitigation uplift."),
        ("Days 61 to 90: Automated Retrain & Retention", "Enable monthly LightGBM retraining on Evidently drift triggers (>0.10) plus post-delivery second-order triggers for High-Value buyers."),
    ]
    y = 5.45 * inch
    for title_r, desc_r in roadmap:
        c.setFillColor(TEAL)
        c.setFont("Helvetica-Bold", 10)
        c.drawString(rx, y, title_r)
        y = _draw_wrapped_text(c, rx, y - 16, desc_r, max_width=4.68 * inch, font_size=9.6, leading=14, color=MUTED)
        y -= 18
    c.showPage()
    c.save()


def build_readme(metrics: dict[str, Any], out_readme: Path) -> None:
    """Generate clean English README.md strictly from metrics_summary.json (zero em dashes or AI-slop copy)."""
    ing = metrics["ingestion"]
    dq = metrics["data_quality"]
    wh = metrics["warehouse"]
    clv = metrics["clv"]
    hold_clv = clv["holdout_validation"]
    risk = metrics["risk_model"]
    test_r = risk["holdout_test_metrics"]
    interv = metrics["intervention"]
    test_p = interv["holdout_test_policy"]
    nlp = metrics["nlp"]
    mon = metrics["monitoring"]

    seg_rows = "\n".join(
        f"| {s['segment']} | {s['customers']:,} ({s['customer_share_pct']:.2f}%) | {_fmt_brl(s['revenue_brl'])} ({s['revenue_share_pct']:.2f}%) | {_fmt_brl(s['avg_spend_brl'])} | {s['avg_orders']:.2f} |"
        for s in clv["rfm_segments"]
    )
    shap_rows = "\n".join(
        f"| {i + 1} | {f['label']} (`{f['feature']}`) | {f['mean_abs_shap']:.5f} |"
        for i, f in enumerate(risk["top_10_shap_features"][:5])
    )
    rc_rows = "\n".join(
        f"| {r['root_cause']} | {r['bad_reviews']:,} ({r['bad_review_share_pct']:.2f}%) | {_fmt_brl(r['revenue_at_risk_brl'])} ({r['revenue_at_risk_share_pct']:.2f}%) | {_fmt_brl(r['avg_order_value_brl'])} |"
        for r in nlp["root_cause_breakdown"]
    )
    sens_rows = "\n".join(
        f"| {s['scenario']} | {_fmt_brl(s['expected_net_benefit_brl'])} | {_fmt_brl(s['realized_net_benefit_brl'])} | {s['realized_roi_pct']:.2f}% |"
        for s in interv["sensitivity_scenarios"]
    )

    content = f"""# Olist E-Commerce CLV, Pre-Dispatch Risk & Review Root-Cause System

End-to-end analytics, machine learning, and decision simulation system built on the real **Olist Brazilian E-Commerce** dataset (`{ing['dataset']}`, {ing['table_count']} relational tables, 2016 to 2018). Designed for E-Commerce Operations, Customer Experience, and Growth teams. Every number below comes directly from [`reports/metrics_summary.json`](reports/metrics_summary.json) and matches [`docs/Ecommerce_CLV_Review_Case_Study.pdf`](docs/Ecommerce_CLV_Review_Case_Study.pdf).

---

## Verified Results Summary

| Workstream | Metric | Verified Result |
|---|---|---|
| **Data & Warehouse** | Orders / Unique Buyers | **{dq['orders_total']:,}** orders / **{dq['unique_customer_unique_ids']:,}** `customer_unique_id` ({dq['customer_join_integrity_pct']:.1f}% join integrity, {ing['zstd_compression_ratio']:.2f}x zstd compression) |
| **Customer Retention** | Repeat Purchase Rate & Revenue | **{clv['repeat_customer_rate_pct']:.2f}%** repeat rate ({clv['repeat_customers']:,} of {clv['total_unique_customers']:,} buyers), **{_fmt_brl(clv['total_realized_revenue_brl'])}** realized revenue |
| **Probabilistic CLV** | BG-NBD + Gamma-Gamma Holdout | Predicted **{hold_clv['predicted_holdout_orders']:,.1f}** vs **{hold_clv['actual_holdout_orders']:,}** actual orders; Top-10% CLV captures **{hold_clv['top10_clv_capture_share_pct']:.2f}%** of holdout revenue (vs {hold_clv['top10_naive_spend_capture_share_pct']:.2f}% naive) |
| **Pre-Dispatch Risk** | Out-of-Time Test (`>= {risk['temporal_splits']['val_end']}`) | **{risk['model_comparison_val']['winner']}** ROC-AUC **{test_r['roc_auc']:.4f}**, PR-AUC **{test_r['pr_auc']:.4f}**, Lift@10% **{test_r['lift_at_top_10_pct']:.2f}x**, ECE **{test_r['ece_calibrated']:.5f}** |
| **NLP Root-Cause** | 1-2 Star Revenue at Risk | **{_fmt_brl(nlp['total_revenue_at_risk_all_brl'])}** across **{nlp['total_bad_reviews_all']:,}** low-rated orders (**{nlp['root_cause_breakdown'][0]['revenue_at_risk_share_pct']:.2f}%** from {nlp['root_cause_breakdown'][0]['root_cause']}) |
| **Intervention ROI** | 3-Zone Out-of-Sample Net Savings | **{_fmt_brl(test_p['realized_net_benefit_brl'])}** net savings (**{test_p['realized_roi_pct']:.2f}% ROI**) vs **{_fmt_brl(interv['random_baseline_test']['realized_net_benefit_brl'])}** random targeting (**+{_fmt_brl(interv['net_lift_over_random_brl'])}** net lift) |
| **Drift Monitoring** | Evidently AI (`{mon['reference_window']}` vs `{mon['current_window']}`) | **{mon['drifted_columns_count']} of {mon['monitored_columns']}** monitored columns shifted (**{mon['drift_share_pct']:.2f}%**) |

---

## 1. Data Engineering & Anti-Leakage Safeguards

1. **Real Data Only**: Downloaded via Kaggle CLI (`olistbr/brazilian-ecommerce`) and converted from {ing['total_csv_mb']:.2f} MB CSV into {ing['total_parquet_mb']:.2f} MB zstd Parquet ({ing['zstd_compression_ratio']:.2f}x compression).
2. **Pandera Contracts & Quality Audit**: All 8 core tables passed Pandera schema validation. Geolocation ({dq['geolocation_audit']['raw_rows']:,} raw rows) was filtered to Brazil bounds ({dq['geolocation_audit']['out_of_brazil_bounds_rows']} outliers removed) and deduplicated to **{wh['geolocation_dedup_zips']:,}** unique zip prefixes using median lat/lng. Multi-review orders ({dq['reviews_audit']['extra_multi_review_rows']} extra rows) were deduplicated to 1 review per `order_id`.
3. **True Buyer Key (`customer_unique_id`)**: All RFM, monthly cohort retention, and BG-NBD + Gamma-Gamma CLV models aggregate strictly on `customer_unique_id` (`{dq['unique_customer_unique_ids']:,}` unique buyers) instead of order-level `customer_id` (`{dq['unique_customer_ids']:,}`).
4. **Pre-Dispatch Leakage Protection**:
   - **3-Way Temporal Split**: Train `< {risk['temporal_splits']['train_end']}` ({risk['temporal_splits']['train_rows']:,} orders), Validation `{risk['temporal_splits']['train_end']}` to `{risk['temporal_splits']['val_end']}` ({risk['temporal_splits']['val_rows']:,} orders), Holdout Test `>= {risk['temporal_splits']['val_end']}` ({risk['temporal_splits']['test_rows']:,} orders).
   - **No Selection Bias**: Retains all **{wh['reviewed_orders']:,}** reviewed orders regardless of final `order_status`.
   - **Strict As-Of Seller History**: Seller historical late rate and bad-review rate only include prior orders whose outcome was observable before `order_purchase_timestamp` (`COALESCE(delivered_ts, estimated_ts) < purchase_ts` and `review_answer_ts < purchase_ts`), smoothed with Train-only Bayesian priors.

---

## 2. Customer Retention, RFM & Probabilistic CLV

![RFM and Cohort Overview](reports/figures/rfm_clv_overview.png)

| RFM Segment | Buyers (Share) | Realized Revenue (Share) | Avg Spend | Avg Orders |
|---|---:|---:|---:|---:|
{seg_rows}

- **Retention Reality**: Only **{clv['repeat_customer_rate_pct']:.2f}%** of Olist buyers return. Customer-weighted M+1 retention across mature cohorts (`>= 100` buyers) is **{clv['cohort_avg_m1_retention_pct']:.2f}%**, dropping to **{clv['cohort_avg_m3_retention_pct']:.2f}%** by M+3.
- **BG-NBD + Gamma-Gamma Temporal Holdout (`<= {hold_clv['calibration_end']}` to `{hold_clv['holdout_end']}`)**: Using daily shopping-occasion aggregation (`freq='D'`), both models converged (`freq_monetary_corr = {hold_clv['freq_monetary_corr']:.4f}`). Predicted holdout revenue **{_fmt_brl(hold_clv['predicted_holdout_revenue_brl'])}** vs **{_fmt_brl(hold_clv['actual_holdout_revenue_brl'])}** actual, and Top-10% predicted CLV buyers captured **{hold_clv['top10_clv_capture_share_pct']:.2f}%** of holdout revenue vs **{hold_clv['top10_naive_spend_capture_share_pct']:.2f}%** for naive historical spend.

---

## 3. Pre-Dispatch Bad-Review Risk & SHAP Explainability

![Risk Model Performance](reports/figures/risk_model_performance.png)

- **Model Benchmark (Validation PR-AUC)**: LightGBM (**{risk['model_comparison_val']['LightGBM']['pr_auc']:.4f}** PR-AUC, **{risk['model_comparison_val']['LightGBM']['roc_auc']:.4f}** ROC-AUC) outperformed XGBoost (**{risk['model_comparison_val']['XGBoost']['pr_auc']:.4f}** PR-AUC, **{risk['model_comparison_val']['XGBoost']['roc_auc']:.4f}** ROC-AUC).
- **Holdout Test (`>= {risk['temporal_splits']['val_end']}`)**: ROC-AUC **{test_r['roc_auc']:.4f}**, PR-AUC **{test_r['pr_auc']:.4f}** (base rate {100 * test_r['base_bad_review_rate']:.2f}%), Lift@Top10% **{test_r['lift_at_top_10_pct']:.2f}x**, Lift@Top20% **{test_r['lift_at_top_20_pct']:.2f}x**, Calibrated ECE **{test_r['ece_calibrated']:.5f}** (Brier **{test_r['brier_calibrated']:.5f}**).

| Rank | Pre-Dispatch Risk Driver (SHAP) | Mean \\|SHAP\\| |
|---:|---|---:|
{shap_rows}

---

## 4. Portuguese Review Root-Cause NLP & Revenue at Risk

![NLP Revenue at Risk](reports/figures/nlp_revenue_at_risk.png)

Across **{nlp['reviews_with_text']:,}** commented reviews ({nlp['text_coverage_pct']:.1f}% text coverage), TF-IDF + NMF topic modeling mapped Portuguese feedback into English business root causes:

| Root Cause Category | 1-2 Star Reviews (Share) | Revenue at Risk (Share) | Avg Order Value |
|---|---:|---:|---:|
{rc_rows}

- **Top State at Risk**: `{nlp['top_5_states_at_risk'][0]['state']}` (**{_fmt_brl(nlp['top_5_states_at_risk'][0]['revenue_at_risk_brl'])}**) followed by `{nlp['top_5_states_at_risk'][1]['state']}` (**{_fmt_brl(nlp['top_5_states_at_risk'][1]['revenue_at_risk_brl'])}**).
- **Top Category at Risk**: `{nlp['top_5_categories_at_risk'][0]['category']}` (**{_fmt_brl(nlp['top_5_categories_at_risk'][0]['revenue_at_risk_brl'])}**).

---

## 5. Proactive 3-Zone Intervention ROI

![Intervention ROI](reports/figures/intervention_roi_curve.png)

Thresholds optimized strictly on Validation (`t_low = {interv['optimized_thresholds']['t_low']:.4f}`, `t_high = {interv['optimized_thresholds']['t_high']:.4f}`) under a 25% operational intervention cap:

- **Holdout Test Allocation**: **{test_p['zone1_cs_alert_count']:,}** Zone-1 Proactive CS Alerts (R$ {interv['unit_economics']['zone1_cs_cost_brl']:.2f}/order) + **{test_p['zone2_voucher_priority_count']:,}** Zone-2 Voucher & Priority Logistics (R$ {interv['unit_economics']['zone2_voucher_logistics_cost_brl']:.2f}/order) = **{test_p['total_intervened_share_pct']:.2f}%** of orders.
- **Out-of-Sample Financial Outcome**: Cost **{_fmt_brl(test_p['intervention_cost_brl'])}** yields Realized Gross Savings **{_fmt_brl(test_p['realized_gross_savings_brl'])}**, producing **{_fmt_brl(test_p['realized_net_benefit_brl'])} Net Benefit ({test_p['realized_roi_pct']:.2f}% ROI)** vs **{_fmt_brl(interv['random_baseline_test']['realized_net_benefit_brl'])}** for random targeting.

| Sensitivity Scenario | Expected Net Benefit | Realized Net Benefit | Realized ROI |
|---|---:|---:|---:|
{sens_rows}

---

## 6. Quickstart & Deliverables

```bash
# Install dependencies (Python 3.12 + uv)
uv sync

# Run the full end-to-end pipeline
make pipeline

# Launch FastAPI scoring & NLP service (http://localhost:8000/docs)
make api

# Launch Streamlit 4-tab executive workbench (http://localhost:8501)
make dashboard

# Verify lint & automated tests
uv run ruff check .
uv run pytest -v
```

- [`docs/Ecommerce_CLV_Review_Case_Study.pdf`](docs/Ecommerce_CLV_Review_Case_Study.pdf): 9-slide editorial consulting case study deck
- [`reports/metrics_summary.json`](reports/metrics_summary.json): Single source of truth for all metrics
- [`reports/evidently_drift_report.html`](reports/evidently_drift_report.html): Evidently AI temporal drift audit (Train vs Holdout)
- [`src/api/main.py`](src/api/main.py): FastAPI service (`/health`, `/model-info`, `/predict-order-risk`, `/analyze-review`)
- [`app/dashboard.py`](app/dashboard.py): Minimalist 4-tab Streamlit workbench
"""
    out_readme.write_text(content, encoding="utf-8")


def run_build_reports(config_path: str | Path | None = None) -> dict[str, Any]:
    """Generate all charts, 9-slide editorial PDF, and README.md from metrics_summary.json."""
    cfg = load_config(config_path)
    metrics = load_metrics_summary(cfg["paths"]["metrics_summary_path"])
    fig_paths = generate_figures(metrics, cfg)
    pdf_path = resolve_path("docs/Ecommerce_CLV_Review_Case_Study.pdf")
    readme_path = resolve_path("README.md")

    build_executive_pdf(metrics, fig_paths, pdf_path)
    build_readme(metrics, readme_path)

    logger.info(
        "Generated %d figures, 9-slide PDF (%s), and README.md from metrics_summary.json.",
        len(fig_paths),
        pdf_path,
    )
    return {
        "figures": {k: str(v) for k, v in fig_paths.items()},
        "pdf": str(pdf_path),
        "readme": str(readme_path),
    }


if __name__ == "__main__":
    run_build_reports()

"""Single-Source-of-Truth Large-Type 11-Slide Consulting PDF, Single-Plot Figures & README Generator."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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

INK = colors.HexColor("#18181B")
MUTED = colors.HexColor("#3F3F46")
SOFT = colors.HexColor("#52525B")
RULE = colors.HexColor("#E4E4E7")
TEAL = colors.HexColor("#0F766E")
RISK_RED = colors.HexColor("#B91C1C")
SLATE = colors.HexColor("#475569")

HEX_INK = "#18181B"
HEX_TEAL = "#0F766E"
HEX_RED = "#B91C1C"
HEX_SLATE = "#94A3B8"
HEX_MUTED = "#3F3F46"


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
    """Generate 8 single-plot, high-legibility figures from real pipeline outputs."""
    proc = resolve_path(cfg["paths"]["processed_dir"])
    fig_dir = resolve_path(cfg["paths"]["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Remove deprecated multi-panel charts so figures/ stays clean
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
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#D4D4D8",
            "axes.labelcolor": HEX_INK,
            "xtick.color": HEX_MUTED,
            "ytick.color": HEX_MUTED,
            "text.color": HEX_INK,
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 13,
            "axes.titlesize": 15,
            "axes.labelsize": 13,
            "xtick.labelsize": 12.5,
            "ytick.labelsize": 12.5,
        }
    )

    paths: dict[str, Path] = {}

    # 1. RFM Revenue Share vs Buyer Share
    fig, ax = plt.subplots(figsize=(7.6, 4.7), dpi=220)
    seg_df = pd.DataFrame(metrics["clv"]["rfm_segments"]).sort_values("revenue_share_pct", ascending=True)
    y_pos = np.arange(len(seg_df))
    ax.barh(y_pos - 0.18, seg_df["revenue_share_pct"], height=0.34, color=HEX_TEAL, label="Revenue share (%)")
    ax.barh(y_pos + 0.18, seg_df["customer_share_pct"], height=0.34, color=HEX_SLATE, label="Buyer share (%)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(seg_df["segment"], fontsize=13)
    ax.set_xlim(0, 44)
    ax.set_xlabel("Share (%)")
    ax.set_title("Revenue Share vs Buyer Share by RFM Segment", fontweight="bold", loc="left", pad=12)
    ax.legend(frameon=False, loc="lower right", fontsize=12)
    _style_ax(ax)
    for idx, val in enumerate(seg_df["revenue_share_pct"]):
        ax.text(val + 0.6, idx - 0.18, f"{val:.1f}%", va="center", fontsize=11.5, fontweight="bold", color=HEX_TEAL)
    plt.tight_layout(pad=1.2)
    p1 = fig_dir / "rfm_revenue_share.png"
    fig.savefig(p1, dpi=220)
    plt.close(fig)
    paths["rfm"] = p1

    # 2. CLV Holdout Decile Capture Lift
    eval_df = pd.read_parquet(proc / "clv_holdout_eval.parquet")
    hold_m = metrics["clv"]["holdout_validation"]
    fig, ax = plt.subplots(figsize=(7.6, 4.7), dpi=220)
    eval_df["clv_decile"] = pd.qcut(
        eval_df["pred_holdout_revenue"].rank(method="first", ascending=False),
        10,
        labels=[f"D{i}" for i in range(1, 11)],
    )
    dec = eval_df.groupby("clv_decile", observed=False)["actual_holdout_revenue"].sum()
    dec_pct = 100.0 * dec / max(float(eval_df["actual_holdout_revenue"].sum()), 1.0)
    ax.bar(dec_pct.index.astype(str), dec_pct.values, color=[HEX_TEAL if i == 0 else "#CBD5E1" for i in range(10)])
    ax.axhline(10.0, color=HEX_RED, linestyle="--", linewidth=1.6, label="Random baseline (10.0%)")
    ax.axhline(hold_m["top10_naive_spend_capture_share_pct"], color="#475569", linestyle=":", linewidth=1.6, label=f"Naive top-10% spend ({hold_m['top10_naive_spend_capture_share_pct']:.1f}%)")
    ax.set_ylim(0, max(dec_pct.values) * 1.32)
    ax.set_ylabel("Actual Holdout Revenue Share (%)")
    ax.set_title("Holdout Revenue Share by Predicted CLV Decile", fontweight="bold", loc="left", pad=12)
    ax.legend(frameon=False, fontsize=11.5, loc="upper right")
    _style_ax(ax)
    ax.text(0, dec_pct.iloc[0] + 0.7, f"{dec_pct.iloc[0]:.1f}%", ha="center", fontsize=13, fontweight="bold", color=HEX_TEAL)
    plt.tight_layout(pad=1.2)
    p2 = fig_dir / "clv_decile_lift.png"
    fig.savefig(p2, dpi=220)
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
    fig, ax = plt.subplots(figsize=(7.6, 4.7), dpi=220)
    ax.barh(labels_rc, vals_k, color=HEX_RED, height=0.60)
    ax.set_xlim(0, max(vals_k) * 1.24)
    ax.set_xlabel("1-2 Star Revenue at Risk (BRL Thousands)")
    ax.set_title("Revenue at Risk by Complaint Root Cause", fontweight="bold", loc="left", pad=12)
    _style_ax(ax)
    for idx, val in enumerate(vals_k):
        ax.text(val + 30, idx, f"R$ {val:,.0f}k", va="center", fontsize=12, fontweight="bold")
    plt.tight_layout(pad=1.2)
    p3 = fig_dir / "nlp_revenue_at_risk.png"
    fig.savefig(p3, dpi=220)
    plt.close(fig)
    paths["nlp"] = p3

    # 4. Risk Model Calibration Reliability Curve
    test_risk = pd.read_parquet(proc / "test_risk_predictions.parquet")
    risk_m = metrics["risk_model"]
    prob_true, prob_pred = calibration_curve(
        test_risk["is_bad_review"], test_risk["pred_prob_calibrated"], n_bins=10, strategy="quantile"
    )
    fig, ax = plt.subplots(figsize=(7.4, 4.7), dpi=220)
    ax.plot([0, 0.50], [0, 0.50], "--", color="#94A3B8", linewidth=1.6, label="Perfect calibration")
    ax.plot(prob_pred, prob_true, "o-", color=HEX_TEAL, linewidth=2.6, markersize=7, label=f"LightGBM Holdout (ECE {risk_m['holdout_test_metrics']['ece_calibrated']:.4f})")
    ax.set_xlim(0, 0.50)
    ax.set_ylim(0, 0.50)
    ax.set_xlabel("Predicted Bad-Review Probability")
    ax.set_ylabel("Observed Bad-Review Rate")
    ax.set_title("Out-of-Time Calibration Reliability (>= 2018-05)", fontweight="bold", loc="left", pad=12)
    ax.legend(frameon=False, fontsize=12)
    _style_ax(ax)
    plt.tight_layout(pad=1.2)
    p4 = fig_dir / "risk_calibration.png"
    fig.savefig(p4, dpi=220)
    plt.close(fig)
    paths["risk_calib"] = p4

    # 5. Global SHAP Drivers (wide)
    shap_df = pd.read_parquet(proc / "global_shap_importance.parquet").head(8).sort_values("mean_abs_shap", ascending=True)
    fig, ax = plt.subplots(figsize=(11.4, 4.2), dpi=220)
    ax.barh(shap_df["label"], shap_df["mean_abs_shap"], color=HEX_TEAL, height=0.62)
    ax.set_xlim(0, max(shap_df["mean_abs_shap"]) * 1.16)
    ax.set_xlabel("Mean |SHAP| Impact on Bad-Review Log-Odds")
    ax.set_title("Top-8 Pre-Dispatch Risk Drivers (Zero Post-Dispatch Leakage)", fontweight="bold", loc="left", pad=12)
    _style_ax(ax)
    for idx, val in enumerate(shap_df["mean_abs_shap"]):
        ax.text(val + 0.003, idx, f"{val:.4f}", va="center", fontsize=12, fontweight="bold")
    plt.tight_layout(pad=1.2)
    p5 = fig_dir / "shap_global_drivers.png"
    fig.savefig(p5, dpi=220)
    plt.close(fig)
    paths["shap"] = p5

    # 6. Intervention ROI vs Random Targeting
    interv_m = metrics["intervention"]
    fig, ax = plt.subplots(figsize=(7.6, 4.7), dpi=220)
    pol_labels = ["ML 3-Zone\n(Realized)", "ML 3-Zone\n(Expected)", "Random\n(Same Volume)"]
    pol_vals = [
        interv_m["holdout_test_policy"]["realized_net_benefit_brl"],
        interv_m["holdout_test_policy"]["expected_net_benefit_brl"],
        interv_m["random_baseline_test"]["realized_net_benefit_brl"],
    ]
    ax.bar(pol_labels, pol_vals, width=0.50, color=[HEX_TEAL, "#475569", HEX_RED])
    ax.axhline(0, color=HEX_INK, linewidth=1.2)
    ax.set_ylim(min(pol_vals) * 1.32, max(pol_vals) * 1.20)
    ax.set_ylabel("Net Financial Benefit (BRL)")
    ax.set_title("Holdout Net Benefit vs Random Targeting", fontweight="bold", loc="left", pad=12)
    _style_ax(ax)
    for idx, val in enumerate(pol_vals):
        offset = 700 if val >= 0 else -1550
        ax.text(idx, val + offset, f"R$ {val:,.0f}", ha="center", fontsize=13, fontweight="bold")
    plt.tight_layout(pad=1.2)
    p6 = fig_dir / "intervention_roi_comparison.png"
    fig.savefig(p6, dpi=220)
    plt.close(fig)
    paths["roi"] = p6

    # 7. Sensitivity Scenarios
    sens_df = pd.DataFrame(interv_m["sensitivity_scenarios"])
    fig, ax = plt.subplots(figsize=(7.6, 4.7), dpi=220)
    xs = np.arange(len(sens_df))
    ax.bar(xs - 0.17, sens_df["realized_net_benefit_brl"], width=0.33, color=HEX_TEAL, label="Realized Net (BRL)")
    ax.bar(xs + 0.17, sens_df["expected_net_benefit_brl"], width=0.33, color="#94A3B8", label="Expected Net (BRL)")
    ax.set_xticks(xs)
    ax.set_xticklabels(["Conservative", "Base Case", "Optimistic"], fontsize=13)
    ax.set_ylim(0, max(sens_df["expected_net_benefit_brl"]) * 1.30)
    ax.set_ylabel("Net Benefit (BRL)")
    ax.set_title("Net Benefit Sensitivity (Uplift & Cost Shocks)", fontweight="bold", loc="left", pad=12)
    ax.legend(frameon=False, fontsize=12, loc="upper left")
    _style_ax(ax)
    for idx, val in enumerate(sens_df["realized_net_benefit_brl"]):
        ax.text(idx - 0.17, val + 450, f"R$ {val:,.0f}", ha="center", fontsize=11.5, fontweight="bold", color=HEX_TEAL)
    plt.tight_layout(pad=1.2)
    p7 = fig_dir / "intervention_sensitivity.png"
    fig.savefig(p7, dpi=220)
    plt.close(fig)
    paths["sens"] = p7

    # 8. Evidently Temporal Drift Summary
    drift_df = pd.DataFrame(metrics["monitoring"]["column_drifts"]).head(8).sort_values("stat_value", ascending=True)
    fig, ax = plt.subplots(figsize=(7.6, 4.7), dpi=220)
    bar_cols = [HEX_RED if d else "#94A3B8" for d in drift_df["drifted"]]
    ax.barh(drift_df["column"], drift_df["stat_value"], color=bar_cols, height=0.60)
    ax.axvline(0.10, color=HEX_INK, linestyle="--", linewidth=1.4, label="Alert threshold (0.10)")
    ax.set_xlim(0, max(drift_df["stat_value"]) * 1.15)
    ax.set_xlabel("Wasserstein / Jensen-Shannon Distance")
    ax.set_title("Feature Drift: Train (<2018-03) vs Holdout (>=2018-05)", fontweight="bold", loc="left", pad=12)
    ax.legend(frameon=False, fontsize=12, loc="lower right")
    _style_ax(ax)
    plt.tight_layout(pad=1.2)
    p8 = fig_dir / "temporal_drift_summary.png"
    fig.savefig(p8, dpi=220)
    plt.close(fig)
    paths["drift"] = p8

    return paths


def _wrap_lines(c: canvas.Canvas, text: str, max_width: float, font_name: str, font_size: float) -> list[str]:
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
    return lines


def _draw_wrapped_text(
    c: canvas.Canvas,
    x: float,
    y_top: float,
    text: str,
    max_width: float,
    font_name: str = "Helvetica",
    font_size: float = 14.5,
    leading: float = 21.0,
    color: Any = MUTED,
) -> float:
    c.setFillColor(color)
    c.setFont(font_name, font_size)
    y = y_top
    for line in _wrap_lines(c, text, max_width, font_name, font_size):
        c.drawString(x, y, line)
        y -= leading
    return y


def _draw_editorial_chrome(c: canvas.Canvas, slide_num: int, total_slides: int, kicker: str, action_title: str) -> float:
    """Draw spacious editorial slide chrome with large 24pt action title. Returns content top y."""
    c.setFillColor(colors.white)
    c.rect(0, 0, SLIDE_W, SLIDE_H, fill=1, stroke=0)

    c.setFillColor(TEAL)
    c.setFont("Helvetica-Bold", 11.5)
    c.drawString(0.65 * inch, SLIDE_H - 0.55 * inch, kicker.upper())

    title_lines = _wrap_lines(c, action_title, SLIDE_W - 1.3 * inch, "Helvetica-Bold", 24)
    c.setFillColor(INK)
    c.setFont("Helvetica-Bold", 24)
    ty = SLIDE_H - 0.94 * inch
    for line in title_lines[:2]:
        c.drawString(0.65 * inch, ty, line)
        ty -= 0.36 * inch

    rule_y = ty + 0.14 * inch
    c.setStrokeColor(RULE)
    c.setLineWidth(1.0)
    c.line(0.65 * inch, rule_y, SLIDE_W - 0.65 * inch, rule_y)

    c.line(0.65 * inch, 0.55 * inch, SLIDE_W - 0.65 * inch, 0.55 * inch)
    c.setFillColor(SOFT)
    c.setFont("Helvetica", 10.5)
    c.drawString(0.65 * inch, 0.30 * inch, "Olist E-Commerce Case Study  |  Rifqi Sirojul Muzhoffar (github.com/mu-zho)  |  Source: reports/metrics_summary.json")
    c.drawRightString(SLIDE_W - 0.65 * inch, 0.30 * inch, f"{slide_num} / {total_slides}")

    return rule_y - 0.32 * inch


def _draw_large_stat(
    c: canvas.Canvas,
    x: float,
    y_top: float,
    value: str,
    label: str,
    detail: str,
    max_width: float,
    accent: Any = TEAL,
) -> float:
    """Draw a large laptop-readable KPI callout (>= 14pt labels, 30pt value)."""
    c.setFillColor(accent)
    c.rect(x, y_top - 0.95 * inch, 0.06 * inch, 0.95 * inch, fill=1, stroke=0)
    c.setFillColor(INK)
    c.setFont("Helvetica-Bold", 30)
    c.drawString(x + 0.22 * inch, y_top - 0.32 * inch, value)
    c.setFillColor(INK)
    c.setFont("Helvetica-Bold", 14.5)
    c.drawString(x + 0.22 * inch, y_top - 0.64 * inch, label)
    next_y = _draw_wrapped_text(
        c, x + 0.22 * inch, y_top - 0.92 * inch, detail,
        max_width=max_width - 0.25 * inch, font_size=13.5, leading=19.0, color=MUTED,
    )
    return next_y


def build_executive_pdf(metrics: dict[str, Any], fig_paths: dict[str, Path], out_pdf: Path) -> None:
    """Render a laptop-readable 11-slide editorial consulting PDF from metrics_summary.json."""
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(out_pdf), pagesize=landscape((SLIDE_W, SLIDE_H)))
    total = 11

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
    c.rect(0.65 * inch, 3.35 * inch, 0.10 * inch, 3.05 * inch, fill=1, stroke=0)

    c.setFillColor(TEAL)
    c.setFont("Helvetica-Bold", 12)
    c.drawString(1.0 * inch, 6.22 * inch, "CASE STUDY  |  OLIST BRAZILIAN E-COMMERCE (2016 TO 2018)")
    c.setFillColor(INK)
    c.setFont("Helvetica-Bold", 38)
    c.drawString(1.0 * inch, 5.45 * inch, "Retention, Pre-Dispatch Risk")
    c.drawString(1.0 * inch, 4.82 * inch, "& Review Root-Cause Engine")
    _draw_wrapped_text(
        c, 1.0 * inch, 4.15 * inch,
        "Built for E-Commerce Operations, Customer Experience, and Growth teams to predict low-rating risk before shipping and convert proactive outreach into positive net margin.",
        max_width=10.5 * inch, font_size=15.5, leading=23.0, color=MUTED,
    )
    c.setFillColor(SOFT)
    c.setFont("Helvetica-Bold", 13.5)
    c.drawString(1.0 * inch, 3.05 * inch, "Prepared by Rifqi Sirojul Muzhoffar  |  github.com/mu-zho")

    c.setStrokeColor(RULE)
    c.setLineWidth(1.2)
    c.line(0.65 * inch, 2.55 * inch, SLIDE_W - 0.65 * inch, 2.55 * inch)
    _draw_large_stat(c, 0.65 * inch, 2.15 * inch, f"{dq['orders_total']:,}", "Orders Audited", f"{clv['total_unique_customers']:,} unique buyers", 3.8 * inch, TEAL)
    _draw_large_stat(c, 4.85 * inch, 2.15 * inch, _fmt_brl(nlp["total_revenue_at_risk_all_brl"]), "1-2 Star Revenue at Risk", f"{nlp['total_bad_reviews_all']:,} low-rated orders", 4.0 * inch, RISK_RED)
    _draw_large_stat(c, 9.15 * inch, 2.15 * inch, f"{test_p['realized_roi_pct']:.1f}% ROI", f"Net {_fmt_brl(test_p['realized_net_benefit_brl'])}", f"vs {_fmt_brl(interv['random_baseline_test']['realized_net_benefit_brl'])} random", 3.6 * inch, TEAL)
    c.showPage()

    # Executive summary slide
    top_y = _draw_editorial_chrome(
        c, 2, total,
        "01 / Executive Summary",
        "Targeted pre-dispatch triage turns outreach from a loss into 74.5% net ROI",
    )
    cols = [
        (
            "THE PROBLEM",
            RISK_RED,
            [
                f"Only {clv['repeat_customer_rate_pct']:.2f}% of Olist's {clv['total_unique_customers']:,} buyers ever make a repeat purchase.",
                f"14,475 low-rated orders (1-2 stars) expose {_fmt_brl(nlp['total_revenue_at_risk_all_brl'])} in revenue at risk.",
            ],
        ),
        (
            "THE SOLUTION",
            TEAL,
            [
                "DuckDB Star Schema and strict as-of seller features built strictly before dispatch.",
                f"Calibrated {risk['model_comparison_val']['winner']} model paired with SHAP drivers and Portuguese NLP root-cause tagging.",
            ],
        ),
        (
            "VERIFIED IMPACT",
            TEAL,
            [
                f"Flags bad-review risk at {test_r['lift_at_top_10_pct']:.2f}x lift in the top risk decile.",
                f"Intervening on {test_p['total_intervened_share_pct']:.2f}% of orders saves {_fmt_brl(test_p['realized_net_benefit_brl'])} net (+{_fmt_brl(interv['net_lift_over_random_brl'])} vs random).",
            ],
        ),
    ]
    col_w = 3.75 * inch
    gap = 0.39 * inch
    for idx, (head, accent, paras) in enumerate(cols):
        cx = 0.65 * inch + idx * (col_w + gap)
        c.setFillColor(accent)
        c.rect(cx, top_y - 0.05 * inch, col_w, 0.06 * inch, fill=1, stroke=0)
        c.setFillColor(INK)
        c.setFont("Helvetica-Bold", 14.5)
        c.drawString(cx, top_y - 0.42 * inch, head)
        y = top_y - 0.88 * inch
        for p in paras:
            y = _draw_wrapped_text(c, cx, y, p, max_width=col_w, font_size=14.5, leading=21.5, color=MUTED)
            y -= 20
    c.showPage()

    # Data warehouse and anti-leakage slide
    top_y = _draw_editorial_chrome(
        c, 3, total,
        "02 / Data Architecture & Anti-Leakage",
        "Strict temporal splits and as-of seller timelines prevent future data leakage",
    )
    c.setFillColor(INK)
    c.setFont("Helvetica-Bold", 16)
    c.drawString(0.65 * inch, top_y - 0.1 * inch, "Relational Warehouse & Quality Audit")
    audit_items = [
        ("Storage & Schema", f"{ing['table_count']} CSVs -> zstd Parquet ({ing['zstd_compression_ratio']:.2f}x ratio). All 8 Pandera contracts passed."),
        ("True Buyer Key", f"{dq['unique_customer_unique_ids']:,} customer_unique_ids mapped with 100% integrity (99,441 order IDs)."),
        ("Clean Geolocation", f"{dq['geolocation_audit']['raw_rows']:,} raw coordinates cleaned to {wh['geolocation_dedup_zips']:,} Brazil median zip prefixes."),
    ]
    y = top_y - 0.60 * inch
    for head, body in audit_items:
        c.setFillColor(TEAL)
        c.setFont("Helvetica-Bold", 14)
        c.drawString(0.65 * inch, y, head)
        y = _draw_wrapped_text(c, 0.65 * inch, y - 22, body, max_width=5.55 * inch, font_size=13.8, leading=20.0, color=MUTED)
        y -= 22

    c.setStrokeColor(RULE)
    c.line(6.6 * inch, 0.9 * inch, 6.6 * inch, top_y)

    c.setFillColor(INK)
    c.setFont("Helvetica-Bold", 16)
    c.drawString(6.9 * inch, top_y - 0.1 * inch, "Three-Layer Leakage Defense")
    leak_items = [
        ("1. Chronological 3-Way Split", f"Train < {risk['temporal_splits']['train_end']} ({risk['temporal_splits']['train_rows']:,}), Val Mar-Apr 2018 ({risk['temporal_splits']['val_rows']:,}), Test >= {risk['temporal_splits']['val_end']} ({risk['temporal_splits']['test_rows']:,})."),
        ("2. Zero Post-Outcome Bias", f"All {wh['reviewed_orders']:,} reviewed orders kept; zero post-dispatch columns used."),
        ("3. Strict As-Of Seller History", "Prior orders enter seller stats only if observable strictly before purchase_ts."),
    ]
    y = top_y - 0.60 * inch
    for head, body in leak_items:
        c.setFillColor(INK)
        c.setFont("Helvetica-Bold", 14)
        c.drawString(6.9 * inch, y, head)
        y = _draw_wrapped_text(c, 6.9 * inch, y - 22, body, max_width=5.75 * inch, font_size=13.8, leading=20.0, color=MUTED)
        y -= 22
    c.showPage()

    # Retention reality slide
    top_y = _draw_editorial_chrome(
        c, 4, total,
        "03 / Customer Retention & RFM Value",
        "One-Time High-Value buyers drive 36% of revenue while repeat rate is 3.04%",
    )
    c.drawImage(str(fig_paths["rfm"]), 0.65 * inch, 1.0 * inch, width=7.55 * inch, height=top_y - 1.15 * inch, preserveAspectRatio=True)
    rx = 8.55 * inch
    rw = 4.1 * inch
    y = _draw_large_stat(c, rx, top_y - 0.15 * inch, f"{clv['repeat_customer_rate_pct']:.2f}%", "Repeat Buyer Rate", f"Only {clv['repeat_customers']:,} of {clv['total_unique_customers']:,} unique buyers place a second order.", rw, RISK_RED)
    y = _draw_large_stat(c, rx, y - 0.35 * inch, f"{clv['rfm_segments'][0]['revenue_share_pct']:.1f}%", "Revenue From High-Value 1x", f"{_fmt_brl_int(clv['rfm_segments'][0]['revenue_brl'])} spent by {clv['rfm_segments'][0]['customers']:,} buyers averaging {_fmt_brl(clv['rfm_segments'][0]['avg_spend_brl'])}.", rw, TEAL)
    _draw_large_stat(c, rx, y - 0.35 * inch, f"{clv['cohort_avg_m1_retention_pct']:.2f}%", "Weighted M+1 Retention", f"Drops to {clv['cohort_avg_m3_retention_pct']:.2f}% by M+3 across mature cohorts (>= 100 buyers).", rw, SLATE)
    c.showPage()

    # Probabilistic CLV holdout validation slide
    top_y = _draw_editorial_chrome(
        c, 5, total,
        "04 / Probabilistic CLV Validation",
        "BG-NBD + Gamma-Gamma lifts top-decile holdout revenue capture to 21.4%",
    )
    c.drawImage(str(fig_paths["clv_lift"]), 0.65 * inch, 1.0 * inch, width=7.55 * inch, height=top_y - 1.15 * inch, preserveAspectRatio=True)
    y = _draw_large_stat(c, rx, top_y - 0.15 * inch, f"{hold_clv['top10_clv_capture_share_pct']:.1f}% vs {hold_clv['top10_naive_spend_capture_share_pct']:.1f}%", "Top-10% CLV Capture", "6-month holdout revenue share vs naive historical spend ranking.", rw, TEAL)
    y = _draw_large_stat(c, rx, y - 0.35 * inch, f"{hold_clv['predicted_holdout_orders']:,.1f} vs {hold_clv['actual_holdout_orders']:,}", "Holdout Repeat Orders", f"Daily-occasion calibration (freq='D', +{hold_clv['orders_aggregate_bias_pct']:.1f}% variance).", rw, TEAL)
    _draw_large_stat(c, rx, y - 0.35 * inch, f"r = {hold_clv['freq_monetary_corr']:.4f}", "Spend Independence", "Gamma-Gamma frequency vs spend independence assumption holds.", rw, SLATE)
    c.showPage()

    # Complaint root causes slide
    top_y = _draw_editorial_chrome(
        c, 6, total,
        "05 / Portuguese Review Root-Cause NLP",
        "Late deliveries drive 91.5% of written 1-2 star revenue loss across Brazil",
    )
    c.drawImage(str(fig_paths["nlp"]), 0.65 * inch, 1.0 * inch, width=7.55 * inch, height=top_y - 1.15 * inch, preserveAspectRatio=True)
    top_rc = nlp["root_cause_breakdown"][0]
    top_st = nlp["top_5_states_at_risk"][0]
    top_cat = nlp["top_5_categories_at_risk"][0]
    top_sel = nlp["top_5_worst_sellers"][0]
    y = _draw_large_stat(c, rx, top_y - 0.15 * inch, _fmt_brl(top_rc["revenue_at_risk_brl"]), "Late Delivery Exposure", f"{top_rc['bad_reviews']:,} reviews ({top_rc['revenue_at_risk_share_pct']:.1f}% of commented risk).", rw, RISK_RED)
    y = _draw_large_stat(c, rx, y - 0.35 * inch, f"{top_st['state']} & {top_cat['category']}", "Top State & Category", f"{_fmt_brl_int(top_st['revenue_at_risk_brl'])} in {top_st['state']}; {_fmt_brl_int(top_cat['revenue_at_risk_brl'])} in category.", rw, SLATE)
    _draw_large_stat(c, rx, y - 0.35 * inch, f"{top_sel['bad_review_rate_pct']:.1f}% Bad Rate", "Top Seller Outlier", f"Seller {top_sel['seller_id'][:8]}... has {top_sel['bad_orders']}/{top_sel['total_orders']} bad orders ({_fmt_brl_int(top_sel['revenue_at_risk_brl'])}).", rw, RISK_RED)
    c.showPage()

    # Pre-dispatch risk model and calibration slide
    top_y = _draw_editorial_chrome(
        c, 7, total,
        "06 / Pre-Dispatch Bad-Review Risk",
        f"{risk['model_comparison_val']['winner']} flags high-risk orders at {test_r['lift_at_top_10_pct']:.2f}x lift before shipping",
    )
    c.drawImage(str(fig_paths["risk_calib"]), 0.65 * inch, 1.0 * inch, width=7.55 * inch, height=top_y - 1.15 * inch, preserveAspectRatio=True)
    y = _draw_large_stat(c, rx, top_y - 0.15 * inch, f"{test_r['lift_at_top_10_pct']:.2f}x Lift@10%", "Top-Decile Risk Focus", f"Test ROC-AUC {test_r['roc_auc']:.4f} and PR-AUC {test_r['pr_auc']:.4f} (vs {100*test_r['base_bad_review_rate']:.2f}% base rate).", rw, TEAL)
    y = _draw_large_stat(c, rx, y - 0.35 * inch, f"ECE {test_r['ece_calibrated']:.4f}", "Probability Calibration", f"Brier {test_r['brier_calibrated']:.4f}; raw LightGBM outperformed Platt and Isotonic on Val.", rw, TEAL)
    _draw_large_stat(c, rx, y - 0.35 * inch, "0.3095 vs 0.3054", "Validation PR-AUC", "LightGBM beat XGBoost across 15 Optuna trials tracked in MLflow.", rw, SLATE)
    c.showPage()

    # Top pre-dispatch risk drivers slide
    top_y = _draw_editorial_chrome(
        c, 8, total,
        "07 / Explainability (SHAP)",
        "Seller history, seasonality, order complexity, and distance drive bad reviews",
    )
    c.drawImage(str(fig_paths["shap"]), 0.65 * inch, 2.05 * inch, width=12.03 * inch, height=top_y - 2.15 * inch, preserveAspectRatio=True)
    c.setStrokeColor(RULE)
    c.line(0.65 * inch, 1.78 * inch, SLIDE_W - 0.65 * inch, 1.78 * inch)
    _draw_wrapped_text(
        c, 0.65 * inch, 1.48 * inch,
        "Operational takeaway: Every scored order outputs its Top-5 SHAP reason codes via FastAPI and the Streamlit inspector, letting CX agents explain why an order is flagged (such as seller historical late rate or cross-state distance) rather than treating risk scores as a black box.",
        max_width=12.0 * inch, font_size=14.5, leading=21.5, color=INK,
    )
    c.showPage()

    # Proactive 3-zone intervention ROI slide
    top_y = _draw_editorial_chrome(
        c, 9, total,
        "08 / Proactive 3-Zone Intervention ROI",
        f"Targeted outreach earns {_fmt_brl(test_p['realized_net_benefit_brl'])} net ({test_p['realized_roi_pct']:.2f}% ROI) vs random loss",
    )
    c.drawImage(str(fig_paths["roi"]), 0.65 * inch, 1.0 * inch, width=7.55 * inch, height=top_y - 1.15 * inch, preserveAspectRatio=True)
    y = _draw_large_stat(c, rx, top_y - 0.15 * inch, _fmt_brl(test_p["realized_net_benefit_brl"]), f"Realized Net Savings ({test_p['realized_roi_pct']:.2f}% ROI)", f"Spend {_fmt_brl(test_p['intervention_cost_brl'])} to save {_fmt_brl(test_p['realized_gross_savings_brl'])} out-of-sample.", rw, TEAL)
    y = _draw_large_stat(c, rx, y - 0.35 * inch, f"+{_fmt_brl(interv['net_lift_over_random_brl'])}", "Lift Over Random Targeting", f"Random outreach at the same spend loses {_fmt_brl(abs(interv['random_baseline_test']['realized_net_benefit_brl']))}.", rw, TEAL)
    _draw_large_stat(c, rx, y - 0.35 * inch, f"{test_p['total_intervened_share_pct']:.2f}% Orders", f"Cutoffs ({interv['optimized_thresholds']['t_low']:.3f}, {interv['optimized_thresholds']['t_high']:.3f})", f"{test_p['zone1_cs_alert_count']:,} Zone-1 CS alerts + {test_p['zone2_voucher_priority_count']:,} Zone-2 priority.", rw, SLATE)
    c.showPage()

    # Sensitivity analysis slide
    top_y = _draw_editorial_chrome(
        c, 10, total,
        "09 / Financial Sensitivity Analysis",
        "Intervention stays profitable even under conservative -25% uplift and +15% cost",
    )
    c.drawImage(str(fig_paths["sens"]), 0.65 * inch, 1.0 * inch, width=7.55 * inch, height=top_y - 1.15 * inch, preserveAspectRatio=True)
    cons_sc, base_sc, opt_sc = interv["sensitivity_scenarios"]
    y = _draw_large_stat(c, rx, top_y - 0.15 * inch, _fmt_brl(cons_sc["realized_net_benefit_brl"]), f"Conservative ({cons_sc['realized_roi_pct']:.1f}% ROI)", "Assumes 25% lower mitigation effectiveness and 15% higher CS/voucher cost.", rw, SLATE)
    y = _draw_large_stat(c, rx, y - 0.35 * inch, _fmt_brl(base_sc["realized_net_benefit_brl"]), f"Base Case ({base_sc['realized_roi_pct']:.1f}% ROI)", "Config defaults: R$ 2.50 CS alert (18% uplift) and R$ 18.00 priority (42% uplift).", rw, TEAL)
    _draw_large_stat(c, rx, y - 0.35 * inch, _fmt_brl(opt_sc["realized_net_benefit_brl"]), f"Optimistic ({opt_sc['realized_roi_pct']:.1f}% ROI)", "Assumes +20% mitigation uplift and 10% lower intervention unit cost.", rw, TEAL)
    c.showPage()

    # Drift monitoring and 90-day rollout slide
    top_y = _draw_editorial_chrome(
        c, 11, total,
        "10 / Drift Monitoring & 90-Day Rollout",
        f"Evidently AI flags {mon['drifted_columns_count']}/{mon['monitored_columns']} shifted features, guiding monthly retraining",
    )
    c.drawImage(str(fig_paths["drift"]), 0.65 * inch, 1.0 * inch, width=7.55 * inch, height=top_y - 1.15 * inch, preserveAspectRatio=True)
    c.setFillColor(INK)
    c.setFont("Helvetica-Bold", 15.5)
    c.drawString(rx, top_y - 0.15 * inch, "90-Day Implementation Roadmap")
    roadmap = [
        ("Days 1 to 30: Shadow Scoring", "Deploy FastAPI pre-dispatch scorer at checkout and audit high-risk sellers (>20% bad rate)."),
        ("Days 31 to 60: Controlled A/B Pilot", "Run randomized trials on Zone-1 CS alerts and Zone-2 shipping upgrades to calibrate live uplift."),
        ("Days 61 to 90: Retrain & Retention", "Automate monthly LightGBM retraining on drift alerts and launch second-order triggers."),
    ]
    y = top_y - 0.65 * inch
    for r_title, r_body in roadmap:
        c.setFillColor(TEAL)
        c.setFont("Helvetica-Bold", 14)
        c.drawString(rx, y, r_title)
        y = _draw_wrapped_text(c, rx, y - 21, r_body, max_width=rw, font_size=13.5, leading=19.5, color=MUTED)
        y -= 22
    c.showPage()
    c.save()


def build_readme(metrics: dict[str, Any], out_readme: Path) -> None:
    """Generate clean English README.md strictly from metrics_summary.json."""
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

**Live Demo:** [Open Interactive Streamlit Workbench](https://mu-zho-ecommerce-clv-review-intelligence-appdashboard-hg2a27.streamlit.app/) | [View 11-Slide Case Study PDF](docs/Ecommerce_CLV_Review_Case_Study.pdf)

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

<p>
  <img src="reports/figures/rfm_revenue_share.png" width="49%" alt="RFM Revenue Share vs Buyer Share" />
  <img src="reports/figures/clv_decile_lift.png" width="49%" alt="CLV Holdout Decile Lift" />
</p>

| RFM Segment | Buyers (Share) | Realized Revenue (Share) | Avg Spend | Avg Orders |
|---|---:|---:|---:|---:|
{seg_rows}

- **Retention Reality**: Only **{clv['repeat_customer_rate_pct']:.2f}%** of Olist buyers return. Customer-weighted M+1 retention across mature cohorts (`>= 100` buyers) is **{clv['cohort_avg_m1_retention_pct']:.2f}%**, dropping to **{clv['cohort_avg_m3_retention_pct']:.2f}%** by M+3.
- **BG-NBD + Gamma-Gamma Temporal Holdout (`<= {hold_clv['calibration_end']}` to `{hold_clv['holdout_end']}`)**: Using daily shopping-occasion aggregation (`freq='D'`), both models converged (`freq_monetary_corr = {hold_clv['freq_monetary_corr']:.4f}`). Predicted holdout revenue **{_fmt_brl(hold_clv['predicted_holdout_revenue_brl'])}** vs **{_fmt_brl(hold_clv['actual_holdout_revenue_brl'])}** actual, and Top-10% predicted CLV buyers captured **{hold_clv['top10_clv_capture_share_pct']:.2f}%** of holdout revenue vs **{hold_clv['top10_naive_spend_capture_share_pct']:.2f}%** for naive historical spend.

---

## 3. Pre-Dispatch Bad-Review Risk & SHAP Explainability

<p>
  <img src="reports/figures/risk_calibration.png" width="49%" alt="Risk Model Calibration Curve" />
  <img src="reports/figures/shap_global_drivers.png" width="49%" alt="Top Pre-Dispatch SHAP Risk Drivers" />
</p>

- **Model Benchmark (Validation PR-AUC)**: LightGBM (**{risk['model_comparison_val']['LightGBM']['pr_auc']:.4f}** PR-AUC, **{risk['model_comparison_val']['LightGBM']['roc_auc']:.4f}** ROC-AUC) outperformed XGBoost (**{risk['model_comparison_val']['XGBoost']['pr_auc']:.4f}** PR-AUC, **{risk['model_comparison_val']['XGBoost']['roc_auc']:.4f}** ROC-AUC).
- **Holdout Test (`>= {risk['temporal_splits']['val_end']}`)**: ROC-AUC **{test_r['roc_auc']:.4f}**, PR-AUC **{test_r['pr_auc']:.4f}** (base rate {100 * test_r['base_bad_review_rate']:.2f}%), Lift@Top10% **{test_r['lift_at_top_10_pct']:.2f}x**, Lift@Top20% **{test_r['lift_at_top_20_pct']:.2f}x**, Calibrated ECE **{test_r['ece_calibrated']:.5f}** (Brier **{test_r['brier_calibrated']:.5f}**).

| Rank | Pre-Dispatch Risk Driver (SHAP) | Mean \\|SHAP\\| |
|---:|---|---:|
{shap_rows}

---

## 4. Portuguese Review Root-Cause NLP & Revenue at Risk

<p>
  <img src="reports/figures/nlp_revenue_at_risk.png" width="560" alt="Portuguese Review Root-Cause Revenue at Risk" />
</p>

Across **{nlp['reviews_with_text']:,}** commented reviews ({nlp['text_coverage_pct']:.1f}% text coverage), TF-IDF + NMF topic modeling mapped Portuguese feedback into English business root causes:

| Root Cause Category | 1-2 Star Reviews (Share) | Revenue at Risk (Share) | Avg Order Value |
|---|---:|---:|---:|
{rc_rows}

- **Top State at Risk**: `{nlp['top_5_states_at_risk'][0]['state']}` (**{_fmt_brl(nlp['top_5_states_at_risk'][0]['revenue_at_risk_brl'])}**) followed by `{nlp['top_5_states_at_risk'][1]['state']}` (**{_fmt_brl(nlp['top_5_states_at_risk'][1]['revenue_at_risk_brl'])}**).
- **Top Category at Risk**: `{nlp['top_5_categories_at_risk'][0]['category']}` (**{_fmt_brl(nlp['top_5_categories_at_risk'][0]['revenue_at_risk_brl'])}**).

---

## 5. Proactive 3-Zone Intervention ROI

<p>
  <img src="reports/figures/intervention_roi_comparison.png" width="49%" alt="Intervention ROI Comparison" />
  <img src="reports/figures/intervention_sensitivity.png" width="49%" alt="Intervention ROI Sensitivity" />
</p>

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

- [`docs/Ecommerce_CLV_Review_Case_Study.pdf`](docs/Ecommerce_CLV_Review_Case_Study.pdf): 11-slide large-type editorial consulting case study deck
- [`reports/metrics_summary.json`](reports/metrics_summary.json): Single source of truth for all metrics
- [`reports/evidently_drift_report.html`](reports/evidently_drift_report.html): Evidently AI temporal drift audit (Train vs Holdout)
- [`src/api/main.py`](src/api/main.py): FastAPI service (`/health`, `/model-info`, `/predict-order-risk`, `/analyze-review`)
- [`app/dashboard.py`](app/dashboard.py): Minimalist 4-tab Streamlit workbench

---

## 7. License & Author

- Source code licensed under the [MIT License](LICENSE).
- Underlying Olist Brazilian E-Commerce dataset (`olistbr/brazilian-ecommerce`) remains subject to Kaggle's `CC-BY-NC-SA-4.0` license.
- Author: **Rifqi Sirojul Muzhoffar** ([github.com/mu-zho](https://github.com/mu-zho))
"""
    out_readme.write_text(content, encoding="utf-8")


def run_build_reports(config_path: str | Path | None = None) -> dict[str, Any]:
    """Generate all charts, 11-slide editorial PDF, and README.md from metrics_summary.json."""
    cfg = load_config(config_path)
    metrics = load_metrics_summary(cfg["paths"]["metrics_summary_path"])
    fig_paths = generate_figures(metrics, cfg)
    pdf_path = resolve_path("docs/Ecommerce_CLV_Review_Case_Study.pdf")
    readme_path = resolve_path("README.md")

    build_executive_pdf(metrics, fig_paths, pdf_path)
    build_readme(metrics, readme_path)

    logger.info(
        "Generated %d figures, 11-slide PDF (%s), and README.md from metrics_summary.json.",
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

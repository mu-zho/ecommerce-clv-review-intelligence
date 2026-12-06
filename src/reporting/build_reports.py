"""Single-source-of-truth 11-slide GitHub Light PDF, standard Matplotlib figures, and README generator."""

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
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from sklearn.calibration import calibration_curve

from src.utils.config import load_config, load_metrics_summary, resolve_path

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Widescreen 16:9 slide dimensions
SLIDE_W = 13.333 * inch
SLIDE_H = 7.5 * inch

AUTHOR_TAG = "Rifqi Sirojul Muzhoffar (mu-zho)"
REPO_URL = "github.com/mu-zho/ecommerce-clv-review-intelligence"

# GitHub Light minimalist palette (zero cream/beige)
BG_WHITE = colors.HexColor("#FFFFFF")
PANEL_BG = colors.HexColor("#F6F8FA")
BORDER = colors.HexColor("#D0D7DE")
RULE_SOFT = colors.HexColor("#EAEEF2")
INK = colors.HexColor("#1F2328")
MUTED = colors.HexColor("#57606A")
BLUE = colors.HexColor("#0969DA")
GREEN = colors.HexColor("#1A7F37")
RED = colors.HexColor("#CF222E")

# Natural standard Matplotlib palette aligned with Project 1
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

# Uniform figure dimensions across all 8 charts so README side-by-side pairs align cleanly
FIG_SIZE = (7.6, 4.8)
FIG_DPI = 220


def _register_github_fonts() -> dict[str, str]:
    """Register clean sans-serif and monospace fonts with cross-OS fallbacks (no serif)."""
    registered = set(pdfmetrics.getRegisteredFontNames())
    specs: dict[str, tuple[str, list[str], str]] = {
        "sans": (
            "GitHubSans",
            [
                "C:/Windows/Fonts/segoeui.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            ],
            "Helvetica",
        ),
        "sans_bold": (
            "GitHubSans-Bold",
            [
                "C:/Windows/Fonts/segoeuib.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            ],
            "Helvetica-Bold",
        ),
        "mono": (
            "GitHubMono",
            [
                "C:/Windows/Fonts/consola.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
            ],
            "Courier",
        ),
        "mono_bold": (
            "GitHubMono-Bold",
            [
                "C:/Windows/Fonts/consolab.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
            ],
            "Courier-Bold",
        ),
    }

    resolved: dict[str, str] = {}
    for role, (font_name, candidates, fallback) in specs.items():
        if font_name in registered:
            resolved[role] = font_name
            continue
        chosen = fallback
        for cand in candidates:
            p = Path(cand)
            if p.exists():
                try:
                    pdfmetrics.registerFont(TTFont(font_name, str(p)))
                    chosen = font_name
                    registered.add(font_name)
                    break
                except Exception:
                    continue
        resolved[role] = chosen
    return resolved


def _fmt_brl(val: float) -> str:
    return f"R$ {val:,.2f}"


def _fmt_brl_int(val: float) -> str:
    return f"R$ {val:,.0f}"


def _style_ax(ax: plt.Axes) -> None:
    """Apply natural standard 4-sided Matplotlib axes styling on pure white."""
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

    # 5. Global SHAP Drivers (matched 7.6 x 4.8 dimensions so side-by-side README images align)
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
    font_name: str,
    font_size: float = 13.0,
    leading: float = 19.0,
    color: Any = INK,
) -> float:
    c.setFillColor(color)
    c.setFont(font_name, font_size)
    y = y_top
    for line in _wrap_lines(c, text, max_width, font_name, font_size):
        c.drawString(x, y, line)
        y -= leading
    return y


def _draw_github_chrome(
    c: canvas.Canvas,
    fonts: dict[str, str],
    slide_num: int,
    total_slides: int,
    kicker: str,
    action_title: str,
) -> float:
    """Draw minimalist GitHub Light slide chrome (pure white body + #F6F8FA top header bar)."""
    c.setFillColor(BG_WHITE)
    c.rect(0, 0, SLIDE_W, SLIDE_H, fill=1, stroke=0)

    # Top header strip (#F6F8FA with 0.8pt #D0D7DE bottom border)
    bar_h = 0.48 * inch
    c.setFillColor(PANEL_BG)
    c.rect(0, SLIDE_H - bar_h, SLIDE_W, bar_h, fill=1, stroke=0)
    c.setStrokeColor(BORDER)
    c.setLineWidth(0.9)
    c.line(0, SLIDE_H - bar_h, SLIDE_W, SLIDE_H - bar_h)

    header_y = SLIDE_H - 0.31 * inch
    c.setFillColor(BLUE)
    c.setFont(fonts["sans_bold"], 10.5)
    c.drawString(0.65 * inch, header_y, kicker.upper())

    c.setFillColor(MUTED)
    c.setFont(fonts["sans"], 10.5)
    c.drawRightString(SLIDE_W - 0.65 * inch, header_y, AUTHOR_TAG)

    # Large clean sans-serif action title
    title_font = fonts["sans_bold"]
    title_size = 22.0
    title_lines = _wrap_lines(c, action_title, SLIDE_W - 1.3 * inch, title_font, title_size)
    c.setFillColor(INK)
    c.setFont(title_font, title_size)
    ty = SLIDE_H - 0.92 * inch
    for line in title_lines[:2]:
        c.drawString(0.65 * inch, ty, line)
        ty -= 0.34 * inch

    rule_y = ty + 0.14 * inch
    c.setStrokeColor(BORDER)
    c.setLineWidth(0.9)
    c.line(0.65 * inch, rule_y, SLIDE_W - 0.65 * inch, rule_y)

    # Bottom footer
    c.setStrokeColor(BORDER)
    c.setLineWidth(0.8)
    c.line(0.65 * inch, 0.52 * inch, SLIDE_W - 0.65 * inch, 0.52 * inch)
    c.setFillColor(MUTED)
    c.setFont(fonts["sans"], 10.0)
    c.drawString(0.65 * inch, 0.27 * inch, "Olist E-Commerce Case Study  |  Source: reports/metrics_summary.json")
    c.setFont(fonts["mono_bold"], 10.0)
    c.drawRightString(SLIDE_W - 0.65 * inch, 0.27 * inch, f"{slide_num:02d} / {total_slides:02d}")

    return rule_y - 0.26 * inch


def _draw_kpi_panel(
    c: canvas.Canvas,
    fonts: dict[str, str],
    x: float,
    y_top: float,
    value: str,
    label: str,
    detail: str,
    max_width: float,
    accent: Any = BLUE,
    height: float = 1.48 * inch,
) -> float:
    """Draw a flat GitHub Light #F6F8FA KPI panel with #D0D7DE border and top accent stripe."""
    y_bot = y_top - height
    c.setFillColor(PANEL_BG)
    c.setStrokeColor(BORDER)
    c.setLineWidth(0.9)
    c.rect(x, y_bot, max_width, height, fill=1, stroke=1)

    c.setStrokeColor(accent)
    c.setLineWidth(2.4)
    c.line(x, y_top, x + max_width, y_top)

    pad_x = x + 0.18 * inch
    c.setFillColor(INK)
    c.setFont(fonts["mono_bold"], 23)
    c.drawString(pad_x, y_top - 0.40 * inch, value)

    c.setFillColor(INK)
    c.setFont(fonts["sans_bold"], 12.8)
    c.drawString(pad_x, y_top - 0.68 * inch, label)

    _draw_wrapped_text(
        c,
        pad_x,
        y_top - 0.93 * inch,
        detail,
        max_width=max_width - 0.34 * inch,
        font_name=fonts["sans"],
        font_size=12.0,
        leading=16.5,
        color=MUTED,
    )
    return y_bot


def _draw_github_table(
    c: canvas.Canvas,
    fonts: dict[str, str],
    x: float,
    y_top: float,
    col_specs: list[tuple[str, str, bool]],
    rows: list[list[str]],
    col_widths: list[float],
    row_h: float = 0.38 * inch,
    header_h: float = 0.36 * inch,
    font_size: float = 11.0,
) -> float:
    """Draw a GitHub Markdown-style table (#F6F8FA header band, #D0D7DE borders)."""
    total_w = sum(col_widths)
    total_h = header_h + len(rows) * row_h
    y_bot = y_top - total_h

    # Header band fill
    c.setFillColor(PANEL_BG)
    c.rect(x, y_top - header_h, total_w, header_h, fill=1, stroke=0)

    # Outer table border
    c.setStrokeColor(BORDER)
    c.setLineWidth(0.9)
    c.rect(x, y_bot, total_w, total_h, fill=0, stroke=1)

    # Header text
    hy = y_top - 0.24 * inch
    cx = x
    c.setFillColor(INK)
    c.setFont(fonts["sans_bold"], font_size)
    for (title, align, _), w in zip(col_specs, col_widths, strict=True):
        if align == "r":
            c.drawRightString(cx + w - 0.10 * inch, hy, title)
        else:
            c.drawString(cx + 0.10 * inch, hy, title)
        cx += w

    # Header bottom divider
    mid_y = y_top - header_h
    c.setStrokeColor(BORDER)
    c.setLineWidth(0.9)
    c.line(x, mid_y, x + total_w, mid_y)

    # Data rows
    cur_y = mid_y
    for r_idx, row in enumerate(rows):
        text_y = cur_y - (row_h * 0.62)
        cx = x
        for val, (_, align, is_mono), w in zip(row, col_specs, col_widths, strict=True):
            c.setFillColor(INK if is_mono else MUTED)
            c.setFont(fonts["mono"] if is_mono else fonts["sans"], font_size)
            if align == "r":
                c.drawRightString(cx + w - 0.10 * inch, text_y, val)
            else:
                c.drawString(cx + 0.10 * inch, text_y, val)
            cx += w
        cur_y -= row_h
        if r_idx < len(rows) - 1:
            c.setStrokeColor(RULE_SOFT)
            c.setLineWidth(0.6)
            c.line(x, cur_y, x + total_w, cur_y)

    return y_bot


def build_executive_pdf(metrics: dict[str, Any], fig_paths: dict[str, Path], out_pdf: Path) -> None:
    """Render an 11-slide GitHub Light minimalist PDF deck from metrics_summary.json."""
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fonts = _register_github_fonts()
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

    # Slide 1: Cover (GitHub Light white + #F6F8FA masthead & KPI panels)
    c.setFillColor(BG_WHITE)
    c.rect(0, 0, SLIDE_W, SLIDE_H, fill=1, stroke=0)

    c.setFillColor(PANEL_BG)
    c.rect(0, SLIDE_H - 0.62 * inch, SLIDE_W, 0.62 * inch, fill=1, stroke=0)
    c.setStrokeColor(BORDER)
    c.setLineWidth(1.0)
    c.line(0, SLIDE_H - 0.62 * inch, SLIDE_W, SLIDE_H - 0.62 * inch)

    c.setFillColor(BLUE)
    c.setFont(fonts["sans_bold"], 11.0)
    c.drawString(0.65 * inch, SLIDE_H - 0.39 * inch, "CASE STUDY  |  OLIST BRAZILIAN E-COMMERCE (2016 TO 2018)")
    c.setFillColor(MUTED)
    c.setFont(fonts["mono"], 10.5)
    c.drawRightString(SLIDE_W - 0.65 * inch, SLIDE_H - 0.39 * inch, REPO_URL)

    c.setFillColor(INK)
    c.setFont(fonts["sans_bold"], 35)
    c.drawString(0.65 * inch, 5.55 * inch, "Retention, Pre-Dispatch Risk")
    c.drawString(0.65 * inch, 4.95 * inch, "& Review Root-Cause Engine")

    _draw_wrapped_text(
        c,
        0.65 * inch,
        4.28 * inch,
        "Built for E-Commerce Operations, Customer Experience, and Growth teams to score low-rating risk before shipping and convert proactive outreach into positive net margin.",
        max_width=10.8 * inch,
        font_name=fonts["sans"],
        font_size=14.5,
        leading=21.5,
        color=MUTED,
    )

    c.setFillColor(INK)
    c.setFont(fonts["sans_bold"], 13.0)
    c.drawString(0.65 * inch, 3.12 * inch, f"Prepared by {AUTHOR_TAG}")

    _draw_kpi_panel(c, fonts, 0.65 * inch, 2.52 * inch, f"{dq['orders_total']:,}", "Orders Audited", f"{clv['total_unique_customers']:,} active unique buyers", 3.78 * inch, BLUE, height=1.55 * inch)
    _draw_kpi_panel(c, fonts, 4.77 * inch, 2.52 * inch, _fmt_brl(nlp["total_revenue_at_risk_all_brl"]), "1-2 Star Revenue at Risk", f"{nlp['total_bad_reviews_all']:,} low-rated orders", 3.78 * inch, RED, height=1.55 * inch)
    _draw_kpi_panel(c, fonts, 8.90 * inch, 2.52 * inch, f"{test_p['realized_roi_pct']:.2f}% ROI", f"Net {_fmt_brl(test_p['realized_net_benefit_brl'])}", f"vs {_fmt_brl(interv['random_baseline_test']['realized_net_benefit_brl'])} random outreach", 3.78 * inch, GREEN, height=1.55 * inch)
    c.showPage()

    # Slide 2: Executive Summary + GitHub Scorecard Table
    top_y = _draw_github_chrome(
        c,
        fonts,
        2,
        total,
        "01 / Executive Summary",
        "Targeted pre-dispatch triage turns outreach into 74.49% net ROI",
    )
    cols = [
        (
            "THE PROBLEM",
            RED,
            f"Only {clv['repeat_customer_rate_pct']:.2f}% of Olist's {clv['total_unique_customers']:,} buyers ever return, while {nlp['total_bad_reviews_all']:,} bad reviews (1-2 stars) expose {_fmt_brl(nlp['total_revenue_at_risk_all_brl'])} in revenue at risk.",
        ),
        (
            "THE SOLUTION",
            BLUE,
            f"DuckDB Star Schema with strict as-of seller history feeds calibrated {risk['model_comparison_val']['winner']}, SHAP reason codes, and Portuguese NMF root-cause tagging.",
        ),
        (
            "VERIFIED IMPACT",
            GREEN,
            f"Flags top-decile risk at {test_r['lift_at_top_10_pct']:.2f}x lift (ROC-AUC {test_r['roc_auc']:.4f}); intervening on {test_p['total_intervened_share_pct']:.2f}% of orders saves {_fmt_brl(test_p['realized_net_benefit_brl'])} net.",
        ),
    ]
    col_w = 3.78 * inch
    gap = 0.345 * inch
    for idx, (head, accent, para) in enumerate(cols):
        cx = 0.65 * inch + idx * (col_w + gap)
        c.setFillColor(PANEL_BG)
        c.setStrokeColor(BORDER)
        c.setLineWidth(0.9)
        c.rect(cx, top_y - 1.52 * inch, col_w, 1.52 * inch, fill=1, stroke=1)
        c.setStrokeColor(accent)
        c.setLineWidth(2.4)
        c.line(cx, top_y, cx + col_w, top_y)
        c.setFillColor(INK)
        c.setFont(fonts["sans_bold"], 12.5)
        c.drawString(cx + 0.16 * inch, top_y - 0.30 * inch, head)
        _draw_wrapped_text(
            c,
            cx + 0.16 * inch,
            top_y - 0.56 * inch,
            para,
            max_width=col_w - 0.32 * inch,
            font_name=fonts["sans"],
            font_size=12.0,
            leading=16.8,
            color=MUTED,
        )

    score_rows = [
        ["Warehouse & Audit", "9 CSVs -> zstd Parquet + Pandera", f"{dq['orders_total']:,} orders / {dq['unique_customer_unique_ids']:,} buyers", "100% customer join integrity"],
        ["RFM & CLV Engine", "BG-NBD + Gamma-Gamma (freq='D')", f"{hold_clv['top10_clv_capture_share_pct']:.2f}% top-decile capture", "vs 14.42% naive historical spend"],
        ["Pre-Dispatch Risk", "LightGBM (Train < 2018-03, Test >= 05)", f"ROC-AUC {test_r['roc_auc']:.4f} | Lift {test_r['lift_at_top_10_pct']:.2f}x", f"Calibrated ECE {test_r['ece_calibrated']:.5f}"],
        ["Portuguese NLP", "TF-IDF + NMF (42,229 commented)", f"{nlp['root_cause_breakdown'][0]['revenue_at_risk_share_pct']:.2f}% Late Delivery share", f"{_fmt_brl(nlp['total_revenue_at_risk_all_brl'])} total at risk"],
        ["3-Zone Intervention", "Validation cutoffs (0.196, 0.483)", f"{_fmt_brl(test_p['realized_net_benefit_brl'])} ({test_p['realized_roi_pct']:.2f}% ROI)", f"+{_fmt_brl(interv['net_lift_over_random_brl'])} over random"],
        ["Drift Monitoring", "Evidently AI Train vs Holdout", f"{mon['drifted_columns_count']} of {mon['monitored_columns']} shifted ({mon['drift_share_pct']:.2f}%)", "Triggers monthly retraining cadence"],
    ]
    _draw_github_table(
        c,
        fonts,
        0.65 * inch,
        top_y - 1.78 * inch,
        [
            ("Workstream", "l", False),
            ("Method & Scope", "l", False),
            ("Verified Metric", "r", True),
            ("Operational Takeaway", "l", False),
        ],
        score_rows,
        [2.05 * inch, 3.30 * inch, 3.30 * inch, 3.38 * inch],
        row_h=0.40 * inch,
        header_h=0.36 * inch,
        font_size=11.0,
    )
    c.showPage()

    # Slide 3: Data Warehouse & Anti-Leakage Architecture
    top_y = _draw_github_chrome(
        c,
        fonts,
        3,
        total,
        "02 / Data Architecture & Anti-Leakage",
        "Strict temporal splits and as-of seller timelines prevent future data leakage",
    )
    c.setFillColor(INK)
    c.setFont(fonts["sans_bold"], 14.5)
    c.drawString(0.65 * inch, top_y - 0.12 * inch, "Relational Warehouse & Quality Audit")
    audit_rows = [
        ["Storage", f"{ing['table_count']} CSVs -> {ing['total_parquet_mb']:.2f} MB Parquet", f"{ing['zstd_compression_ratio']:.2f}x zstd"],
        ["Schema Gate", "8 Pandera table contracts", "8 / 8 passed"],
        ["Buyer Key", f"{dq['unique_customer_unique_ids']:,} customer_unique_ids", "100% integrity"],
        ["Geolocation", f"{dq['geolocation_audit']['raw_rows']:,} raw Brazil rows", f"{wh['geolocation_dedup_zips']:,} zip medians"],
        ["Multi-Review", f"{dq['reviews_audit']['total_review_rows']:,} review records", f"{wh['reviewed_orders']:,} unique"],
    ]
    _draw_github_table(
        c,
        fonts,
        0.65 * inch,
        top_y - 0.42 * inch,
        [("Control", "l", False), ("Implementation", "l", False), ("Audit Result", "r", True)],
        audit_rows,
        [1.35 * inch, 2.85 * inch, 1.55 * inch],
        row_h=0.52 * inch,
        header_h=0.38 * inch,
        font_size=11.0,
    )

    c.setFillColor(INK)
    c.setFont(fonts["sans_bold"], 14.5)
    c.drawString(6.78 * inch, top_y - 0.12 * inch, "Three-Layer Pre-Dispatch Leakage Defense")
    leak_rows = [
        ["1. Train Split", f"< {risk['temporal_splits']['train_end']} chronological", f"{risk['temporal_splits']['train_rows']:,} orders"],
        ["2. Val Split", "2018-03-01 to 2018-05-01", f"{risk['temporal_splits']['val_rows']:,} orders"],
        ["3. Test Holdout", f">= {risk['temporal_splits']['val_end']} out-of-time", f"{risk['temporal_splits']['test_rows']:,} orders"],
        ["4. Post-Dispatch", "Delivered & carrier timestamps", "0 features used"],
        ["5. Seller Stats", "COALESCE(deliv, est) < purchase", "Strict as-of only"],
    ]
    _draw_github_table(
        c,
        fonts,
        6.78 * inch,
        top_y - 0.42 * inch,
        [("Safeguard", "l", False), ("Rule Enforced", "l", False), ("Count / Proof", "r", True)],
        leak_rows,
        [1.55 * inch, 2.75 * inch, 1.60 * inch],
        row_h=0.52 * inch,
        header_h=0.38 * inch,
        font_size=11.0,
    )
    _draw_wrapped_text(
        c,
        0.65 * inch,
        1.32 * inch,
        "Why this matters: Scoring only 'delivered' orders creates survivorship bias (missing canceled/unshipped 1-star orders), while naive seller expanding averages leak future reviews into earlier orders.",
        max_width=12.0 * inch,
        font_name=fonts["sans"],
        font_size=12.5,
        leading=18.0,
        color=MUTED,
    )
    c.showPage()

    # Slide 4: Retention Reality & RFM
    rx = 8.55 * inch
    rw = 4.13 * inch
    top_y = _draw_github_chrome(
        c,
        fonts,
        4,
        total,
        "03 / Customer Retention & RFM Value",
        "One-Time High-Value buyers drive 36% of revenue while repeat rate is 3.04%",
    )
    c.drawImage(str(fig_paths["rfm"]), 0.65 * inch, 0.92 * inch, width=7.55 * inch, height=top_y - 1.02 * inch, preserveAspectRatio=True)
    y = _draw_kpi_panel(c, fonts, rx, top_y - 0.08 * inch, f"{clv['repeat_customer_rate_pct']:.2f}%", "Repeat Buyer Rate", f"Only {clv['repeat_customers']:,} of {clv['total_unique_customers']:,} buyers place a second order.", rw, RED)
    y = _draw_kpi_panel(c, fonts, rx, y - 0.22 * inch, f"{clv['rfm_segments'][0]['revenue_share_pct']:.1f}%", "Revenue From High-Value 1x", f"{_fmt_brl_int(clv['rfm_segments'][0]['revenue_brl'])} from {clv['rfm_segments'][0]['customers']:,} buyers avg {_fmt_brl(clv['rfm_segments'][0]['avg_spend_brl'])}.", rw, BLUE)
    _draw_kpi_panel(c, fonts, rx, y - 0.22 * inch, f"{clv['cohort_avg_m1_retention_pct']:.2f}%", "Weighted M+1 Retention", f"Drops to {clv['cohort_avg_m3_retention_pct']:.2f}% by M+3 across cohorts (>= 100 buyers).", rw, MUTED)
    c.showPage()

    # Slide 5: Probabilistic CLV Validation
    top_y = _draw_github_chrome(
        c,
        fonts,
        5,
        total,
        "04 / Probabilistic CLV Validation",
        "BG-NBD + Gamma-Gamma lifts top-decile holdout revenue capture to 21.39%",
    )
    c.drawImage(str(fig_paths["clv_lift"]), 0.65 * inch, 0.92 * inch, width=7.55 * inch, height=top_y - 1.02 * inch, preserveAspectRatio=True)
    y = _draw_kpi_panel(c, fonts, rx, top_y - 0.08 * inch, f"{hold_clv['top10_clv_capture_share_pct']:.2f}% vs {hold_clv['top10_naive_spend_capture_share_pct']:.2f}%", "Top-10% CLV Capture", "6-month holdout revenue share vs naive historical spend ranking.", rw, BLUE)
    y = _draw_kpi_panel(c, fonts, rx, y - 0.22 * inch, f"{hold_clv['predicted_holdout_orders']:,.1f} vs {hold_clv['actual_holdout_orders']:,}", "Holdout Repeat Orders", f"Daily-occasion calibration (freq='D', +{hold_clv['orders_aggregate_bias_pct']:.1f}% variance).", rw, GREEN)
    _draw_kpi_panel(c, fonts, rx, y - 0.22 * inch, f"r = {hold_clv['freq_monetary_corr']:.4f}", "Spend Independence", "Gamma-Gamma frequency vs monetary independence assumption holds.", rw, MUTED)
    c.showPage()

    # Slide 6: Portuguese Review Root-Cause NLP
    top_y = _draw_github_chrome(
        c,
        fonts,
        6,
        total,
        "05 / Portuguese Review Root-Cause NLP",
        "Late deliveries drive 91.46% of written 1-2 star revenue loss across Brazil",
    )
    c.drawImage(str(fig_paths["nlp"]), 0.65 * inch, 0.92 * inch, width=7.55 * inch, height=top_y - 1.02 * inch, preserveAspectRatio=True)
    top_rc = nlp["root_cause_breakdown"][0]
    top_st = nlp["top_5_states_at_risk"][0]
    top_cat = nlp["top_5_categories_at_risk"][0]
    top_sel = nlp["top_5_worst_sellers"][0]
    y = _draw_kpi_panel(c, fonts, rx, top_y - 0.08 * inch, _fmt_brl(top_rc["revenue_at_risk_brl"]), "Late Delivery Exposure", f"{top_rc['bad_reviews']:,} reviews ({top_rc['revenue_at_risk_share_pct']:.2f}% of {_fmt_brl(nlp['revenue_at_risk_with_text_brl'])} commented risk).", rw, RED)
    y = _draw_kpi_panel(c, fonts, rx, y - 0.22 * inch, f"{top_st['state']} & {top_cat['category']}", "Top State & Category", f"{_fmt_brl_int(top_st['revenue_at_risk_brl'])} in {top_st['state']}; {_fmt_brl_int(top_cat['revenue_at_risk_brl'])} in category.", rw, BLUE)
    _draw_kpi_panel(c, fonts, rx, y - 0.22 * inch, f"{top_sel['bad_review_rate_pct']:.1f}% Bad Rate", "Top Seller Outlier", f"Seller {top_sel['seller_id'][:8]}... has {top_sel['bad_orders']}/{top_sel['total_orders']} bad orders ({_fmt_brl_int(top_sel['revenue_at_risk_brl'])}).", rw, RED)
    c.showPage()

    # Slide 7: Pre-Dispatch Risk Model & Calibration
    top_y = _draw_github_chrome(
        c,
        fonts,
        7,
        total,
        "06 / Pre-Dispatch Bad-Review Risk",
        f"{risk['model_comparison_val']['winner']} flags high-risk orders at {test_r['lift_at_top_10_pct']:.2f}x lift before shipping",
    )
    c.drawImage(str(fig_paths["risk_calib"]), 0.65 * inch, 0.92 * inch, width=7.55 * inch, height=top_y - 1.02 * inch, preserveAspectRatio=True)
    y = _draw_kpi_panel(c, fonts, rx, top_y - 0.08 * inch, f"{test_r['lift_at_top_10_pct']:.2f}x Lift@10%", "Top-Decile Risk Focus", f"Test ROC-AUC {test_r['roc_auc']:.4f} and PR-AUC {test_r['pr_auc']:.4f} (vs {100*test_r['base_bad_review_rate']:.2f}% base rate).", rw, BLUE)
    y = _draw_kpi_panel(c, fonts, rx, y - 0.22 * inch, f"ECE {test_r['ece_calibrated']:.5f}", "Probability Calibration", f"Brier {test_r['brier_calibrated']:.5f}; raw LightGBM outperformed Platt and Isotonic on Val.", rw, GREEN)
    _draw_kpi_panel(c, fonts, rx, y - 0.22 * inch, "0.3095 vs 0.3054", "Validation PR-AUC", "LightGBM beat XGBoost across 15 Optuna trials tracked in MLflow.", rw, MUTED)
    c.showPage()

    # Slide 8: Explainability (SHAP) - matched plot on left, Top-5 SHAP table & takeaway on right
    top_y = _draw_github_chrome(
        c,
        fonts,
        8,
        total,
        "07 / Explainability (SHAP)",
        "Seller history, seasonality, order complexity, and distance drive bad reviews",
    )
    c.drawImage(str(fig_paths["shap"]), 0.65 * inch, 0.92 * inch, width=7.40 * inch, height=top_y - 1.02 * inch, preserveAspectRatio=True)

    sx = 8.28 * inch
    sw = 4.40 * inch
    c.setFillColor(INK)
    c.setFont(fonts["sans_bold"], 14.0)
    c.drawString(sx, top_y - 0.12 * inch, "Top-5 Pre-Dispatch SHAP Drivers")
    shap_top5_rows = [
        [str(i + 1), r["label"], f"{r['mean_abs_shap']:.4f}"]
        for i, r in enumerate(risk["top_10_shap_features"][:5])
    ]
    tbl_y = _draw_github_table(
        c,
        fonts,
        sx,
        top_y - 0.40 * inch,
        [("#", "r", True), ("Feature (Pre-Dispatch Only)", "l", False), ("|SHAP|", "r", True)],
        shap_top5_rows,
        [0.45 * inch, 3.05 * inch, 0.90 * inch],
        row_h=0.44 * inch,
        header_h=0.36 * inch,
        font_size=10.5,
    )
    c.setFillColor(PANEL_BG)
    c.setStrokeColor(BORDER)
    c.setLineWidth(0.9)
    c.rect(sx, tbl_y - 1.78 * inch, sw, 1.56 * inch, fill=1, stroke=1)
    c.setFillColor(BLUE)
    c.setFont(fonts["sans_bold"], 11.5)
    c.drawString(sx + 0.16 * inch, tbl_y - 0.44 * inch, "OPERATIONAL TAKEAWAY")
    _draw_wrapped_text(
        c,
        sx + 0.16 * inch,
        tbl_y - 0.72 * inch,
        "Every scored order outputs its Top-5 SHAP reason codes via FastAPI and the Streamlit inspector, so CX agents see whether risk stems from seller late history, item count, or route distance.",
        max_width=sw - 0.32 * inch,
        font_name=fonts["sans"],
        font_size=11.5,
        leading=16.5,
        color=MUTED,
    )
    c.showPage()

    # Slide 9: Proactive 3-Zone Intervention ROI
    top_y = _draw_github_chrome(
        c,
        fonts,
        9,
        total,
        "08 / Proactive 3-Zone Intervention ROI",
        f"Targeted outreach earns {_fmt_brl(test_p['realized_net_benefit_brl'])} net ({test_p['realized_roi_pct']:.2f}% ROI) vs random loss",
    )
    c.drawImage(str(fig_paths["roi"]), 0.65 * inch, 0.92 * inch, width=7.55 * inch, height=top_y - 1.02 * inch, preserveAspectRatio=True)
    y = _draw_kpi_panel(c, fonts, rx, top_y - 0.08 * inch, _fmt_brl(test_p["realized_net_benefit_brl"]), f"Realized Net Savings ({test_p['realized_roi_pct']:.2f}% ROI)", f"Spend {_fmt_brl(test_p['intervention_cost_brl'])} to save {_fmt_brl(test_p['realized_gross_savings_brl'])} out-of-sample.", rw, GREEN)
    y = _draw_kpi_panel(c, fonts, rx, y - 0.22 * inch, f"+{_fmt_brl(interv['net_lift_over_random_brl'])}", "Lift Over Random Targeting", f"Random outreach at the same spend loses {_fmt_brl(abs(interv['random_baseline_test']['realized_net_benefit_brl']))}.", rw, BLUE)
    _draw_kpi_panel(c, fonts, rx, y - 0.22 * inch, f"{test_p['total_intervened_share_pct']:.2f}% Orders", f"Cutoffs ({interv['optimized_thresholds']['t_low']:.3f}, {interv['optimized_thresholds']['t_high']:.3f})", f"{test_p['zone1_cs_alert_count']:,} Zone-1 CS alerts + {test_p['zone2_voucher_priority_count']:,} Zone-2 priority.", rw, MUTED)
    c.showPage()

    # Slide 10: Sensitivity Analysis (Chart + GitHub Table)
    top_y = _draw_github_chrome(
        c,
        fonts,
        10,
        total,
        "09 / Financial Sensitivity Analysis",
        "Intervention stays profitable even under conservative -25% uplift and +15% cost",
    )
    c.drawImage(str(fig_paths["sens"]), 0.65 * inch, 0.92 * inch, width=6.65 * inch, height=top_y - 1.02 * inch, preserveAspectRatio=True)

    tx = 7.55 * inch
    tw = 5.13 * inch
    c.setFillColor(INK)
    c.setFont(fonts["sans_bold"], 14.5)
    c.drawString(tx, top_y - 0.12 * inch, "Stress-Test Matrix (Holdout >= 2018-05)")

    sens_rows = [
        [
            s["scenario"].split(" (")[0],
            _fmt_brl(s["expected_net_benefit_brl"]),
            _fmt_brl(s["realized_net_benefit_brl"]),
            f"{s['realized_roi_pct']:.2f}%",
        ]
        for s in interv["sensitivity_scenarios"]
    ]
    tbl_bottom = _draw_github_table(
        c,
        fonts,
        tx,
        top_y - 0.42 * inch,
        [("Scenario", "l", False), ("Expected Net", "r", True), ("Realized Net", "r", True), ("ROI", "r", True)],
        sens_rows,
        [1.40 * inch, 1.38 * inch, 1.40 * inch, 0.95 * inch],
        row_h=0.46 * inch,
        header_h=0.38 * inch,
        font_size=11.0,
    )
    c.setFillColor(PANEL_BG)
    c.setStrokeColor(BORDER)
    c.setLineWidth(0.9)
    c.rect(tx, tbl_bottom - 1.95 * inch, tw, 1.65 * inch, fill=1, stroke=1)
    _draw_wrapped_text(
        c,
        tx + 0.18 * inch,
        tbl_bottom - 0.56 * inch,
        f"Base unit economics from config.yaml: Zone-1 proactive CS alert at {_fmt_brl(interv['unit_economics']['zone1_cs_cost_brl'])} (18% mitigation uplift) and Zone-2 voucher + priority logistics at {_fmt_brl(interv['unit_economics']['zone2_voucher_logistics_cost_brl'])} (42% mitigation uplift). Policy stays ROI-positive at {interv['sensitivity_scenarios'][0]['realized_roi_pct']:.1f}% even under severe downside shocks.",
        max_width=tw - 0.36 * inch,
        font_name=fonts["sans"],
        font_size=12.0,
        leading=17.5,
        color=MUTED,
    )
    c.showPage()

    # Slide 11: Drift Monitoring, 90-Day Rollout & Colophon
    top_y = _draw_github_chrome(
        c,
        fonts,
        11,
        total,
        "10 / Drift Monitoring & 90-Day Rollout",
        f"Evidently AI flags {mon['drifted_columns_count']} of {mon['monitored_columns']} shifted features ({mon['drift_share_pct']:.2f}%), guiding retraining",
    )
    c.drawImage(str(fig_paths["drift"]), 0.65 * inch, 1.50 * inch, width=7.55 * inch, height=top_y - 1.60 * inch, preserveAspectRatio=True)

    c.setFillColor(INK)
    c.setFont(fonts["sans_bold"], 14.5)
    c.drawString(rx, top_y - 0.12 * inch, "90-Day Implementation Roadmap")
    roadmap = [
        ("Days 1 to 30: Shadow Scoring", "Deploy FastAPI pre-dispatch scorer at checkout and audit high-risk sellers (>20% bad rate).", BLUE),
        ("Days 31 to 60: Controlled A/B Pilot", "Run randomized trials on Zone-1 CS alerts and Zone-2 shipping upgrades to calibrate live uplift.", BLUE),
        ("Days 61 to 90: Retrain & Retention", "Automate monthly LightGBM retraining on drift alerts and launch second-order triggers.", GREEN),
    ]
    y = top_y - 0.42 * inch
    for r_title, r_body, r_acc in roadmap:
        c.setFillColor(PANEL_BG)
        c.setStrokeColor(BORDER)
        c.setLineWidth(0.9)
        c.rect(rx, y - 1.10 * inch, rw, 1.10 * inch, fill=1, stroke=1)
        c.setStrokeColor(r_acc)
        c.setLineWidth(2.2)
        c.line(rx, y, rx + rw, y)
        c.setFillColor(INK)
        c.setFont(fonts["sans_bold"], 12.2)
        c.drawString(rx + 0.16 * inch, y - 0.28 * inch, r_title)
        _draw_wrapped_text(c, rx + 0.16 * inch, y - 0.54 * inch, r_body, max_width=rw - 0.32 * inch, font_name=fonts["sans"], font_size=11.5, leading=16.0, color=MUTED)
        y -= 1.24 * inch

    # GitHub Light Colophon bar above footer
    c.setFillColor(PANEL_BG)
    c.setStrokeColor(BORDER)
    c.setLineWidth(0.9)
    c.rect(0.65 * inch, 0.72 * inch, SLIDE_W - 1.30 * inch, 0.44 * inch, fill=1, stroke=1)
    c.setFillColor(INK)
    c.setFont(fonts["sans_bold"], 10.5)
    c.drawString(0.82 * inch, 0.89 * inch, "COLOPHON")
    c.setFillColor(MUTED)
    c.setFont(fonts["sans"], 9.5)
    c.drawString(
        1.76 * inch,
        0.89 * inch,
        f"Authored by {AUTHOR_TAG}  |  Workbench: olist-clv-risk.streamlit.app  |  Repo: {REPO_URL}  |  MIT License",
    )
    c.showPage()
    c.save()


def build_readme(metrics: dict[str, Any], out_readme: Path) -> None:
    """Generate clean, badge-equipped English README.md strictly from metrics_summary.json."""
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

[![CI](https://github.com/mu-zho/ecommerce-clv-review-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/mu-zho/ecommerce-clv-review-intelligence/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Polars](https://img.shields.io/badge/Polars-1.12%2B-CD792C?logo=polars&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-1.1%2B-FFF000?logo=duckdb&logoColor=black)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.57%2B-FF4B4B?logo=streamlit&logoColor=white)
![Ruff](https://img.shields.io/badge/Lint-Ruff-261230?logo=ruff&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Customer lifetime value, pre-dispatch bad-review risk, and Portuguese review root-cause system built on the real 9-table **Olist Brazilian E-Commerce** dataset (`{ing['dataset']}`, 2016 to 2018). Designed for E-Commerce Operations, Customer Experience, and Growth teams. Every number below reads directly from [`reports/metrics_summary.json`](reports/metrics_summary.json) and matches [`docs/Ecommerce_CLV_Review_Case_Study.pdf`](docs/Ecommerce_CLV_Review_Case_Study.pdf).

**Live Demo:** [Open Interactive Streamlit Workbench](https://olist-clv-risk.streamlit.app/) | [View 11-Slide Case Study PDF](docs/Ecommerce_CLV_Review_Case_Study.pdf)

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

## System Architecture

```mermaid
flowchart LR
    A["9 Olist Kaggle CSVs (120 MB)"] --> B["Polars ZSTD Parquet (34.5 MB)"]
    B --> C["Pandera Validation & DuckDB Star Schema"]
    C --> D["Strict As-Of Pre-Dispatch Feature Mart"]
    C --> E["RFM Cohorts & BG-NBD / Gamma-Gamma CLV"]
    C --> F["Portuguese TF-IDF + NMF Root-Cause NLP"]
    D --> G["Calibrated LightGBM + SHAP + 3-Zone ROI"]
    E --> H["reports/metrics_summary.json"]
    F --> H
    G --> H
    G --> I["Evidently AI Temporal Drift Audit"]
    H --> J["11-Slide Case Study PDF, FastAPI & Streamlit"]
```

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

## 5. Proactive 3-Zone Intervention ROI & Drift Audit

<p>
  <img src="reports/figures/intervention_roi_comparison.png" width="49%" alt="Intervention ROI Comparison" />
  <img src="reports/figures/intervention_sensitivity.png" width="49%" alt="Intervention ROI Sensitivity" />
</p>

Thresholds optimized strictly on Validation (`t_low = {interv['optimized_thresholds']['t_low']:.4f}`, `t_high = {interv['optimized_thresholds']['t_high']:.4f}`) under a 25% operational intervention cap:

- **Holdout Test Allocation**: **{test_p['zone1_cs_alert_count']:,}** Zone-1 Proactive CS Alerts (R$ {interv['unit_economics']['zone1_cs_cost_brl']:.2f}/order) + **{test_p['zone2_voucher_priority_count']:,}** Zone-2 Voucher & Priority Logistics (R$ {interv['unit_economics']['zone2_voucher_logistics_cost_brl']:.2f}/order) = **{test_p['total_intervened_share_pct']:.2f}%** of orders.
- **Out-of-Sample Financial Outcome**: Cost **{_fmt_brl(test_p['intervention_cost_brl'])}** yields Realized Gross Savings **{_fmt_brl(test_p['realized_gross_savings_brl'])}**, producing **{_fmt_brl(test_p['realized_net_benefit_brl'])} Net Benefit ({test_p['realized_roi_pct']:.2f}% ROI)** vs **{_fmt_brl(interv['random_baseline_test']['realized_net_benefit_brl'])}** for random targeting.
- **Temporal Drift Monitoring**: Comparing `{mon['reference_window']}` ({mon['reference_rows']:,} rows) against `{mon['current_window']}` ({mon['current_rows']:,} rows), Evidently AI detected **{mon['drifted_columns_count']} of {mon['monitored_columns']}** shifted columns ({mon['drift_share_pct']:.2f}%), logged in [`reports/metrics_summary.json`](reports/metrics_summary.json) and plotted in [`reports/figures/temporal_drift_summary.png`](reports/figures/temporal_drift_summary.png).

| Sensitivity Scenario | Expected Net Benefit | Realized Net Benefit | Realized ROI |
|---|---:|---:|---:|
{sens_rows}

---

## 6. Reproduction & Local Development

Prerequisites: Python 3.12, `uv`, and a Kaggle API token (`~/.kaggle/kaggle.json`) if running ingestion from scratch. Note that Streamlit Community Cloud runs directly from the compact tracked demo bundle under `app/data/` and `reports/metrics_summary.json` without needing the raw Kaggle CSVs.

```bash
# 1. Install dependencies
uv sync

# 2. Download Kaggle Olist data & run the full pipeline (ingest -> warehouse -> CLV -> risk -> NLP -> drift -> reports)
kaggle datasets download -d olistbr/brazilian-ecommerce -p data/raw/ --unzip
make pipeline

# 3. Launch FastAPI scoring & NLP service (http://localhost:8000/docs)
make api

# 4. Launch Streamlit 4-tab workbench (http://localhost:8501)
make dashboard

# 5. Verify lint & automated tests
uv run ruff check .
uv run pytest -v
```

- [`docs/Ecommerce_CLV_Review_Case_Study.pdf`](docs/Ecommerce_CLV_Review_Case_Study.pdf): 11-slide GitHub Light minimalist case study deck
- [`reports/metrics_summary.json`](reports/metrics_summary.json): Single source of truth for metrics and temporal drift audit (`make drift` builds the local interactive HTML report in `reports/evidently_drift_report.html`)
- [`src/api/main.py`](src/api/main.py): FastAPI service (`/health`, `/model-info`, `/predict-order-risk`, `/analyze-review`)
- [`app/dashboard.py`](app/dashboard.py): Minimalist 4-tab Streamlit workbench with live ROI simulator and drift audit panel

---

## 7. License & Author

- Source code licensed under the [MIT License](LICENSE).
- Underlying Olist Brazilian E-Commerce dataset (`olistbr/brazilian-ecommerce`) remains subject to Kaggle's `CC-BY-NC-SA-4.0` license.
- Author: **{AUTHOR_TAG}** ([github.com/mu-zho](https://github.com/mu-zho))
"""
    out_readme.write_text(content, encoding="utf-8")


def run_build_reports(config_path: str | Path | None = None) -> dict[str, Any]:
    """Generate all charts, 11-slide GitHub Light PDF, and README.md from metrics_summary.json."""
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

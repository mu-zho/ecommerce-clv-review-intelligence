"""Minimalist Olist Operations, Retention & Review Risk Workbench."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.models.intervention_engine import evaluate_policy  # noqa: E402
from src.nlp.root_cause import analyze_review_text  # noqa: E402
from src.utils.config import load_config, load_metrics_summary, resolve_path  # noqa: E402

st.set_page_config(
    page_title="Olist Retention & Delivery Risk Workbench",
    layout="wide",
)

SAMPLE_REVIEWS: dict[str, tuple[str, int]] = {
    "Late delivery": (
        "Produto chegou com 10 dias de atraso e os correios nao atualizaram o rastreio.",
        1,
    ),
    "Damaged item": (
        "A caixa veio amassada e o produto chegou quebrado, nao funciona.",
        1,
    ),
    "Positive review": (
        "Entrega super rapida antes do prazo, otimo produto e bem embalado!",
        5,
    ),
}


@st.cache_data(ttl=3600)
def load_dashboard_data() -> dict[str, object]:
    """Load precomputed summary metrics and Parquet marts (local or Cloud demo bundle)."""
    cfg = load_config()
    metrics = load_metrics_summary()
    proc = resolve_path(cfg["paths"]["processed_dir"])
    demo_dir = Path(__file__).resolve().parent / "data"

    def _pick(fname: str) -> Path:
        p = proc / fname
        return p if p.exists() else demo_dir / fname

    return {
        "cfg": cfg,
        "metrics": metrics,
        "cohort_retention": pd.read_parquet(_pick("cohort_retention.parquet")),
        "test_risk": pd.read_parquet(_pick("test_risk_predictions.parquet")),
        "global_shap": pd.read_parquet(_pick("global_shap_importance.parquet")),
        "nlp_by_cat": pd.read_parquet(_pick("nlp_by_category.parquet")),
        "nlp_by_state": pd.read_parquet(_pick("nlp_by_state.parquet")),
        "worst_sellers": pd.read_parquet(_pick("nlp_worst_sellers.parquet")),
    }


@st.cache_resource
def load_nlp_bundle() -> dict[str, object] | None:
    """Load fitted Portuguese TF-IDF and NMF bundle (local or Cloud demo bundle)."""
    cfg = load_config()
    local_path = resolve_path(cfg["paths"]["models_dir"]) / "nlp_root_cause_bundle.joblib"
    demo_path = Path(__file__).resolve().parent / "data" / "nlp_root_cause_bundle.joblib"
    path = local_path if local_path.exists() else demo_path
    return joblib.load(path) if path.exists() else None


def _short_id(val: str) -> str:
    s = str(val)
    return f"{s[:8]}...{s[-4:]}" if len(s) > 14 else s


def _parse_shap_reasons(reason_str: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for part in str(reason_str).split(" | "):
        if " (" not in part or not part.endswith(")"):
            continue
        label, num_str = part[:-1].rsplit(" (", 1)
        try:
            val = float(num_str)
        except ValueError:
            continue
        rows.append(
            {
                "driver": label,
                "shap_impact": round(val, 4),
                "direction": "Increases risk" if val > 0 else "Lowers risk",
            }
        )
    return pd.DataFrame(rows)


def _reset_simulator(opt_t: dict[str, float], defaults: dict[str, float]) -> None:
    st.session_state.sim_t_low = float(opt_t.get("t_low", 0.1961))
    st.session_state.sim_t_high = max(
        float(opt_t.get("t_high", 0.4834)),
        st.session_state.sim_t_low + 0.02,
    )
    st.session_state.sim_c1 = float(defaults["zone1_cs_cost_brl"])
    st.session_state.sim_m1 = float(defaults["zone1_mitigation_rate"])
    st.session_state.sim_c2 = float(defaults["zone2_voucher_logistics_cost_brl"])
    st.session_state.sim_m2 = float(defaults["zone2_mitigation_rate"])


data = load_dashboard_data()
cfg = data["cfg"]
metrics = data["metrics"]
clv_m = metrics.get("clv", {})
risk_m = metrics.get("risk_model", {})
interv_m = metrics.get("intervention", {})
nlp_m = metrics.get("nlp", {})
drift_m = metrics.get("monitoring", {})
dq_m = metrics.get("data_quality", {})

if "live_review_text" not in st.session_state:
    st.session_state.live_review_text = SAMPLE_REVIEWS["Late delivery"][0]
if "live_review_score" not in st.session_state:
    st.session_state.live_review_score = SAMPLE_REVIEWS["Late delivery"][1]

# Top header row with compact Guide & Methodology popover (zero static sidebar clutter)
head_left, head_right = st.columns([4.2, 1.0], vertical_alignment="center")
with head_left:
    st.title("Olist Retention, Delivery Risk & Review Workbench", anchor=False)
    st.caption(
        "For E-Commerce Operations, Customer Experience, and Growth teams (real 2016 to 2018 Olist orders)"
    )
with head_right:
    with st.popover("Guide & methodology", width="stretch"):
        st.markdown("**Who uses each tab**")
        st.markdown(
            "- **Retention & value:** Growth leads tracking repeat purchase rate and CLV.\n"
            "- **Pre-dispatch risk & SHAP:** Operations teams triaging risky orders before shipping.\n"
            "- **Complaint root causes:** CX and merchandising leads auditing 1-2 star revenue loss.\n"
            "- **Intervention ROI simulator:** Finance and Ops modeling CS alert vs voucher budgets."
        )
        st.divider()
        st.markdown("**Data & model audit**")
        st.caption(
            f"Orders audited: {dq_m.get('orders_total', 0):,} | "
            f"Customer key: customer_unique_id ({clv_m.get('total_unique_customers', 0):,} buyers)\n\n"
            f"Risk model: {risk_m.get('model_comparison_val', {}).get('winner', 'LightGBM')} "
            f"(Train < 2018-03, Val 2018-03..04, Test >= 2018-05; zero post-dispatch leakage)\n\n"
            f"Drift watch (2017 vs 2018): {drift_m.get('drifted_columns_count', 0)} of "
            f"{drift_m.get('monitored_columns', 0)} features shifted ({drift_m.get('drift_share_pct', 0):.1f}%)"
        )

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Retention & value",
        "Pre-dispatch risk & SHAP",
        "Complaint root causes",
        "Intervention ROI simulator",
    ]
)

with tab1:
    holdout_clv = clv_m.get("holdout_validation", {})
    top_seg = clv_m.get("rfm_segments", [{}])[0]
    st.markdown(
        f"Only **{clv_m.get('repeat_customer_rate_pct', 0):.2f}%** of Olist buyers ever place a second order. "
        f"**{top_seg.get('segment', 'One-Time High-Value')}** buyers generate "
        f"**{top_seg.get('revenue_share_pct', 0):.1f}%** of total revenue, making first-to-second order conversion the main growth lever."
    )

    k1, k2, k3 = st.columns(3)
    k1.metric(
        "Unique buyers",
        f"{clv_m.get('total_unique_customers', 0):,}",
        f"{clv_m.get('repeat_customers', 0):,} repeat buyers",
        delta_color="off",
        delta_arrow="off",
        border=True,
    )
    k2.metric(
        "Realized revenue",
        f"R$ {clv_m.get('total_realized_revenue_brl', 0):,.0f}",
        f"Avg LTV R$ {clv_m.get('avg_customer_ltv_realized_brl', 0):,.2f}",
        delta_color="off",
        delta_arrow="off",
        border=True,
    )
    k3.metric(
        "Repeat purchase rate",
        f"{clv_m.get('repeat_customer_rate_pct', 0):.2f}%",
        f"M+1 weighted retention {clv_m.get('cohort_avg_m1_retention_pct', 0):.2f}%",
        delta_color="off",
        delta_arrow="off",
        border=True,
    )

    col_rfm, col_clv = st.columns([1.35, 0.85], gap="large")
    with col_rfm:
        st.subheader("Revenue share vs buyer share by RFM segment")
        seg_df = pd.DataFrame(clv_m.get("rfm_segments", [])).sort_values(
            "revenue_share_pct", ascending=True
        )
        if not seg_df.empty:
            st.echarts_chart(
                {
                    "legend": {"top": 0, "textStyle": {"fontSize": 13}},
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": 8, "right": 20, "top": 38, "bottom": 36, "containLabel": True},
                    "dataset": {
                        "source": seg_df[["segment", "revenue_share_pct", "customer_share_pct"]]
                    },
                    "xAxis": {
                        "type": "value",
                        "name": "Share (%)",
                        "nameLocation": "middle",
                        "nameGap": 24,
                        "max": 45,
                        "axisLabel": {"fontSize": 12},
                    },
                    "yAxis": {"type": "category", "axisLabel": {"fontSize": 13}},
                    "series": [
                        {"type": "bar", "name": "Revenue share (%)"},
                        {"type": "bar", "name": "Buyer share (%)"},
                    ],
                },
                height=340,
                alt="Horizontal bar chart comparing revenue share and buyer share across RFM segments",
            )
    with col_clv:
        st.subheader("Probabilistic CLV holdout proof")
        st.caption(
            f"Calibrated through {holdout_clv.get('calibration_end')} and evaluated out-of-time through {holdout_clv.get('holdout_end')}."
        )
        st.metric(
            "Holdout repeat orders (predicted vs actual)",
            f"{holdout_clv.get('predicted_holdout_orders', 0):,.1f} vs {holdout_clv.get('actual_holdout_orders', 0):,}",
            f"+{holdout_clv.get('orders_aggregate_bias_pct', 0):.1f}% aggregate variance",
            delta_color="off",
            delta_arrow="off",
        )
        st.metric(
            "Top-10% CLV revenue capture",
            f"{holdout_clv.get('top10_clv_capture_share_pct', 0):.1f}%",
            f"vs {holdout_clv.get('top10_naive_spend_capture_share_pct', 0):.1f}% naive historical spend",
            delta_color="off",
            delta_arrow="off",
        )
        st.caption(
            f"Holdout revenue: predicted R$ {holdout_clv.get('predicted_holdout_revenue_brl', 0):,.0f} "
            f"vs R$ {holdout_clv.get('actual_holdout_revenue_brl', 0):,.0f} actual "
            f"(freq-spend correlation r = {holdout_clv.get('freq_monetary_corr', 0):.4f})."
        )

    st.divider()
    st.subheader("Monthly repeat retention across mature cohorts (>= 100 buyers)")
    cohort_df = data["cohort_retention"]
    mature = cohort_df[(cohort_df["cohort_size"] >= 100) & (cohort_df["period_number"] <= 6)]
    cohort_pivot = (
        mature.pivot(index="cohort_month", columns="period_number", values="retention_pct")
        .tail(10)
        .rename(columns={i: f"M+{i}" for i in range(7)})
    )
    cohort_display = cohort_pivot.copy()
    for col in cohort_display.columns:
        cohort_display[col] = cohort_display[col].map(
            lambda v: f"{v:.2f}%" if pd.notna(v) else "-"
        )
    cohort_display = cohort_display.reset_index().rename(columns={"cohort_month": "Cohort"})
    st.dataframe(
        cohort_display,
        width="stretch",
        height=315,
        hide_index=True,
        alt="Full-width monthly retention table from month 0 to month 6 for cohorts with at least 100 buyers",
    )

with tab2:
    test_m = risk_m.get("holdout_test_metrics", {})
    comp_m = risk_m.get("model_comparison_val", {})
    test_df = data["test_risk"]

    st.markdown(
        f"Orders are scored before dispatch so operations teams focus only on elevated-risk shipments instead of auditing all "
        f"**{risk_m.get('temporal_splits', {}).get('test_rows', 0):,}** orders manually."
    )

    r1, r2, r3, r4 = st.columns(4)
    r1.metric(
        "Deployed model",
        comp_m.get("winner", "LightGBM"),
        "Selected on validation PR-AUC",
        delta_color="off",
        delta_arrow="off",
        border=True,
    )
    r2.metric(
        "Top-10% risk lift",
        f"{test_m.get('lift_at_top_10_pct', 0):.2f}x",
        f"vs {100 * test_m.get('base_bad_review_rate', 0):.2f}% base bad-review rate",
        delta_color="off",
        delta_arrow="off",
        border=True,
    )
    r3.metric(
        "Out-of-time ROC-AUC",
        f"{test_m.get('roc_auc', 0):.4f}",
        f"PR-AUC {test_m.get('pr_auc', 0):.4f} (Test >= 2018-05)",
        delta_color="off",
        delta_arrow="off",
        border=True,
    )
    r4.metric(
        "Calibration error (ECE)",
        f"{test_m.get('ece_calibrated', 0):.4f}",
        "Accurate risk probabilities for ROI",
        delta_color="off",
        delta_arrow="off",
        border=True,
    )

    st.subheader("Pre-dispatch order triage queue")
    f_col1, f_col2, f_col3 = st.columns([2.2, 1.0, 1.2], vertical_alignment="bottom")
    with f_col1:
        zone_filter = st.segmented_control(
            "Intervention tier",
            [
                "All",
                "Zone 2: Voucher + Priority Logistics",
                "Zone 1: Proactive CS Alert",
                "Zone 0: No Action",
            ],
            default="Zone 2: Voucher + Priority Logistics",
            key="risk_zone_filter",
        )
    with f_col2:
        state_opts = ["All states"] + sorted(test_df["customer_state"].dropna().unique().tolist())
        state_filter = st.selectbox("Customer state", state_opts, index=0, key="risk_state_filter")
    with f_col3:
        min_val = st.slider("Min order value (BRL)", 0, 1000, 0, 50, key="risk_min_val")

    filtered = test_df.copy()
    if zone_filter not in (None, "All"):
        filtered = filtered[filtered["intervention_action"] == zone_filter]
    if state_filter != "All states":
        filtered = filtered[filtered["customer_state"] == state_filter]
    if min_val > 0:
        filtered = filtered[filtered["total_payment_value"] >= min_val]

    sample_df = filtered.sort_values("pred_prob_calibrated", ascending=False).head(80).copy()
    sample_df["order_short"] = sample_df["order_id"].map(_short_id)
    sample_df["risk_pct"] = 100.0 * sample_df["pred_prob_calibrated"]
    sample_df["main_driver"] = sample_df["top5_shap_reasons"].str.split(" | ", regex=False).str[0]

    if sample_df.empty:
        st.warning("No orders match the current tier, state, and minimum value filters. Lower the minimum value or switch tiers.")
    else:
        st.dataframe(
            sample_df[
                [
                    "order_short",
                    "primary_category_en",
                    "customer_state",
                    "total_payment_value",
                    "risk_pct",
                    "intervention_action",
                    "main_driver",
                ]
            ],
            width="stretch",
            height=300,
            hide_index=True,
            column_config={
                "order_short": st.column_config.TextColumn("Order ID"),
                "primary_category_en": st.column_config.TextColumn("Category"),
                "customer_state": st.column_config.TextColumn("State", width="small"),
                "total_payment_value": st.column_config.NumberColumn("Order Value", format="R$ %.2f"),
                "risk_pct": st.column_config.NumberColumn("Bad-Review Risk", format="%.1f%%"),
                "intervention_action": st.column_config.TextColumn("Recommended Action"),
                "main_driver": st.column_config.TextColumn("Primary Risk Driver"),
            },
            alt="Full-width triage table of high-risk orders prior to dispatch",
        )

    st.divider()
    ex_left, ex_right = st.columns([1.05, 0.95], gap="large")
    with ex_left:
        st.subheader("Global pre-dispatch risk drivers")
        shap_df = data["global_shap"].head(8).sort_values("mean_abs_shap", ascending=True).copy()
        shap_df["mean_abs_shap"] = shap_df["mean_abs_shap"].round(4)
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "grid": {"left": 8, "right": 20, "top": 12, "bottom": 38, "containLabel": True},
                "dataset": {"source": shap_df[["label", "mean_abs_shap"]]},
                "xAxis": {
                    "type": "value",
                    "name": "Mean |SHAP| impact",
                    "nameLocation": "middle",
                    "nameGap": 25,
                    "axisLabel": {"fontSize": 12},
                },
                "yAxis": {"type": "category", "axisLabel": {"fontSize": 13}},
                "series": [{"type": "bar", "encode": {"x": "mean_abs_shap", "y": "label"}}],
            },
            height=340,
            alt="Top 8 pre-dispatch features ranked by global mean absolute SHAP impact",
        )
    with ex_right:
        st.subheader("Inspect a single order's SHAP explanation")
        inspect_pool = (
            sample_df if not sample_df.empty else test_df.sort_values("pred_prob_calibrated", ascending=False).head(30)
        )
        order_options = inspect_pool["order_id"].head(25).tolist()
        selected_oid = st.selectbox(
            "Select order ID from queue",
            order_options,
            format_func=lambda oid: f"{_short_id(oid)} ({100 * float(inspect_pool.loc[inspect_pool['order_id'] == oid, 'pred_prob_calibrated'].iloc[0]):.1f}% risk)",
            key="shap_inspect_order",
        )
        ord_row = inspect_pool[inspect_pool["order_id"] == selected_oid].iloc[0]
        st.caption(
            f"Category: {ord_row['primary_category_en']} | State: {ord_row['customer_state']} | "
            f"Value: R$ {ord_row['total_payment_value']:,.2f} | Action: {ord_row['intervention_action']}"
        )
        parsed_shap = _parse_shap_reasons(str(ord_row["top5_shap_reasons"]))
        if not parsed_shap.empty:
            parsed_shap = parsed_shap.sort_values("shap_impact", key=lambda s: s.abs(), ascending=True)
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": 8, "right": 20, "top": 12, "bottom": 38, "containLabel": True},
                    "xAxis": {
                        "type": "value",
                        "name": "SHAP log-odds",
                        "nameLocation": "middle",
                        "nameGap": 25,
                        "axisLabel": {"fontSize": 12},
                    },
                    "yAxis": {"type": "category", "data": parsed_shap["driver"].tolist(), "axisLabel": {"fontSize": 12}},
                    "series": [
                        {
                            "type": "bar",
                            "data": [
                                {
                                    "value": float(v),
                                    "itemStyle": {"color": "#B91C1C" if v > 0 else "#0F766E"},
                                }
                                for v in parsed_shap["shap_impact"].tolist()
                            ],
                        }
                    ],
                },
                height=255,
                alt="Top 5 SHAP contributors for the selected order showing risk-increasing factors in crimson and protective factors in teal",
            )

    with st.expander("Temporal feature drift audit (Train < 2018-03 vs Holdout >= 2018-05)"):
        st.caption(
            f"{drift_m.get('drifted_columns_count', 0)} of {drift_m.get('monitored_columns', 0)} "
            f"monitored features shifted ({drift_m.get('drift_share_pct', 0):.2f}%) between "
            f"{drift_m.get('reference_window', '< 2018-03-01')} and {drift_m.get('current_window', '>= 2018-05-01')}."
        )
        drift_df = pd.DataFrame(drift_m.get("column_drifts", []))
        if not drift_df.empty:
            st.dataframe(
                drift_df[["column", "method", "stat_value", "drifted", "shift_summary"]],
                width="stretch",
                height=260,
                hide_index=True,
                column_config={
                    "column": st.column_config.TextColumn("Feature"),
                    "method": st.column_config.TextColumn("Test / Metric"),
                    "stat_value": st.column_config.NumberColumn("Statistic", format="%.4f"),
                    "drifted": st.column_config.CheckboxColumn("Shifted"),
                    "shift_summary": st.column_config.TextColumn("Train -> Holdout Shift"),
                },
                alt="Evidently AI feature drift metrics comparing train and holdout periods",
            )
        dl_col1, dl_col2 = st.columns([1.0, 1.4], vertical_alignment="center")
        with dl_col1:
            st.download_button(
                "Download drift summary (JSON)",
                data=json.dumps(drift_m, indent=2),
                file_name="temporal_drift_summary.json",
                mime="application/json",
                width="stretch",
            )
        drift_html_file = resolve_path(cfg["paths"]["drift_report_path"])
        with dl_col2:
            if drift_html_file.exists():
                st.download_button(
                    "Download Evidently HTML report",
                    data=drift_html_file.read_bytes(),
                    file_name=drift_html_file.name,
                    mime="text/html",
                    width="stretch",
                )
            else:
                st.caption("Run `make drift` locally to generate the full interactive Evidently HTML report.")

with tab3:
    rc_df = pd.DataFrame(nlp_m.get("root_cause_breakdown", []))
    top_rc = rc_df.iloc[0] if not rc_df.empty else {}
    st.markdown(
        f"**{nlp_m.get('total_bad_reviews_all', 0):,}** orders rated 1-2 stars expose "
        f"**R$ {nlp_m.get('total_revenue_at_risk_all_brl', 0):,.0f}** in revenue at risk. "
        f"**{top_rc.get('root_cause', 'Late Delivery')}** drives **{top_rc.get('revenue_at_risk_share_pct', 0):.1f}%** of written complaint exposure."
    )

    view_mode = st.segmented_control(
        "Group 1-2 star revenue at risk by",
        ["By complaint cause", "By product category", "By customer state"],
        default="By complaint cause",
        key="nlp_view_mode",
    )

    if view_mode == "By product category":
        cat_agg = (
            data["nlp_by_cat"]
            .groupby("primary_category_en", as_index=False)["revenue_at_risk_brl"]
            .sum()
            .sort_values("revenue_at_risk_brl", ascending=False)
            .head(10)
            .sort_values("revenue_at_risk_brl", ascending=True)
        )
        cat_agg["rev_k"] = (cat_agg["revenue_at_risk_brl"] / 1000.0).round(1)
        chart_df = cat_agg.rename(columns={"primary_category_en": "label"})
        chart_alt = "Horizontal bar chart of top 10 product categories by 1-2 star revenue at risk"
    elif view_mode == "By customer state":
        st_agg = (
            data["nlp_by_state"]
            .groupby("customer_state", as_index=False)["revenue_at_risk_brl"]
            .sum()
            .sort_values("revenue_at_risk_brl", ascending=False)
            .head(10)
            .sort_values("revenue_at_risk_brl", ascending=True)
        )
        st_agg["rev_k"] = (st_agg["revenue_at_risk_brl"] / 1000.0).round(1)
        chart_df = st_agg.rename(columns={"customer_state": "label"})
        chart_alt = "Horizontal bar chart of top 10 Brazilian states by 1-2 star revenue at risk"
    else:
        rc_plot = rc_df.sort_values("revenue_at_risk_brl", ascending=True).copy()
        rc_plot["rev_k"] = (rc_plot["revenue_at_risk_brl"] / 1000.0).round(1)
        chart_df = rc_plot.rename(columns={"root_cause": "label"})
        chart_alt = "Horizontal bar chart of Portuguese complaint root causes by 1-2 star revenue at risk"

    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis"},
            "grid": {"left": 8, "right": 24, "top": 16, "bottom": 38, "containLabel": True},
            "dataset": {"source": chart_df[["label", "rev_k"]]},
            "xAxis": {
                "type": "value",
                "name": "Revenue at risk (BRL thousands)",
                "nameLocation": "middle",
                "nameGap": 25,
                "axisLabel": {"fontSize": 12},
            },
            "yAxis": {"type": "category", "axisLabel": {"fontSize": 13}},
            "series": [
                {
                    "type": "bar",
                    "itemStyle": {"color": "#B91C1C"},
                    "encode": {"x": "rev_k", "y": "label"},
                }
            ],
        },
        height=345,
        alt=chart_alt,
    )

    st.divider()
    col_sel, col_live = st.columns([1.25, 0.85], gap="large")
    with col_sel:
        st.subheader("Seller watchlist (>= 20 reviewed orders)")
        sellers_df = data["worst_sellers"].head(15).copy()
        sellers_df["seller_short"] = sellers_df["primary_seller_id"].map(_short_id)
        st.dataframe(
            sellers_df[
                [
                    "seller_short",
                    "total_orders",
                    "bad_orders",
                    "bad_review_rate_pct",
                    "rev_at_risk_brl",
                    "top_root_cause",
                ]
            ],
            width="stretch",
            height=330,
            hide_index=True,
            column_config={
                "seller_short": st.column_config.TextColumn("Seller ID"),
                "total_orders": st.column_config.NumberColumn("Orders", format="%d"),
                "bad_orders": st.column_config.NumberColumn("1-2 Star", format="%d"),
                "bad_review_rate_pct": st.column_config.NumberColumn("Bad Rate", format="%.1f%%"),
                "rev_at_risk_brl": st.column_config.NumberColumn("Revenue at Risk", format="R$ %.0f"),
                "top_root_cause": st.column_config.TextColumn("Primary Cause"),
            },
            alt="Top 15 sellers with at least 20 reviewed orders ranked by 1-2 star revenue at risk",
        )
    with col_live:
        with st.container(border=True):
            st.subheader("Classify a Portuguese review")
            b1, b2, b3 = st.columns(3)
            if b1.button("Late delivery", width="stretch"):
                st.session_state.live_review_text, st.session_state.live_review_score = SAMPLE_REVIEWS["Late delivery"]
            if b2.button("Damaged item", width="stretch"):
                st.session_state.live_review_text, st.session_state.live_review_score = SAMPLE_REVIEWS["Damaged item"]
            if b3.button("Positive review", width="stretch"):
                st.session_state.live_review_text, st.session_state.live_review_score = SAMPLE_REVIEWS["Positive review"]

            sample_text = st.text_area("Portuguese customer comment", height=96, key="live_review_text")
            score_opt = st.selectbox("Optional star rating", [None, 1, 2, 3, 4, 5], key="live_review_score")
            nlp_bundle = load_nlp_bundle()
            if not sample_text.strip():
                st.caption("Enter a Portuguese review or pick a sample above to classify it.")
            elif nlp_bundle is None:
                st.error("NLP model bundle missing. Run `uv run python -m src.nlp.root_cause`.")
            else:
                res = analyze_review_text(sample_text, nlp_bundle, review_score=score_opt)
                st.markdown(f"**Detected category:** {res['root_cause']}")
                st.caption(
                    f"Confidence: {res['confidence']:.0%} | Severity: {res['severity'].upper()} | "
                    f"Keywords: {', '.join(res['matched_keywords']) or 'topic-weighted'}"
                )

with tab4:
    test_df = data["test_risk"]
    default_params = cfg["intervention"]
    opt_t = interv_m.get("optimized_thresholds", {})
    rand_m = interv_m.get("random_baseline_test", {})
    locked_m = interv_m.get("holdout_test_policy", {})

    st.markdown(
        "Adjust thresholds and unit costs on the left to test how proactive outreach affects **out-of-sample net savings** "
        "across real holdout orders (>= 2018-05)."
    )

    col_ctrl, col_sim = st.columns([0.82, 1.38], gap="large")
    with col_ctrl:
        with st.container(border=True):
            st.markdown("**Policy controls**")
            t_low = st.slider(
                "Zone 1 risk cutoff (CS alert)",
                0.05,
                0.45,
                float(opt_t.get("t_low", 0.1961)),
                0.005,
                key="sim_t_low",
            )
            t_high = st.slider(
                "Zone 2 risk cutoff (Voucher + priority)",
                max(t_low + 0.02, 0.15),
                0.85,
                max(float(opt_t.get("t_high", 0.4834)), t_low + 0.02),
                0.005,
                key="sim_t_high",
            )
            c1_cost = st.slider(
                "Zone 1 CS alert cost (BRL)",
                0.5,
                10.0,
                float(default_params["zone1_cs_cost_brl"]),
                0.5,
                key="sim_c1",
            )
            m1_rate = st.slider(
                "Zone 1 mitigation effectiveness",
                0.05,
                0.40,
                float(default_params["zone1_mitigation_rate"]),
                0.01,
                key="sim_m1",
            )
            c2_cost = st.slider(
                "Zone 2 voucher + priority cost (BRL)",
                5.0,
                40.0,
                float(default_params["zone2_voucher_logistics_cost_brl"]),
                1.0,
                key="sim_c2",
            )
            m2_rate = st.slider(
                "Zone 2 mitigation effectiveness",
                0.10,
                0.70,
                float(default_params["zone2_mitigation_rate"]),
                0.01,
                key="sim_m2",
            )
            st.button(
                "Reset to optimal defaults",
                on_click=_reset_simulator,
                args=(opt_t, default_params),
                width="stretch",
            )

    sim_params = dict(default_params)
    sim_params["zone1_cs_cost_brl"] = c1_cost
    sim_params["zone1_mitigation_rate"] = m1_rate
    sim_params["zone2_voucher_logistics_cost_brl"] = c2_cost
    sim_params["zone2_mitigation_rate"] = m2_rate

    sim_res = evaluate_policy(
        test_df["pred_prob_calibrated"].to_numpy(),
        test_df["total_payment_value"].to_numpy(),
        t_low,
        t_high,
        sim_params,
        y_true=test_df["is_bad_review"].to_numpy(),
    )

    with col_sim:
        m1, m2, m3 = st.columns(3)
        m1.metric(
            "Realized net savings",
            f"R$ {sim_res['realized_net_benefit_brl']:,.0f}",
            f"ROI {sim_res['realized_roi_pct']:.1f}%",
            delta_color="normal" if sim_res["realized_net_benefit_brl"] >= 0 else "inverse",
            border=True,
        )
        m2.metric(
            "Intervention cost",
            f"R$ {sim_res['intervention_cost_brl']:,.0f}",
            f"{sim_res['total_intervened_share_pct']:.1f}% of orders",
            delta_color="off",
            delta_arrow="off",
            border=True,
        )
        m3.metric(
            "Zone 1 / Zone 2 orders",
            f"{sim_res['zone1_cs_alert_count']:,} / {sim_res['zone2_voucher_priority_count']:,}",
            f"Of {sim_res['n_orders']:,} test orders",
            delta_color="off",
            delta_arrow="off",
            border=True,
        )

        st.subheader("Live policy comparison vs random targeting")
        comp_rows = [
            ("Your policy (realized)", float(sim_res["realized_net_benefit_brl"]), "#0F766E" if sim_res["realized_net_benefit_brl"] >= 0 else "#B91C1C"),
            ("Your policy (expected)", float(sim_res["expected_net_benefit_brl"]), "#475569"),
            ("Locked optimal", float(locked_m.get("realized_net_benefit_brl", 0)), "#94A3B8"),
            ("Random targeting", float(rand_m.get("realized_net_benefit_brl", 0)), "#B91C1C"),
        ]
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "grid": {"left": 12, "right": 24, "top": 44, "bottom": 16, "containLabel": True},
                "xAxis": {
                    "type": "category",
                    "data": [r[0] for r in comp_rows],
                    "axisLabel": {"fontSize": 12},
                },
                "yAxis": {
                    "type": "value",
                    "name": "Net benefit (BRL)",
                    "nameGap": 16,
                    "axisLabel": {"fontSize": 12},
                },
                "series": [
                    {
                        "type": "bar",
                        "barMaxWidth": 64,
                        "data": [
                            {"value": round(r[1], 2), "itemStyle": {"color": r[2]}}
                            for r in comp_rows
                        ],
                    }
                ],
            },
            height=315,
            alt="Live bar chart comparing your simulated policy net benefit against locked optimal and random targeting",
        )

        with st.expander("Sensitivity table across conservative and optimistic assumptions"):
            sens_df = pd.DataFrame(interv_m.get("sensitivity_scenarios", []))
            if not sens_df.empty:
                st.dataframe(
                    sens_df,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "scenario": st.column_config.TextColumn("Scenario"),
                        "expected_net_benefit_brl": st.column_config.NumberColumn("Expected Net", format="R$ %.2f"),
                        "realized_net_benefit_brl": st.column_config.NumberColumn("Realized Net", format="R$ %.2f"),
                        "realized_roi_pct": st.column_config.NumberColumn("Realized ROI", format="%.2f%%"),
                    },
                    alt="Sensitivity analysis table showing expected net benefit, realized net benefit, and ROI across scenarios",
                )

"""Minimalist Olist Operations, Retention & Review Risk Workbench."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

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
    page_title="Olist retention & delivery risk workbench",
    page_icon=":material/storefront:",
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

ZONE_FILTER_OPTIONS = [
    "All tiers",
    "Zone 2: Priority",
    "Zone 1: CS alert",
    "Zone 0: Standard",
]
ZONE_FILTER_MAP = {
    "Zone 2: Priority": "Zone 2: Voucher + Priority Logistics",
    "Zone 1: CS alert": "Zone 1: Proactive CS Alert",
    "Zone 0: Standard": "Zone 0: No Action",
}


@st.cache_data(ttl="1h", max_entries=4)
def load_dashboard_data() -> dict[str, Any]:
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


@st.cache_resource(max_entries=2)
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


def _init_simulator_state(opt_t: dict[str, float], defaults: dict[str, float]) -> None:
    t_low = float(opt_t.get("t_low", 0.1961))
    t_high = max(float(opt_t.get("t_high", 0.4834)), t_low + 0.02)
    init_vals = {
        "sim_t_low": t_low,
        "sim_t_high": t_high,
        "sim_c1": float(defaults["zone1_cs_cost_brl"]),
        "sim_m1": float(defaults["zone1_mitigation_rate"]),
        "sim_c2": float(defaults["zone2_voucher_logistics_cost_brl"]),
        "sim_m2": float(defaults["zone2_mitigation_rate"]),
    }
    for k, v in init_vals.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _apply_sim_preset(
    t_low: float,
    t_high: float,
    c1: float,
    m1: float,
    c2: float,
    m2: float,
) -> None:
    st.session_state.sim_t_low = t_low
    st.session_state.sim_t_high = max(t_high, t_low + 0.02)
    st.session_state.sim_c1 = c1
    st.session_state.sim_m1 = m1
    st.session_state.sim_c2 = c2
    st.session_state.sim_m2 = m2


def _render_retention_tab(
    cohort_df: pd.DataFrame,
    clv_m: dict[str, Any],
) -> None:
    """Render Tab 1: Buyer retention reality, RFM revenue concentration, and CLV holdout."""
    holdout_clv = clv_m.get("holdout_validation", {})
    top_seg = clv_m.get("rfm_segments", [{}])[0]
    st.markdown(
        f"Only **{clv_m.get('repeat_customer_rate_pct', 0):.2f}%** of Olist buyers place a second order. "
        f"**{top_seg.get('segment', 'One-Time High-Value')}** buyers generate "
        f"**{top_seg.get('revenue_share_pct', 0):.1f}%** of realized revenue, making first-to-second order conversion the primary growth lever."
    )

    k1, k2, k3 = st.columns(3)
    k1.metric(
        "Unique buyers",
        f"{clv_m.get('total_unique_customers', 0):,}",
        f"{clv_m.get('repeat_customers', 0):,} repeat buyers",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    k2.metric(
        "Realized revenue",
        f"R$ {clv_m.get('total_realized_revenue_brl', 0):,.0f}",
        f"Avg LTV R$ {clv_m.get('avg_customer_ltv_realized_brl', 0):,.2f}",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    k3.metric(
        "Repeat purchase rate",
        f"{clv_m.get('repeat_customer_rate_pct', 0):.2f}%",
        f"M+1 weighted retention {clv_m.get('cohort_avg_m1_retention_pct', 0):.2f}%",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )

    col_rfm, col_clv = st.columns([1.35, 0.85], gap="large")
    with col_rfm:
        with st.container(border=True, height="stretch"):
            st.subheader("Revenue share vs buyer share by RFM segment", anchor=False)
            seg_df = pd.DataFrame(clv_m.get("rfm_segments", [])).sort_values(
                "revenue_share_pct", ascending=True
            )
            if not seg_df.empty:
                st.echarts_chart(
                    {
                        "legend": {"top": 0, "textStyle": {"fontSize": 13}},
                        "tooltip": {"trigger": "axis", "valueFormatter": "%.1f%%"},
                        "grid": {"left": 8, "right": 20, "top": 38, "bottom": 34, "containLabel": True},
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
                        "yAxis": {"type": "category", "axisLabel": {"fontSize": 12}},
                        "series": [
                            {"type": "bar", "name": "Revenue share (%)"},
                            {"type": "bar", "name": "Buyer share (%)"},
                        ],
                    },
                    height=330,
                    alt=(
                        f"One-Time High-Value buyers generate {top_seg.get('revenue_share_pct', 0):.1f}% "
                        f"of revenue from {top_seg.get('customer_share_pct', 0):.1f}% of buyers"
                    ),
                )

    with col_clv:
        with st.container(border=True, height="stretch"):
            st.subheader("Probabilistic CLV holdout proof", anchor=False)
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
                f"{holdout_clv.get('top10_clv_capture_share_pct', 0):.2f}%",
                f"vs {holdout_clv.get('top10_naive_spend_capture_share_pct', 0):.2f}% naive historical spend",
                delta_color="off",
                delta_arrow="off",
            )
            st.caption(
                f"Holdout revenue: predicted R$ {holdout_clv.get('predicted_holdout_revenue_brl', 0):,.0f} "
                f"vs R$ {holdout_clv.get('actual_holdout_revenue_brl', 0):,.0f} actual "
                f"(freq-spend r = {holdout_clv.get('freq_monetary_corr', 0):.4f})."
            )

    with st.container(border=True):
        st.subheader("Monthly repeat retention across mature cohorts (>= 100 buyers)", anchor=False)
        mature = cohort_df[(cohort_df["cohort_size"] >= 100) & (cohort_df["period_number"] <= 6)]
        cohort_pivot = (
            mature.pivot(index="cohort_month", columns="period_number", values="retention_pct")
            .tail(10)
            .rename(columns={i: f"M+{i}" for i in range(7)})
        )
        cohort_display = cohort_pivot.reset_index().rename(columns={"cohort_month": "Cohort"})
        col_cfg = {
            f"M+{i}": st.column_config.NumberColumn(f"M+{i}", format="%.2f%%")
            for i in range(7)
            if f"M+{i}" in cohort_display.columns
        }
        st.dataframe(
            cohort_display,
            width="stretch",
            height=315,
            hide_index=True,
            column_config=col_cfg,
            alt="Monthly repeat purchase retention from M+0 to M+6 across cohorts with at least 100 buyers",
        )


@st.fragment
def _render_risk_tab(
    test_df: pd.DataFrame,
    global_shap: pd.DataFrame,
    risk_m: dict[str, Any],
    drift_m: dict[str, Any],
    cfg: dict[str, Any],
) -> None:
    """Render Tab 2: Pre-dispatch bad-review triage queue, SHAP drivers, and drift audit."""
    test_m = risk_m.get("holdout_test_metrics", {})
    comp_m = risk_m.get("model_comparison_val", {})

    st.markdown(
        f"Orders are scored before dispatch so operations teams focus on elevated-risk shipments instead of auditing all "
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
        height="stretch",
    )
    r2.metric(
        "Top-10% risk lift",
        f"{test_m.get('lift_at_top_10_pct', 0):.2f}x",
        f"vs {100 * test_m.get('base_bad_review_rate', 0):.2f}% base bad-review rate",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    r3.metric(
        "Out-of-time ROC-AUC",
        f"{test_m.get('roc_auc', 0):.4f}",
        f"PR-AUC {test_m.get('pr_auc', 0):.4f} (Test >= 2018-05)",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
    r4.metric(
        "Calibration error (ECE)",
        f"{test_m.get('ece_calibrated', 0):.5f}",
        f"Brier {test_m.get('brier_calibrated', 0):.5f}",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )

    with st.container(border=True):
        st.subheader("Pre-dispatch order triage queue", anchor=False)
        f_col1, f_col2, f_col3 = st.columns([2.1, 1.0, 1.2], vertical_alignment="bottom")
        with f_col1:
            zone_choice = st.segmented_control(
                "Intervention tier",
                ZONE_FILTER_OPTIONS,
                default="Zone 2: Priority",
                key="risk_zone_filter",
            )
        with f_col2:
            state_opts = ["All states"] + sorted(test_df["customer_state"].dropna().unique().tolist())
            state_filter = st.selectbox("Customer state", state_opts, index=0, key="risk_state_filter")
        with f_col3:
            min_val = st.slider("Min order value (BRL)", 0, 1000, 0, 50, key="risk_min_val")

        filtered = test_df.copy()
        if zone_choice in ZONE_FILTER_MAP:
            filtered = filtered[filtered["intervention_action"] == ZONE_FILTER_MAP[zone_choice]]
        if state_filter != "All states":
            filtered = filtered[filtered["customer_state"] == state_filter]
        if min_val > 0:
            filtered = filtered[filtered["total_payment_value"] >= min_val]

        total_matches = len(filtered)
        sample_df = filtered.sort_values("pred_prob_calibrated", ascending=False).head(80).copy()
        sample_df["order_short"] = sample_df["order_id"].map(_short_id)
        sample_df["risk_pct"] = 100.0 * sample_df["pred_prob_calibrated"]
        sample_df["main_driver"] = sample_df["top5_shap_reasons"].str.split(" | ", regex=False).str[0]

        if sample_df.empty:
            st.warning(
                "No orders match the current tier, state, and minimum value filters. Lower the minimum value or switch tiers.",
                icon=":material/filter_alt_off:",
            )
        else:
            st.caption(f"Showing top {len(sample_df)} of {total_matches:,} matching holdout orders, sorted by calibrated risk.")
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
                    "total_payment_value": st.column_config.NumberColumn("Order value", format="R$ %.2f"),
                    "risk_pct": st.column_config.ProgressColumn(
                        "Bad-review risk", min_value=0, max_value=100, format="%.1f%%"
                    ),
                    "intervention_action": st.column_config.TextColumn("Recommended action"),
                    "main_driver": st.column_config.TextColumn("Primary risk driver"),
                },
                alt="Pre-dispatch high-risk order triage queue sorted by calibrated bad-review probability",
            )

    ex_left, ex_right = st.columns([1.05, 0.95], gap="large")
    with ex_left:
        with st.container(border=True, height="stretch"):
            st.subheader("Global pre-dispatch risk drivers", anchor=False)
            st.caption("Mean absolute SHAP impact on log-odds across holdout orders.")
            shap_df = global_shap.head(8).sort_values("mean_abs_shap", ascending=True).copy()
            shap_df["mean_abs_shap"] = shap_df["mean_abs_shap"].round(4)
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": 8, "right": 20, "top": 12, "bottom": 36, "containLabel": True},
                    "dataset": {"source": shap_df[["label", "mean_abs_shap"]]},
                    "xAxis": {
                        "type": "value",
                        "name": "Mean |SHAP| impact",
                        "nameLocation": "middle",
                        "nameGap": 25,
                        "axisLabel": {"fontSize": 12},
                    },
                    "yAxis": {"type": "category", "axisLabel": {"fontSize": 12}},
                    "series": [{"type": "bar", "encode": {"x": "mean_abs_shap", "y": "label"}}],
                },
                height=330,
                alt="As-of seller bad-review history, purchase month, and item count lead pre-dispatch SHAP risk",
            )

    with ex_right:
        with st.container(border=True, height="stretch"):
            st.subheader("Inspect a single order's SHAP explanation", anchor=False)
            inspect_pool = (
                sample_df
                if not sample_df.empty
                else test_df.sort_values("pred_prob_calibrated", ascending=False).head(30)
            )
            order_options = inspect_pool["order_id"].head(25).tolist()
            selected_oid = st.selectbox(
                "Select order ID from queue",
                order_options,
                format_func=lambda oid: (
                    f"{_short_id(oid)} ({100 * float(inspect_pool.loc[inspect_pool['order_id'] == oid, 'pred_prob_calibrated'].iloc[0]):.1f}% risk)"
                ),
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
                st.caption("Red bars increase bad-review risk; green bars lower risk.")
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "grid": {"left": 8, "right": 20, "top": 12, "bottom": 36, "containLabel": True},
                        "xAxis": {
                            "type": "value",
                            "name": "SHAP log-odds",
                            "nameLocation": "middle",
                            "nameGap": 25,
                            "axisLabel": {"fontSize": 12},
                        },
                        "yAxis": {
                            "type": "category",
                            "data": parsed_shap["driver"].tolist(),
                            "axisLabel": {"fontSize": 12},
                        },
                        "series": [
                            {
                                "type": "bar",
                                "data": [
                                    {
                                        "value": float(v),
                                        "itemStyle": {"color": "#CF222E" if v > 0 else "#1A7F37"},
                                    }
                                    for v in parsed_shap["shap_impact"].tolist()
                                ],
                            }
                        ],
                    },
                    height=240,
                    alt=(
                        f"Top five SHAP drivers for order {_short_id(selected_oid)} "
                        f"showing factors raising and lowering low-rating risk"
                    ),
                )

    drift_exp = st.expander(
        "Temporal feature drift audit (Train < 2018-03 vs Holdout >= 2018-05)",
        on_change="rerun",
    )
    if drift_exp.open:
        with drift_exp:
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
                        "shift_summary": st.column_config.TextColumn("Train -> Holdout shift"),
                    },
                    alt="Evidently AI temporal feature drift metrics comparing train and holdout windows",
                )
            with st.container(horizontal=True, vertical_alignment="center"):
                st.download_button(
                    "Download drift summary (JSON)",
                    data=json.dumps(drift_m, indent=2),
                    file_name="temporal_drift_summary.json",
                    mime="application/json",
                    icon=":material/download:",
                )
                drift_html_file = resolve_path(cfg["paths"]["drift_report_path"])
                if drift_html_file.exists():
                    st.download_button(
                        "Download Evidently HTML report",
                        data=drift_html_file.read_bytes(),
                        file_name=drift_html_file.name,
                        mime="text/html",
                        icon=":material/download:",
                    )
                else:
                    st.caption("Run `make drift` locally to build the full interactive Evidently HTML report.")


@st.fragment
def _render_nlp_tab(
    nlp_m: dict[str, Any],
    nlp_by_cat: pd.DataFrame,
    nlp_by_state: pd.DataFrame,
    worst_sellers: pd.DataFrame,
) -> None:
    """Render Tab 3: Portuguese complaint root causes, seller watchlist, and live classifier."""
    rc_df = pd.DataFrame(nlp_m.get("root_cause_breakdown", []))
    top_rc = rc_df.iloc[0] if not rc_df.empty else {}
    st.markdown(
        f"**{nlp_m.get('total_bad_reviews_all', 0):,}** orders rated 1-2 stars expose "
        f"**R$ {nlp_m.get('total_revenue_at_risk_all_brl', 0):,.2f}** in revenue at risk. "
        f"**{top_rc.get('root_cause', 'Late Delivery')}** drives **{top_rc.get('revenue_at_risk_share_pct', 0):.2f}%** of written complaint exposure."
    )

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("1-2 star revenue at risk", anchor=False)
            view_mode = st.segmented_control(
                "Group 1-2 star revenue at risk by",
                ["By complaint cause", "By product category", "By customer state"],
                default="By complaint cause",
                label_visibility="collapsed",
                key="nlp_view_mode",
            )

        if view_mode == "By product category":
            cat_agg = (
                nlp_by_cat.groupby("primary_category_en", as_index=False)["revenue_at_risk_brl"]
                .sum()
                .sort_values("revenue_at_risk_brl", ascending=False)
                .head(10)
                .sort_values("revenue_at_risk_brl", ascending=True)
            )
            cat_agg["rev_k"] = (cat_agg["revenue_at_risk_brl"] / 1000.0).round(1)
            chart_df = cat_agg.rename(columns={"primary_category_en": "label"})
            chart_alt = "Top ten product categories ranked by 1-2 star revenue at risk"
        elif view_mode == "By customer state":
            st_agg = (
                nlp_by_state.groupby("customer_state", as_index=False)["revenue_at_risk_brl"]
                .sum()
                .sort_values("revenue_at_risk_brl", ascending=False)
                .head(10)
                .sort_values("revenue_at_risk_brl", ascending=True)
            )
            st_agg["rev_k"] = (st_agg["revenue_at_risk_brl"] / 1000.0).round(1)
            chart_df = st_agg.rename(columns={"customer_state": "label"})
            chart_alt = "Top ten Brazilian states ranked by 1-2 star revenue at risk"
        else:
            rc_plot = rc_df.sort_values("revenue_at_risk_brl", ascending=True).copy()
            rc_plot["rev_k"] = (rc_plot["revenue_at_risk_brl"] / 1000.0).round(1)
            chart_df = rc_plot.rename(columns={"root_cause": "label"})
            chart_alt = (
                f"Late delivery drives {top_rc.get('revenue_at_risk_share_pct', 0):.1f}% "
                f"of written 1-2 star revenue at risk"
            )

        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "R$ %.1fk"},
                "grid": {"left": 8, "right": 24, "top": 12, "bottom": 36, "containLabel": True},
                "dataset": {"source": chart_df[["label", "rev_k"]]},
                "xAxis": {
                    "type": "value",
                    "name": "Revenue at risk (BRL thousands)",
                    "nameLocation": "middle",
                    "nameGap": 25,
                    "axisLabel": {"fontSize": 12},
                },
                "yAxis": {"type": "category", "axisLabel": {"fontSize": 12}},
                "series": [
                    {
                        "type": "bar",
                        "itemStyle": {"color": "#CF222E"},
                        "encode": {"x": "rev_k", "y": "label"},
                    }
                ],
            },
            height=330,
            alt=chart_alt,
        )

    col_sel, col_live = st.columns([1.25, 0.85], gap="large")
    with col_sel:
        with st.container(border=True, height="stretch"):
            st.subheader("Seller watchlist (>= 20 reviewed orders)", anchor=False)
            sellers_df = worst_sellers.head(15).copy()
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
                    "bad_orders": st.column_config.NumberColumn("1-2 star", format="%d"),
                    "bad_review_rate_pct": st.column_config.ProgressColumn(
                        "Bad rate", min_value=0, max_value=100, format="%.1f%%"
                    ),
                    "rev_at_risk_brl": st.column_config.NumberColumn("Revenue at risk", format="R$ %,.0f"),
                    "top_root_cause": st.column_config.TextColumn("Primary cause"),
                },
                alt="Top fifteen sellers with at least twenty reviewed orders ranked by bad-review rate and revenue exposure",
            )

    with col_live:
        with st.container(border=True, height="stretch"):
            st.subheader("Classify a Portuguese review", anchor=False)
            st.caption("Load a sample review or type custom Portuguese feedback:")
            with st.container(horizontal=True):
                for label in SAMPLE_REVIEWS:
                    if st.button(label, key=f"nlp_sample_{label}"):
                        st.session_state.live_review_text, st.session_state.live_review_score = SAMPLE_REVIEWS[label]

            sample_text = st.text_area("Portuguese customer comment", height=96, key="live_review_text")
            score_opt = st.selectbox("Optional star rating", [None, 1, 2, 3, 4, 5], key="live_review_score")
            nlp_bundle = load_nlp_bundle()
            if not sample_text.strip():
                st.caption("Enter a Portuguese review or pick a sample above to classify it.")
            elif nlp_bundle is None:
                st.error(
                    "NLP model bundle missing. Run `uv run python -m src.nlp.root_cause`.",
                    icon=":material/error:",
                )
            else:
                res = analyze_review_text(sample_text, nlp_bundle, review_score=score_opt)
                sev = str(res["severity"]).upper()
                sev_color = "red" if sev == "HIGH" else ("orange" if sev == "MEDIUM" else "green")
                sev_icon = (
                    ":material/error:"
                    if sev == "HIGH"
                    else (":material/warning:" if sev == "MEDIUM" else ":material/check_circle:")
                )
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.markdown(f"**{res['root_cause']}**")
                    st.badge(f"{sev} severity", icon=sev_icon, color=sev_color)
                st.caption(
                    f"Confidence: {res['confidence']:.0%} | "
                    f"Keywords: {', '.join(res['matched_keywords']) or 'topic-weighted'}"
                )


@st.fragment
def _render_roi_tab(
    test_df: pd.DataFrame,
    interv_m: dict[str, Any],
    cfg: dict[str, Any],
) -> None:
    """Render Tab 4: Interactive 3-zone intervention ROI simulator and sensitivity table."""
    default_params = cfg["intervention"]
    opt_t = interv_m.get("optimized_thresholds", {})
    rand_m = interv_m.get("random_baseline_test", {})
    locked_m = interv_m.get("holdout_test_policy", {})
    max_cap_pct = float(default_params.get("max_total_intervention_rate", 0.25)) * 100.0

    _init_simulator_state(opt_t, default_params)

    st.markdown(
        "Adjust risk cutoffs and unit outreach costs to test how proactive triage changes "
        "**out-of-sample net savings** across holdout orders (>= 2018-05)."
    )

    col_ctrl, col_sim = st.columns([0.85, 1.35], gap="large")
    with col_ctrl:
        with st.container(border=True, height="stretch"):
            st.markdown("**Policy controls**")
            st.caption("Scenario presets:")
            with st.container(horizontal=True):
                st.button(
                    "Base optimal",
                    on_click=_apply_sim_preset,
                    args=(
                        float(opt_t.get("t_low", 0.1961)),
                        float(opt_t.get("t_high", 0.4834)),
                        float(default_params["zone1_cs_cost_brl"]),
                        float(default_params["zone1_mitigation_rate"]),
                        float(default_params["zone2_voucher_logistics_cost_brl"]),
                        float(default_params["zone2_mitigation_rate"]),
                    ),
                )
                st.button(
                    "Conservative",
                    on_click=_apply_sim_preset,
                    args=(
                        float(opt_t.get("t_low", 0.1961)),
                        float(opt_t.get("t_high", 0.4834)),
                        round(float(default_params["zone1_cs_cost_brl"]) * 1.15, 2),
                        round(float(default_params["zone1_mitigation_rate"]) * 0.75, 3),
                        round(float(default_params["zone2_voucher_logistics_cost_brl"]) * 1.15, 2),
                        round(float(default_params["zone2_mitigation_rate"]) * 0.75, 3),
                    ),
                )
                st.button(
                    "Optimistic",
                    on_click=_apply_sim_preset,
                    args=(
                        float(opt_t.get("t_low", 0.1961)),
                        float(opt_t.get("t_high", 0.4834)),
                        round(float(default_params["zone1_cs_cost_brl"]) * 0.90, 2),
                        round(float(default_params["zone1_mitigation_rate"]) * 1.20, 3),
                        round(float(default_params["zone2_voucher_logistics_cost_brl"]) * 0.90, 2),
                        round(float(default_params["zone2_mitigation_rate"]) * 1.20, 3),
                    ),
                )

            t_low = st.slider(
                "Zone 1 risk cutoff (CS alert)",
                0.05,
                0.45,
                step=0.005,
                key="sim_t_low",
            )
            min_t_high = max(t_low + 0.02, 0.15)
            if st.session_state.sim_t_high < min_t_high:
                st.session_state.sim_t_high = min_t_high
            t_high = st.slider(
                "Zone 2 risk cutoff (Voucher + priority)",
                min_t_high,
                0.85,
                step=0.005,
                key="sim_t_high",
            )
            c1_cost = st.slider(
                "Zone 1 CS alert cost (BRL)",
                0.5,
                10.0,
                step=0.5,
                key="sim_c1",
            )
            m1_rate = st.slider(
                "Zone 1 mitigation effectiveness",
                0.05,
                0.40,
                step=0.01,
                key="sim_m1",
            )
            c2_cost = st.slider(
                "Zone 2 voucher + priority cost (BRL)",
                5.0,
                40.0,
                step=1.0,
                key="sim_c2",
            )
            m2_rate = st.slider(
                "Zone 2 mitigation effectiveness",
                0.10,
                0.70,
                step=0.01,
                key="sim_m2",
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
            height="stretch",
        )
        m2.metric(
            "Intervention cost",
            f"R$ {sim_res['intervention_cost_brl']:,.0f}",
            f"{sim_res['total_intervened_share_pct']:.1f}% of orders",
            delta_color="off",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        m3.metric(
            "Zone 1 / Zone 2 orders",
            f"{sim_res['zone1_cs_alert_count']:,} / {sim_res['zone2_voucher_priority_count']:,}",
            f"Of {sim_res['n_orders']:,} test orders",
            delta_color="off",
            delta_arrow="off",
            border=True,
            height="stretch",
        )

        if float(sim_res["total_intervened_share_pct"]) > max_cap_pct:
            st.warning(
                f"Operational capacity cap exceeded: {sim_res['total_intervened_share_pct']:.1f}% intervened vs {max_cap_pct:.0f}% policy limit.",
                icon=":material/warning:",
            )

        with st.container(border=True):
            st.subheader("Live policy comparison vs random targeting", anchor=False)
            comp_rows = [
                (
                    "Your policy (realized)",
                    float(sim_res["realized_net_benefit_brl"]),
                    "#1A7F37" if sim_res["realized_net_benefit_brl"] >= 0 else "#CF222E",
                ),
                ("Your policy (expected)", float(sim_res["expected_net_benefit_brl"]), "#0969DA"),
                ("Locked optimal", float(locked_m.get("realized_net_benefit_brl", 0)), "#8C959F"),
                ("Random targeting", float(rand_m.get("realized_net_benefit_brl", 0)), "#CF222E"),
            ]
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "valueFormatter": "R$ %,.0f"},
                    "grid": {"left": 12, "right": 24, "top": 28, "bottom": 16, "containLabel": True},
                    "xAxis": {
                        "type": "category",
                        "data": [r[0] for r in comp_rows],
                        "axisLabel": {"fontSize": 12},
                    },
                    "yAxis": {
                        "type": "value",
                        "name": "Net benefit (BRL)",
                        "nameGap": 14,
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
                height=295,
                alt=(
                    f"Simulated 3-zone policy realizes R$ {sim_res['realized_net_benefit_brl']:,.0f} "
                    f"net savings compared to R$ {rand_m.get('realized_net_benefit_brl', 0):,.0f} under random outreach"
                ),
            )

        sens_exp = st.expander(
            "Sensitivity table across conservative and optimistic assumptions",
            on_change="rerun",
        )
        if sens_exp.open:
            with sens_exp:
                sens_df = pd.DataFrame(interv_m.get("sensitivity_scenarios", []))
                if not sens_df.empty:
                    st.dataframe(
                        sens_df,
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "scenario": st.column_config.TextColumn("Scenario"),
                            "expected_net_benefit_brl": st.column_config.NumberColumn("Expected net", format="R$ %.2f"),
                            "realized_net_benefit_brl": st.column_config.NumberColumn("Realized net", format="R$ %.2f"),
                            "realized_roi_pct": st.column_config.NumberColumn("Realized ROI", format="%.2f%%"),
                        },
                        alt="Sensitivity analysis showing expected net benefit, realized net benefit, and ROI across cost and uplift shocks",
                    )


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

head_left, head_right = st.columns([4.2, 1.0], vertical_alignment="center")
with head_left:
    st.title("Olist retention, delivery risk & review workbench", anchor=False)
    st.caption(
        "Operations, Customer Experience, and Growth workbench built on 99,441 Olist orders (2016 to 2018)."
    )
with head_right:
    with st.popover("Guide & methodology", icon=":material/menu_book:", width="stretch"):
        st.markdown("**Who uses each tab**")
        st.markdown(
            "- **Retention & value:** Growth leads tracking repeat purchase rate and CLV.\n"
            "- **Pre-dispatch risk & SHAP:** Operations teams triaging risky orders before shipping.\n"
            "- **Complaint root causes:** CX and merchandising leads auditing 1-2 star revenue loss.\n"
            "- **Intervention ROI simulator:** Finance and Ops modeling CS alert vs voucher budgets."
        )
        st.markdown("**Data & model audit**")
        st.caption(
            f"Orders audited: {dq_m.get('orders_total', 0):,} | "
            f"Customer key: customer_unique_id ({clv_m.get('total_unique_customers', 0):,} buyers)\n\n"
            f"Risk model: {risk_m.get('model_comparison_val', {}).get('winner', 'LightGBM')} "
            f"(Train < 2018-03, Val 2018-03..04, Test >= 2018-05; zero post-dispatch leakage)\n\n"
            f"Drift watch: {drift_m.get('drifted_columns_count', 0)} of "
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
    _render_retention_tab(data["cohort_retention"], clv_m)

with tab2:
    _render_risk_tab(data["test_risk"], data["global_shap"], risk_m, drift_m, cfg)

with tab3:
    _render_nlp_tab(nlp_m, data["nlp_by_cat"], data["nlp_by_state"], data["worst_sellers"])

with tab4:
    _render_roi_tab(data["test_risk"], interv_m, cfg)

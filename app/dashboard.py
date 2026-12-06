"""Minimalist Olist Operations, Retention & Review Risk Workbench."""

from __future__ import annotations

import joblib
import pandas as pd
import streamlit as st

from src.models.intervention_engine import evaluate_policy
from src.nlp.root_cause import analyze_review_text
from src.utils.config import load_config, load_metrics_summary, resolve_path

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
    """Load precomputed summary metrics and Parquet marts."""
    cfg = load_config()
    metrics = load_metrics_summary()
    proc = resolve_path(cfg["paths"]["processed_dir"])
    return {
        "cfg": cfg,
        "metrics": metrics,
        "cohort_retention": pd.read_parquet(proc / "cohort_retention.parquet"),
        "test_risk": pd.read_parquet(proc / "test_risk_predictions.parquet"),
        "global_shap": pd.read_parquet(proc / "global_shap_importance.parquet"),
        "worst_sellers": pd.read_parquet(proc / "nlp_worst_sellers.parquet"),
    }


@st.cache_resource
def load_nlp_bundle() -> dict[str, object] | None:
    """Load fitted Portuguese TF-IDF and NMF bundle."""
    cfg = load_config()
    path = resolve_path(cfg["paths"]["models_dir"]) / "nlp_root_cause_bundle.joblib"
    return joblib.load(path) if path.exists() else None


def _short_id(val: str) -> str:
    s = str(val)
    return f"{s[:8]}...{s[-4:]}" if len(s) > 14 else s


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

with st.sidebar:
    st.subheader("Olist Workbench")
    st.caption("Decision tool for E-Commerce Operations, CX, and Growth teams.")

    st.markdown("**Who uses each view**")
    st.markdown(
        "- **Growth:** Find why 97% of buyers do not return and which segments drive revenue.\n"
        "- **Operations:** Flag high-risk orders before shipping and inspect risk drivers.\n"
        "- **CX & Merchandising:** Trace 1-2 star revenue loss by complaint cause and seller.\n"
        "- **Finance:** Simulate net BRL savings from proactive CS alerts and vouchers."
    )

    st.divider()
    st.markdown("**Data & model status**")
    st.caption(
        f"Orders audited: {dq_m.get('orders_total', 0):,} (2016 to 2018)\n\n"
        f"Risk model: {risk_m.get('model_comparison_val', {}).get('winner', 'LightGBM')} "
        f"(Test ROC-AUC {risk_m.get('holdout_test_metrics', {}).get('roc_auc', 0):.3f})\n\n"
        f"Drift watch (2017 vs 2018): {drift_m.get('drifted_columns_count', 0)} of "
        f"{drift_m.get('monitored_columns', 0)} monitored features shifted "
        f"({drift_m.get('drift_share_pct', 0):.1f}%)"
    )

    with st.expander("Technical methodology (for DS reviewers)"):
        st.caption(
            "1. Customer analytics key strictly on `customer_unique_id`.\n"
            "2. Risk model uses 3-way temporal split: Train < 2018-03-01, "
            "Val 2018-03 to 2018-04, Test >= 2018-05-01.\n"
            "3. Zero post-dispatch columns; seller history uses strict as-of timestamps.\n"
            "4. All headline metrics read directly from `reports/metrics_summary.json`."
        )

st.title("Olist Retention, Delivery Risk & Review Workbench", anchor=False)
st.caption(
    "Built for E-Commerce Operations, Customer Experience, and Growth leads using real Olist marketplace orders (2016 to 2018)."
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Retention & buyer value",
        "2. Pre-dispatch risk triage",
        "3. Complaint root causes",
        "4. Intervention ROI simulator",
    ]
)

with tab1:
    holdout_clv = clv_m.get("holdout_validation", {})
    st.info(
        f"Only {clv_m.get('repeat_customer_rate_pct', 0):.2f}% of Olist buyers place a second order. "
        f"One-Time High-Value buyers generate {clv_m.get('rfm_segments', [{}])[0].get('revenue_share_pct', 0):.1f}% "
        "of total revenue, making first-to-second order conversion the primary growth lever."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Unique buyers",
        f"{clv_m.get('total_unique_customers', 0):,}",
        f"{clv_m.get('repeat_customers', 0):,} repeat buyers",
        delta_color="off",
        border=True,
    )
    c2.metric(
        "Realized revenue",
        f"R$ {clv_m.get('total_realized_revenue_brl', 0):,.0f}",
        f"Avg LTV R$ {clv_m.get('avg_customer_ltv_realized_brl', 0):,.2f}",
        delta_color="off",
        border=True,
    )
    c3.metric(
        "Repeat purchase rate",
        f"{clv_m.get('repeat_customer_rate_pct', 0):.2f}%",
        f"M+1 weighted retention {clv_m.get('cohort_avg_m1_retention_pct', 0):.2f}%",
        delta_color="off",
        border=True,
    )
    c4.metric(
        "1-2 star revenue at risk",
        f"R$ {nlp_m.get('total_revenue_at_risk_all_brl', 0):,.0f}",
        f"{nlp_m.get('total_bad_reviews_all', 0):,} low-rated orders",
        delta_color="off",
        border=True,
    )

    col_left, col_right = st.columns([1.05, 1.0])
    with col_left:
        with st.container(border=True):
            st.subheader("Where revenue comes from (RFM segments)")
            seg_df = pd.DataFrame(clv_m.get("rfm_segments", [])).sort_values(
                "revenue_share_pct", ascending=True
            )
            if not seg_df.empty:
                st.echarts_chart(
                    {
                        "legend": {"top": 0},
                        "tooltip": {"trigger": "axis"},
                        "grid": {"left": 10, "right": 28, "top": 36, "bottom": 12, "containLabel": True},
                        "dataset": {
                            "source": seg_df[["segment", "revenue_share_pct", "customer_share_pct"]]
                        },
                        "xAxis": {"type": "value", "name": "%", "max": 45},
                        "yAxis": {"type": "category"},
                        "series": [
                            {"type": "bar", "name": "Revenue share (%)"},
                            {"type": "bar", "name": "Buyer share (%)"},
                        ],
                    },
                    height=340,
                    alt="Horizontal bar chart comparing revenue share and buyer share across RFM segments",
                )
    with col_right:
        with st.container(border=True):
            st.subheader("Monthly repeat retention (mature cohorts >= 100 buyers)")
            cohort_df = data["cohort_retention"]
            mature = cohort_df[(cohort_df["cohort_size"] >= 100) & (cohort_df["period_number"] <= 6)]
            cohort_pivot = (
                mature.pivot(index="cohort_month", columns="period_number", values="retention_pct")
                .tail(10)
                .rename(columns={i: f"M+{i}" for i in range(7)})
            )
            st.dataframe(
                cohort_pivot,
                width="stretch",
                height=245,
                column_config={
                    f"M+{i}": st.column_config.NumberColumn(format="%.2f%%")
                    for i in range(7)
                },
                alt="Monthly customer retention rates from month 0 to month 6 for cohorts with at least 100 buyers",
            )
            st.caption(
                f"BG-NBD + Gamma-Gamma holdout (Mar to Aug 2018): predicted {holdout_clv.get('predicted_holdout_orders', 0):,.1f} "
                f"orders vs {holdout_clv.get('actual_holdout_orders', 0):,} actual. Top-10% predicted CLV buyers capture "
                f"{holdout_clv.get('top10_clv_capture_share_pct', 0):.1f}% of future revenue vs "
                f"{holdout_clv.get('top10_naive_spend_capture_share_pct', 0):.1f}% under historical spend."
            )

with tab2:
    test_m = risk_m.get("holdout_test_metrics", {})
    comp_m = risk_m.get("model_comparison_val", {})
    st.info(
        "Every new order is scored at checkout before shipping. Operations teams focus only on elevated-risk orders "
        f"instead of inspecting all {risk_m.get('temporal_splits', {}).get('test_rows', 0):,} orders manually."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Deployed model",
        comp_m.get("winner", "LightGBM"),
        "Selected on validation PR-AUC",
        delta_color="off",
        border=True,
    )
    k2.metric(
        "Top-10% risk lift",
        f"{test_m.get('lift_at_top_10_pct', 0):.2f}x",
        f"vs {100 * test_m.get('base_bad_review_rate', 0):.2f}% base bad-review rate",
        delta_color="off",
        border=True,
    )
    k3.metric(
        "Out-of-time ROC-AUC",
        f"{test_m.get('roc_auc', 0):.4f}",
        f"PR-AUC {test_m.get('pr_auc', 0):.4f} (Test >= 2018-05)",
        delta_color="off",
        border=True,
    )
    k4.metric(
        "Probability calibration (ECE)",
        f"{test_m.get('ece_calibrated', 0):.4f}",
        "Lower error improves ROI accuracy",
        delta_color="off",
        border=True,
    )

    c_shap, c_orders = st.columns([0.95, 1.25])
    with c_shap:
        with st.container(border=True):
            st.subheader("Top pre-dispatch risk drivers")
            shap_df = data["global_shap"].head(10).sort_values("mean_abs_shap", ascending=True).copy()
            shap_df["mean_abs_shap"] = shap_df["mean_abs_shap"].round(4)
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "grid": {"left": 10, "right": 28, "top": 12, "bottom": 12, "containLabel": True},
                    "dataset": {"source": shap_df[["label", "mean_abs_shap"]]},
                    "xAxis": {"type": "value", "name": "Mean |SHAP|"},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "encode": {"x": "mean_abs_shap", "y": "label"},
                        }
                    ],
                },
                height=390,
                alt="Top 10 pre-dispatch features driving bad-review predictions",
            )
    with c_orders:
        with st.container(border=True):
            st.subheader("High-risk order triage queue")
            test_df = data["test_risk"]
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
            filtered = (
                test_df
                if zone_filter in (None, "All")
                else test_df[test_df["intervention_action"] == zone_filter]
            )
            sample_df = filtered.sort_values("pred_prob_calibrated", ascending=False).head(75).copy()
            sample_df["order_short"] = sample_df["order_id"].map(_short_id)
            sample_df["risk_pct"] = 100.0 * sample_df["pred_prob_calibrated"]
            sample_df["main_driver"] = sample_df["top5_shap_reasons"].str.split(" | ").str[0]

            if sample_df.empty:
                st.warning("No orders match the selected intervention tier.")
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
                    height=330,
                    hide_index=True,
                    column_config={
                        "order_short": st.column_config.TextColumn("Order ID"),
                        "primary_category_en": st.column_config.TextColumn("Category"),
                        "customer_state": st.column_config.TextColumn("State", width="small"),
                        "total_payment_value": st.column_config.NumberColumn("Order Value", format="R$ %.2f"),
                        "risk_pct": st.column_config.NumberColumn("Bad-Review Risk", format="%.1f%%"),
                        "intervention_action": st.column_config.TextColumn("Recommended Action"),
                        "main_driver": st.column_config.TextColumn("Top Risk Driver"),
                    },
                    alt="Highest-risk holdout orders showing value, calibrated risk probability, recommended action, and primary SHAP driver",
                )

with tab3:
    rc_df = pd.DataFrame(nlp_m.get("root_cause_breakdown", []))
    top_rc = rc_df.iloc[0] if not rc_df.empty else {}
    st.info(
        f"Across {nlp_m.get('total_bad_reviews_all', 0):,} orders rated 1-2 stars (R$ {nlp_m.get('total_revenue_at_risk_all_brl', 0):,.0f} total value), "
        f"{top_rc.get('root_cause', 'Late Delivery')} accounts for {top_rc.get('revenue_at_risk_share_pct', 0):.1f}% of commented revenue at risk."
    )

    c_nlp1, c_nlp2 = st.columns([1.15, 0.85])
    with c_nlp1:
        with st.container(border=True):
            st.subheader("1-2 star revenue at risk by complaint root cause")
            if not rc_df.empty:
                plot_rc = rc_df.sort_values("revenue_at_risk_brl", ascending=True).copy()
                plot_rc["rev_k"] = (plot_rc["revenue_at_risk_brl"] / 1000.0).round(1)
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "grid": {"left": 10, "right": 36, "top": 12, "bottom": 12, "containLabel": True},
                        "dataset": {"source": plot_rc[["root_cause", "rev_k"]]},
                        "xAxis": {"type": "value", "name": "R$ (k)"},
                        "yAxis": {"type": "category"},
                        "series": [
                            {
                                "type": "bar",
                                "itemStyle": {"color": "#B91C1C"},
                                "encode": {"x": "rev_k", "y": "root_cause"},
                            }
                        ],
                    },
                    height=330,
                    alt="Horizontal bar chart of 1-2 star revenue at risk in thousands of BRL by complaint root cause",
                )
    with c_nlp2:
        with st.container(border=True):
            st.subheader("Test a Portuguese review live")
            b1, b2, b3 = st.columns(3)
            if b1.button("Late delivery", width="stretch"):
                st.session_state.live_review_text, st.session_state.live_review_score = SAMPLE_REVIEWS["Late delivery"]
            if b2.button("Damaged item", width="stretch"):
                st.session_state.live_review_text, st.session_state.live_review_score = SAMPLE_REVIEWS["Damaged item"]
            if b3.button("Positive review", width="stretch"):
                st.session_state.live_review_text, st.session_state.live_review_score = SAMPLE_REVIEWS["Positive review"]

            sample_text = st.text_area(
                "Portuguese customer comment",
                height=96,
                key="live_review_text",
            )
            score_opt = st.selectbox(
                "Optional star rating",
                [None, 1, 2, 3, 4, 5],
                key="live_review_score",
            )
            nlp_bundle = load_nlp_bundle()
            if not sample_text.strip():
                st.caption("Enter a Portuguese review above or click a sample button to classify it.")
            elif nlp_bundle is None:
                st.error("NLP model bundle not found. Run `uv run python -m src.nlp.root_cause`.")
            else:
                res = analyze_review_text(sample_text, nlp_bundle, review_score=score_opt)
                st.markdown(f"**Detected category:** {res['root_cause']}")
                st.caption(
                    f"Confidence: {res['confidence']:.0%} | Severity: {res['severity'].upper()} | "
                    f"Matched keywords: {', '.join(res['matched_keywords']) or 'topic-weighted'}"
                )

    with st.container(border=True):
        st.subheader("Sellers with highest 1-2 star revenue at risk (min. 20 reviewed orders)")
        sellers_df = data["worst_sellers"].head(15).copy()
        sellers_df["seller_short"] = sellers_df["primary_seller_id"].map(_short_id)
        st.dataframe(
            sellers_df[
                [
                    "seller_short",
                    "total_orders",
                    "bad_orders",
                    "bad_review_rate_pct",
                    "total_revenue_brl",
                    "rev_at_risk_brl",
                    "top_root_cause",
                ]
            ],
            width="stretch",
            hide_index=True,
            column_config={
                "seller_short": st.column_config.TextColumn("Seller ID"),
                "total_orders": st.column_config.NumberColumn("Orders", format="%d"),
                "bad_orders": st.column_config.NumberColumn("1-2 Star Orders", format="%d"),
                "bad_review_rate_pct": st.column_config.NumberColumn("Bad-Review Rate", format="%.1f%%"),
                "total_revenue_brl": st.column_config.NumberColumn("Total Revenue", format="R$ %.0f"),
                "rev_at_risk_brl": st.column_config.NumberColumn("Revenue at Risk", format="R$ %.0f"),
                "top_root_cause": st.column_config.TextColumn("Primary Complaint Cause"),
            },
            alt="Top 15 sellers with at least 20 reviewed orders ranked by 1-2 star revenue at risk",
        )

with tab4:
    test_df = data["test_risk"]
    default_params = cfg["intervention"]
    opt_t = interv_m.get("optimized_thresholds", {})
    rand_m = interv_m.get("random_baseline_test", {})

    st.info(
        "Simulate the 3-tier operational policy on real out-of-sample test orders (>= 2018-05): "
        "Zone 0 skips low-risk orders, Zone 1 sends a low-cost CS alert, and Zone 2 applies a voucher plus priority shipping."
    )

    col_ctrl, col_sim = st.columns([0.85, 1.35])
    with col_ctrl:
        with st.container(border=True):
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
                "Zone 2 voucher + logistics cost (BRL)",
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
        r1, r2, r3 = st.columns(3)
        r1.metric(
            "Realized net savings",
            f"R$ {sim_res['realized_net_benefit_brl']:,.0f}",
            f"ROI {sim_res['realized_roi_pct']:.1f}%",
            delta_color="normal" if sim_res["realized_net_benefit_brl"] >= 0 else "inverse",
            border=True,
        )
        r2.metric(
            "Intervention cost",
            f"R$ {sim_res['intervention_cost_brl']:,.0f}",
            f"{sim_res['total_intervened_share_pct']:.1f}% of orders",
            delta_color="off",
            border=True,
        )
        r3.metric(
            "Zone 1 / Zone 2 split",
            f"{sim_res['zone1_cs_alert_count']:,} / {sim_res['zone2_voucher_priority_count']:,}",
            f"Of {sim_res['n_orders']:,} test orders",
            delta_color="off",
            border=True,
        )

        st.caption(
            f"Benchmark: spending the exact same intervention volume randomly loses R$ {abs(rand_m.get('realized_net_benefit_brl', 0)):,.2f} "
            f"({rand_m.get('realized_roi_pct', 0):.1f}% ROI)."
        )

        sens_df = pd.DataFrame(interv_m.get("sensitivity_scenarios", []))
        if not sens_df.empty:
            sens_plot = sens_df.copy()
            sens_plot["short_scenario"] = ["Conservative", "Base Case", "Optimistic"]
            with st.container(border=True):
                st.markdown("**Net benefit across uplift and cost scenarios (locked optimal thresholds)**")
                st.echarts_chart(
                    {
                        "legend": {"top": 0},
                        "tooltip": {"trigger": "axis"},
                        "grid": {"left": 10, "right": 20, "top": 36, "bottom": 12, "containLabel": True},
                        "dataset": {
                            "source": sens_plot[
                                [
                                    "short_scenario",
                                    "realized_net_benefit_brl",
                                    "expected_net_benefit_brl",
                                ]
                            ]
                        },
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "name": "BRL"},
                        "series": [
                            {"type": "bar", "name": "Realized Net (BRL)"},
                            {"type": "bar", "name": "Expected Net (BRL)"},
                        ],
                    },
                    height=280,
                    alt="Grouped bar chart showing realized and expected net benefit across conservative, base case, and optimistic scenarios",
                )

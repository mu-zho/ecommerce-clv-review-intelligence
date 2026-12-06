"""Probabilistic CLV (BG-NBD + Gamma-Gamma), RFM Segmentation & Cohort Retention Engine.

All customer-level analytics strictly aggregate by `customer_unique_id` (NEVER `customer_id`).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, hyp2f1

from src.utils.config import load_config, resolve_path, update_metrics_summary

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class BGNBDModel:
    """Fader-Hardie-Lee (2005) BG/NBD probabilistic transaction model."""

    penalizer_coef: float = 0.01
    r: float = 1.0
    alpha: float = 1.0
    a: float = 1.0
    b: float = 1.0
    converged: bool = False

    def fit(self, frequency: np.ndarray, recency: np.ndarray, T: np.ndarray) -> BGNBDModel:
        """Fit BG/NBD parameters via L-BFGS-B MLE in log-parameter space."""
        x = np.asarray(frequency, dtype=np.float64)
        t_x = np.asarray(recency, dtype=np.float64)
        T_arr = np.maximum(np.asarray(T, dtype=np.float64), 1e-4)

        def neg_ll(log_params: np.ndarray) -> float:
            # Clamp log_params for numerical stability
            lp = np.clip(log_params, -12.0, 12.0)
            r, alpha, a, b = np.exp(lp)

            ln_a1 = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
            ln_a2 = (
                gammaln(a + b)
                + gammaln(b + x)
                - gammaln(b)
                - gammaln(a + b + x)
            )
            ln_a3 = -(r + x) * np.log(alpha + T_arr)

            ll = ln_a1 + ln_a2 + ln_a3
            repeat_mask = x > 0
            if np.any(repeat_mask):
                ln_a4 = (
                    np.log(a)
                    - np.log(b + x[repeat_mask] - 1.0)
                    - (r + x[repeat_mask]) * np.log(alpha + t_x[repeat_mask])
                )
                ll[repeat_mask] = ln_a1[repeat_mask] + ln_a2[repeat_mask] + np.logaddexp(
                    ln_a3[repeat_mask], ln_a4
                )

            penalty = self.penalizer_coef * float(np.sum(lp**2))
            return -float(np.mean(ll)) + penalty

        res = minimize(
            neg_ll,
            x0=np.log([0.5, 5.0, 0.5, 2.0]),
            method="L-BFGS-B",
            bounds=[(-10.0, 10.0)] * 4,
            options={"maxiter": 500},
        )
        self.r, self.alpha, self.a, self.b = [float(v) for v in np.exp(np.clip(res.x, -12.0, 12.0))]
        self.converged = bool(res.success)
        return self

    def prob_alive(self, frequency: np.ndarray, recency: np.ndarray, T: np.ndarray) -> np.ndarray:
        """Return P(alive | x, t_x, T) per Fader-Hardie-Lee Eq. (11)."""
        x = np.asarray(frequency, dtype=np.float64)
        t_x = np.asarray(recency, dtype=np.float64)
        T_arr = np.maximum(np.asarray(T, dtype=np.float64), 1e-4)

        p_alive = np.ones_like(x, dtype=np.float64)
        repeat_mask = x > 0
        if np.any(repeat_mask):
            denom_term = (self.a / (self.b + x[repeat_mask] - 1.0)) * np.power(
                (self.alpha + T_arr[repeat_mask]) / (self.alpha + t_x[repeat_mask]),
                self.r + x[repeat_mask],
            )
            p_alive[repeat_mask] = 1.0 / (1.0 + denom_term)
        return np.clip(p_alive, 0.0, 1.0)

    def expected_purchases(
        self,
        t: float,
        frequency: np.ndarray,
        recency: np.ndarray,
        T: np.ndarray,
    ) -> np.ndarray:
        """Expected repeat purchases in future horizon t weeks per FHL (2005) Eq. (10)."""
        x = np.asarray(frequency, dtype=np.float64)
        t_x = np.asarray(recency, dtype=np.float64)
        T_arr = np.maximum(np.asarray(T, dtype=np.float64), 1e-4)

        # Avoid division by zero if a is very close to 1.0
        a_eff = self.a if abs(self.a - 1.0) > 1e-4 else 1.0002
        z = t / (self.alpha + T_arr + t)
        hyp_term = hyp2f1(self.r + x, self.b + x, a_eff + self.b + x - 1.0, z)
        # Replace any non-finite hypergeometric values conservatively
        hyp_term = np.where(np.isfinite(hyp_term), hyp_term, 0.0)

        num_factor = (a_eff + self.b + x - 1.0) / (a_eff - 1.0)
        pow_term = np.power((self.alpha + T_arr) / (self.alpha + T_arr + t), self.r + x)
        numerator = num_factor * (1.0 - pow_term * hyp_term)

        p_alive = self.prob_alive(x, t_x, T_arr)
        expected = np.maximum(0.0, numerator * p_alive)
        return np.where(np.isfinite(expected), expected, 0.0)


@dataclass
class GammaGammaModel:
    """Fader-Hardie (2013) Gamma-Gamma monetary value model (with q > 1 constraint)."""

    penalizer_coef: float = 0.01
    p: float = 1.0
    q: float = 2.0
    gamma: float = 100.0
    converged: bool = False

    def fit(self, n_orders: np.ndarray, monetary_value: np.ndarray) -> GammaGammaModel:
        """Fit Gamma-Gamma parameters on repeat customers (n_orders >= 2, monetary_value > 0)."""
        n = np.asarray(n_orders, dtype=np.float64)
        m = np.maximum(np.asarray(monetary_value, dtype=np.float64), 1e-2)

        def neg_ll(params: np.ndarray) -> float:
            lp_p = np.clip(params[0], -8.0, 8.0)
            lp_q_excess = np.clip(params[1], -8.0, 8.0)
            lp_gamma = np.clip(params[2], -8.0, 12.0)

            p = float(np.exp(lp_p))
            q = 1.0 + float(np.exp(lp_q_excess))  # Guarantees q > 1 so E[M] is finite
            gamma = float(np.exp(lp_gamma))

            np_val = n * p
            ll = (
                gammaln(np_val + q)
                - gammaln(np_val)
                - gammaln(q)
                + q * np.log(gamma)
                + (np_val - 1.0) * np.log(m)
                + np_val * np.log(n)
                - (np_val + q) * np.log(gamma + n * m)
            )
            penalty = self.penalizer_coef * float(np.sum(params**2))
            return -float(np.mean(ll)) + penalty

        mean_m = float(np.median(m))
        res = minimize(
            neg_ll,
            x0=np.array([np.log(2.0), np.log(2.0), np.log(max(mean_m, 10.0))]),
            method="L-BFGS-B",
            bounds=[(-8.0, 8.0), (-8.0, 8.0), (-8.0, 12.0)],
            options={"maxiter": 500},
        )
        self.p = float(np.exp(np.clip(res.x[0], -8.0, 8.0)))
        self.q = 1.0 + float(np.exp(np.clip(res.x[1], -8.0, 8.0)))
        self.gamma = float(np.exp(np.clip(res.x[2], -8.0, 12.0)))
        self.converged = bool(res.success)
        return self

    def expected_average_spend(
        self,
        n_orders: np.ndarray,
        monetary_value: np.ndarray,
    ) -> np.ndarray:
        """Conditional expected average order value E[M | n_orders, m]."""
        n = np.asarray(n_orders, dtype=np.float64)
        m = np.maximum(np.asarray(monetary_value, dtype=np.float64), 0.0)
        pop_mean = (self.p * self.gamma) / (self.q - 1.0)
        weight = (n * self.p) / (n * self.p + self.q - 1.0)
        return weight * m + (1.0 - weight) * pop_mean


def assign_rfm_segments(rfm: pd.DataFrame) -> pd.DataFrame:
    """Assign transparent, business-actionable RFM segments keyed on customer_unique_id."""
    out = rfm.copy()
    recency_q33 = float(out["recency_days"].quantile(0.33))
    recency_q67 = float(out["recency_days"].quantile(0.67))
    monetary_q75 = float(out["monetary_brl"].quantile(0.75))

    def _classify(row: pd.Series) -> str:
        freq = row["frequency_orders"]
        rec = row["recency_days"]
        mon = row["monetary_brl"]
        if freq >= 2 and rec <= recency_q33 and mon >= monetary_q75:
            return "Champions"
        if freq >= 2:
            return "Loyal Repeat"
        if mon >= monetary_q75 and rec <= recency_q67:
            return "One-Time High-Value"
        if rec <= recency_q33:
            return "Recent One-Time"
        if rec <= recency_q67:
            return "At-Risk"
        return "Hibernating"

    out["rfm_segment"] = out.apply(_classify, axis=1)
    return out


def compute_cohort_retention(orders_df: pd.DataFrame) -> pd.DataFrame:
    """Compute monthly retention matrix strictly grouped by customer_unique_id."""
    df = orders_df.copy()
    df["order_month"] = pd.to_datetime(df["purchase_ts"]).dt.to_period("M")
    first_month = df.groupby("customer_unique_id")["order_month"].transform("min")
    df["cohort_month"] = first_month
    df["period_number"] = (df["order_month"] - df["cohort_month"]).apply(lambda p: p.n)

    cohort_counts = (
        df.groupby(["cohort_month", "period_number"])["customer_unique_id"]
        .nunique()
        .reset_index(name="active_customers")
    )
    cohort_sizes = (
        cohort_counts[cohort_counts["period_number"] == 0][["cohort_month", "active_customers"]]
        .rename(columns={"active_customers": "cohort_size"})
    )
    merged = cohort_counts.merge(cohort_sizes, on="cohort_month", how="left")
    merged["retention_pct"] = 100.0 * merged["active_customers"] / merged["cohort_size"]
    merged["cohort_month"] = merged["cohort_month"].astype(str)
    return merged


def build_rfm_calibration_summary(
    tx_df: pd.DataFrame,
    cutoff_ts: pd.Timestamp,
) -> pd.DataFrame:
    """Build daily-occasion BG-NBD & Gamma-Gamma summary up to cutoff_ts by customer_unique_id.

    Follows standard Fader-Hardie-Lee (freq='D') convention so same-day split checkouts
    count as a single shopping occasion rather than an artificial t_x = 0 repeat spike.
    """
    cal = tx_df[tx_df["purchase_ts"] <= cutoff_ts].copy()
    cal["tx_day"] = pd.to_datetime(cal["purchase_ts"]).dt.floor("D")
    daily = (
        cal.groupby(["customer_unique_id", "tx_day"])
        .agg(daily_spend=("order_revenue", "sum"))
        .reset_index()
    )
    cutoff_day = pd.Timestamp(cutoff_ts).floor("D")
    grouped = (
        daily.groupby("customer_unique_id")
        .agg(
            total_orders=("tx_day", "nunique"),
            first_purchase=("tx_day", "min"),
            last_purchase=("tx_day", "max"),
            total_spend=("daily_spend", "sum"),
            avg_order_value=("daily_spend", "mean"),
        )
        .reset_index()
    )
    grouped["frequency_repeat"] = np.maximum(0, grouped["total_orders"] - 1)
    grouped["recency_weeks"] = np.maximum(
        0.0,
        (grouped["last_purchase"] - grouped["first_purchase"]).dt.days / 7.0,
    )
    grouped["T_weeks"] = np.maximum(
        1.0 / 7.0,
        (cutoff_day - grouped["first_purchase"]).dt.days / 7.0,
    )
    return grouped


def run_clv_engine(config_path: str | Path | None = None) -> dict[str, Any]:
    """Run RFM segmentation, monthly cohort analysis, and temporal holdout-validated CLV."""
    cfg = load_config(config_path)
    warehouse_db = resolve_path(cfg["paths"]["warehouse_db"])
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(warehouse_db), read_only=True)
    try:
        tx_df = con.execute(
            """
            SELECT
                order_id,
                customer_unique_id,
                order_status,
                purchase_ts,
                GREATEST(total_payment_value, total_price + total_freight, 0.0) AS order_revenue
            FROM fact_orders
            WHERE customer_unique_id IS NOT NULL
              AND purchase_ts IS NOT NULL
              AND order_status NOT IN ('canceled', 'unavailable')
              AND GREATEST(total_payment_value, total_price + total_freight, 0.0) > 0;
            """
        ).fetchdf()
    finally:
        con.close()

    tx_df["purchase_ts"] = pd.to_datetime(tx_df["purchase_ts"])
    max_ts = tx_df["purchase_ts"].max()

    # Full-period RFM keyed strictly on customer_unique_id
    rfm = (
        tx_df.groupby("customer_unique_id")
        .agg(
            last_purchase=("purchase_ts", "max"),
            first_purchase=("purchase_ts", "min"),
            frequency_orders=("order_id", "nunique"),
            monetary_brl=("order_revenue", "sum"),
            avg_order_value_brl=("order_revenue", "mean"),
        )
        .reset_index()
    )
    rfm["recency_days"] = (max_ts - rfm["last_purchase"]).dt.total_seconds() / 86400.0
    rfm = assign_rfm_segments(rfm)

    total_customers = int(len(rfm))
    repeat_customers = int((rfm["frequency_orders"] >= 2).sum())
    repeat_rate_pct = round(100.0 * repeat_customers / max(total_customers, 1), 2)
    total_revenue_brl = float(rfm["monetary_brl"].sum())

    seg_summary_df = (
        rfm.groupby("rfm_segment")
        .agg(
            customers=("customer_unique_id", "count"),
            revenue_brl=("monetary_brl", "sum"),
            avg_spend_brl=("monetary_brl", "mean"),
            avg_orders=("frequency_orders", "mean"),
            avg_recency_days=("recency_days", "mean"),
        )
        .reset_index()
        .sort_values("revenue_brl", ascending=False)
    )
    seg_summary_df["customer_share_pct"] = 100.0 * seg_summary_df["customers"] / total_customers
    seg_summary_df["revenue_share_pct"] = 100.0 * seg_summary_df["revenue_brl"] / total_revenue_brl

    # Monthly cohort retention (customer-weighted across mature cohorts >= 100 buyers)
    cohort_df = compute_cohort_retention(tx_df)
    cohort_df.to_parquet(processed_dir / "cohort_retention.parquet", index=False)
    m1_row = cohort_df[(cohort_df["period_number"] == 1) & (cohort_df["cohort_size"] >= 100)]
    avg_m1_retention_pct = (
        round(
            100.0
            * float(m1_row["active_customers"].sum())
            / max(float(m1_row["cohort_size"].sum()), 1.0),
            2,
        )
        if len(m1_row)
        else 0.0
    )
    m3_row = cohort_df[(cohort_df["period_number"] == 3) & (cohort_df["cohort_size"] >= 100)]
    avg_m3_retention_pct = (
        round(
            100.0
            * float(m3_row["active_customers"].sum())
            / max(float(m3_row["cohort_size"].sum()), 1.0),
            2,
        )
        if len(m3_row)
        else 0.0
    )

    # Temporal calibration/holdout validation for BG-NBD + Gamma-Gamma
    cal_end = pd.Timestamp(cfg["clv"]["calibration_end"]) + pd.Timedelta(hours=23, minutes=59, seconds=59)
    holdout_end = pd.Timestamp(cfg["clv"]["holdout_end"]) + pd.Timedelta(hours=23, minutes=59, seconds=59)
    holdout_weeks = (holdout_end.floor("D") - cal_end.floor("D")).days / 7.0
    penalizer = float(cfg["clv"]["penalizer_coef"])

    cal_summary = build_rfm_calibration_summary(tx_df, cal_end)
    holdout_tx = tx_df[(tx_df["purchase_ts"] > cal_end) & (tx_df["purchase_ts"] <= holdout_end)].copy()
    holdout_tx["tx_day"] = pd.to_datetime(holdout_tx["purchase_ts"]).dt.floor("D")
    holdout_actual = (
        holdout_tx.groupby("customer_unique_id")
        .agg(
            actual_holdout_orders=("tx_day", "nunique"),
            actual_holdout_revenue=("order_revenue", "sum"),
        )
        .reset_index()
    )
    eval_df = cal_summary.merge(holdout_actual, on="customer_unique_id", how="left").fillna(
        {"actual_holdout_orders": 0, "actual_holdout_revenue": 0.0}
    )

    bgnbd_val = BGNBDModel(penalizer_coef=penalizer).fit(
        eval_df["frequency_repeat"].to_numpy(),
        eval_df["recency_weeks"].to_numpy(),
        eval_df["T_weeks"].to_numpy(),
    )
    repeat_cal = eval_df[eval_df["total_orders"] >= 2]
    freq_mon_corr = float(
        repeat_cal["total_orders"].corr(repeat_cal["avg_order_value"])
    ) if len(repeat_cal) > 2 else 0.0

    gg_val = GammaGammaModel(penalizer_coef=penalizer).fit(
        repeat_cal["total_orders"].to_numpy(),
        repeat_cal["avg_order_value"].to_numpy(),
    )

    pred_holdout_orders = bgnbd_val.expected_purchases(
        holdout_weeks,
        eval_df["frequency_repeat"].to_numpy(),
        eval_df["recency_weeks"].to_numpy(),
        eval_df["T_weeks"].to_numpy(),
    )
    pred_holdout_aov = gg_val.expected_average_spend(
        eval_df["total_orders"].to_numpy(),
        eval_df["avg_order_value"].to_numpy(),
    )
    pred_holdout_rev = pred_holdout_orders * pred_holdout_aov

    eval_df["pred_holdout_orders"] = pred_holdout_orders
    eval_df["pred_holdout_revenue"] = pred_holdout_rev

    actual_tot_orders = float(eval_df["actual_holdout_orders"].sum())
    pred_tot_orders = float(eval_df["pred_holdout_orders"].sum())
    actual_tot_rev = float(eval_df["actual_holdout_revenue"].sum())
    pred_tot_rev = float(eval_df["pred_holdout_revenue"].sum())

    # Top-10% predicted CLV revenue capture in holdout vs naive historical spend ranking
    top10_n = max(1, int(0.10 * len(eval_df)))
    clv_top10_rev = float(
        eval_df.sort_values("pred_holdout_revenue", ascending=False)
        .head(top10_n)["actual_holdout_revenue"]
        .sum()
    )
    naive_top10_rev = float(
        eval_df.sort_values("total_spend", ascending=False)
        .head(top10_n)["actual_holdout_revenue"]
        .sum()
    )

    # Full-history BG-NBD + Gamma-Gamma forward 6-month (180-day) CLV scoring
    horizon_days = float(cfg["clv"]["forecast_horizon_days"])
    horizon_weeks = horizon_days / 7.0
    full_summary = build_rfm_calibration_summary(tx_df, max_ts)
    bgnbd_full = BGNBDModel(penalizer_coef=penalizer).fit(
        full_summary["frequency_repeat"].to_numpy(),
        full_summary["recency_weeks"].to_numpy(),
        full_summary["T_weeks"].to_numpy(),
    )
    repeat_full = full_summary[full_summary["total_orders"] >= 2]
    gg_full = GammaGammaModel(penalizer_coef=penalizer).fit(
        repeat_full["total_orders"].to_numpy(),
        repeat_full["avg_order_value"].to_numpy(),
    )

    full_summary["prob_alive"] = bgnbd_full.prob_alive(
        full_summary["frequency_repeat"].to_numpy(),
        full_summary["recency_weeks"].to_numpy(),
        full_summary["T_weeks"].to_numpy(),
    )
    full_summary["pred_orders_180d"] = bgnbd_full.expected_purchases(
        horizon_weeks,
        full_summary["frequency_repeat"].to_numpy(),
        full_summary["recency_weeks"].to_numpy(),
        full_summary["T_weeks"].to_numpy(),
    )
    full_summary["pred_aov_brl"] = gg_full.expected_average_spend(
        full_summary["total_orders"].to_numpy(),
        full_summary["avg_order_value"].to_numpy(),
    )
    full_summary["pred_clv_180d_brl"] = (
        full_summary["pred_orders_180d"] * full_summary["pred_aov_brl"]
    )

    clv_customers = rfm.merge(
        full_summary[
            [
                "customer_unique_id",
                "prob_alive",
                "pred_orders_180d",
                "pred_aov_brl",
                "pred_clv_180d_brl",
            ]
        ],
        on="customer_unique_id",
        how="left",
    )
    clv_customers.to_parquet(processed_dir / "clv_customers.parquet", index=False)
    eval_df.to_parquet(processed_dir / "clv_holdout_eval.parquet", index=False)

    segments_list = [
        {
            "segment": str(r["rfm_segment"]),
            "customers": int(r["customers"]),
            "customer_share_pct": round(float(r["customer_share_pct"]), 2),
            "revenue_brl": round(float(r["revenue_brl"]), 2),
            "revenue_share_pct": round(float(r["revenue_share_pct"]), 2),
            "avg_spend_brl": round(float(r["avg_spend_brl"]), 2),
            "avg_orders": round(float(r["avg_orders"]), 2),
        }
        for _, r in seg_summary_df.iterrows()
    ]

    clv_metrics: dict[str, Any] = {
        "customer_key": "customer_unique_id",
        "total_unique_customers": total_customers,
        "repeat_customers": repeat_customers,
        "repeat_customer_rate_pct": repeat_rate_pct,
        "total_realized_revenue_brl": round(total_revenue_brl, 2),
        "avg_customer_ltv_realized_brl": round(total_revenue_brl / max(total_customers, 1), 2),
        "cohort_avg_m1_retention_pct": avg_m1_retention_pct,
        "cohort_avg_m3_retention_pct": avg_m3_retention_pct,
        "rfm_segments": segments_list,
        "holdout_validation": {
            "calibration_end": str(cfg["clv"]["calibration_end"]),
            "holdout_end": str(cfg["clv"]["holdout_end"]),
            "calibration_customers": int(len(eval_df)),
            "calibration_repeat_customers": int(len(repeat_cal)),
            "freq_monetary_corr": round(freq_mon_corr, 4),
            "bgnbd_converged": bgnbd_val.converged,
            "gg_converged": gg_val.converged,
            "bgnbd_params": {
                "r": round(bgnbd_val.r, 4),
                "alpha": round(bgnbd_val.alpha, 4),
                "a": round(bgnbd_val.a, 4),
                "b": round(bgnbd_val.b, 4),
            },
            "gg_params": {
                "p": round(gg_val.p, 4),
                "q": round(gg_val.q, 4),
                "gamma": round(gg_val.gamma, 4),
            },
            "actual_holdout_orders": int(round(actual_tot_orders)),
            "predicted_holdout_orders": round(pred_tot_orders, 1),
            "orders_aggregate_bias_pct": round(
                100.0 * (pred_tot_orders - actual_tot_orders) / max(actual_tot_orders, 1.0), 2
            ),
            "actual_holdout_revenue_brl": round(actual_tot_rev, 2),
            "predicted_holdout_revenue_brl": round(pred_tot_rev, 2),
            "revenue_aggregate_bias_pct": round(
                100.0 * (pred_tot_rev - actual_tot_rev) / max(actual_tot_rev, 1.0), 2
            ),
            "customer_mae_revenue_brl": round(
                float(np.mean(np.abs(eval_df["actual_holdout_revenue"] - eval_df["pred_holdout_revenue"]))),
                2,
            ),
            "customer_rmse_revenue_brl": round(
                float(np.sqrt(np.mean((eval_df["actual_holdout_revenue"] - eval_df["pred_holdout_revenue"]) ** 2))),
                2,
            ),
            "top10_clv_capture_share_pct": round(
                100.0 * clv_top10_rev / max(actual_tot_rev, 1.0), 2
            ),
            "top10_naive_spend_capture_share_pct": round(
                100.0 * naive_top10_rev / max(actual_tot_rev, 1.0), 2
            ),
        },
        "forward_180d_projection": {
            "horizon_days": int(horizon_days),
            "projected_total_180d_revenue_brl": round(float(clv_customers["pred_clv_180d_brl"].sum()), 2),
            "avg_pred_180d_clv_brl": round(float(clv_customers["pred_clv_180d_brl"].mean()), 2),
            "avg_prob_alive": round(float(clv_customers["prob_alive"].mean()), 4),
        },
    }

    update_metrics_summary("clv", clv_metrics, cfg["paths"]["metrics_summary_path"])
    logger.info(
        "CLV Engine complete | UniqueCustomers=%d | RepeatRate=%.2f%% | HoldoutActualRev=R$%.2f vs Pred=R$%.2f",
        total_customers,
        repeat_rate_pct,
        actual_tot_rev,
        pred_tot_rev,
    )
    return clv_metrics


if __name__ == "__main__":
    run_clv_engine()

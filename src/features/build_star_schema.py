"""Build DuckDB Star Schema and strictly pre-dispatch anti-leakage order feature mart."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import polars as pl

from src.data.validate import CATEGORY_TRANSLATION_FALLBACK
from src.utils.config import load_config, resolve_path, update_metrics_summary

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Explicit allow-list of pre-dispatch features (ZERO post-dispatch or target columns)
PRE_DISPATCH_NUMERIC_FEATURES: list[str] = [
    "total_price",
    "total_freight",
    "freight_to_price_ratio",
    "total_payment_value",
    "payment_to_price_ratio",
    "n_items",
    "n_unique_products",
    "n_unique_sellers",
    "payment_installments",
    "n_payment_types",
    "estimated_lead_time_days",
    "approval_lag_hours",
    "total_weight_g",
    "total_volume_cm3",
    "avg_photos_qty",
    "avg_desc_length",
    "haversine_km",
    "geo_missing_flag",
    "is_cross_state",
    "purchase_dow",
    "purchase_hour",
    "purchase_month",
    "is_weekend",
    "seller_hist_orders",
    "seller_hist_late_rate_smoothed",
    "seller_hist_avg_delay_days",
    "seller_hist_review_orders",
    "seller_hist_bad_review_rate_smoothed",
]

PRE_DISPATCH_CATEGORICAL_FEATURES: list[str] = [
    "primary_category_en",
    "primary_payment_type",
    "customer_state",
    "seller_state",
]

PRE_DISPATCH_FEATURES: list[str] = (
    PRE_DISPATCH_NUMERIC_FEATURES + PRE_DISPATCH_CATEGORICAL_FEATURES
)

FORBIDDEN_POST_DISPATCH_COLUMNS: set[str] = {
    "order_status",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "review_score",
    "review_comment_title",
    "review_comment_message",
    "review_creation_date",
    "review_answer_timestamp",
    "actual_delivery_days",
    "delivery_delay_days",
    "is_late_delivery",
    "is_bad_review",
}


def compute_haversine_km(
    lat1: np.ndarray,
    lon1: np.ndarray,
    lat2: np.ndarray,
    lon2: np.ndarray,
) -> np.ndarray:
    """Vectorized Haversine distance in kilometers; returns NaN where coordinates are missing."""
    r_earth_km = 6371.0
    lat1_r = np.radians(lat1)
    lon1_r = np.radians(lon1)
    lat2_r = np.radians(lat2)
    lon2_r = np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return r_earth_km * c


def compute_asof_seller_history(
    df: pd.DataFrame,
    prior_weight: float,
    train_end: pd.Timestamp,
) -> pd.DataFrame:
    """Compute strict as-of seller delivery and review history without temporal leakage.

    An order j of seller s contributes to order i's historical features at t_i = purchase_ts_i
    ONLY IF order j's outcome was already observable strictly before t_i:
      - Delivery history: COALESCE(delivered_ts_j, estimated_ts_j) < purchase_ts_i
      - Review history: review_answer_ts_j < purchase_ts_i
    Global Bayesian smoothing priors are computed strictly on Train (< train_end).
    """
    out = df.copy()
    n = len(out)

    purchase_ns = pd.to_datetime(out["purchase_ts"]).astype("datetime64[ns]").astype("int64").to_numpy()
    train_mask = pd.to_datetime(out["purchase_ts"]) < train_end

    # Observable delivery outcome per order
    obs_deliv_ts = pd.to_datetime(out["delivered_ts"]).fillna(pd.to_datetime(out["estimated_ts"]))
    obs_deliv_ns = obs_deliv_ts.astype("datetime64[ns]").astype("int64").to_numpy()
    is_late = np.where(
        out["delivered_ts"].notna(),
        (out["delivered_ts"] > out["estimated_ts"]).astype(float),
        np.where(out["order_status"].isin(["canceled", "unavailable"]), 0.0, 1.0),
    )
    delay_days = np.where(
        out["delivered_ts"].notna(),
        np.maximum(
            0.0,
            (
                pd.to_datetime(out["delivered_ts"]) - pd.to_datetime(out["estimated_ts"])
            ).dt.total_seconds()
            / 86400.0,
        ),
        0.0,
    )

    # Train-only priors to avoid peeking at future test rates
    train_deliv_mask = train_mask.to_numpy() & out["delivered_ts"].notna().to_numpy()
    prior_late_rate = (
        float(is_late[train_deliv_mask].mean()) if train_deliv_mask.any() else 0.07
    )

    has_review = out["review_score"].notna() & out["review_answer_ts"].notna()
    obs_rev_dt = pd.to_datetime(out["review_answer_ts"]).astype("datetime64[ns]")
    obs_rev_ns = np.where(has_review.to_numpy(), obs_rev_dt.astype("int64").to_numpy(), np.iinfo(np.int64).max)
    is_bad_rev = (out["review_score"].fillna(5).astype(float) <= 2).astype(float).to_numpy()

    train_rev_mask = train_mask.to_numpy() & has_review.to_numpy()
    prior_bad_rev_rate = (
        float(is_bad_rev[train_rev_mask].mean()) if train_rev_mask.any() else 0.14
    )

    hist_orders = np.zeros(n, dtype=np.int32)
    hist_late_sum = np.zeros(n, dtype=np.float64)
    hist_delay_sum = np.zeros(n, dtype=np.float64)
    hist_rev_orders = np.zeros(n, dtype=np.int32)
    hist_bad_rev_sum = np.zeros(n, dtype=np.float64)

    seller_series = out["primary_seller_id"].fillna("__MISSING__")
    for seller_id, idx_arr in seller_series.groupby(seller_series).indices.items():
        if seller_id == "__MISSING__":
            continue
        idx = np.asarray(idx_arr, dtype=np.int64)
        q_ts = purchase_ns[idx]

        # Delivery timeline for this seller
        d_ts = obs_deliv_ns[idx]
        d_order = np.argsort(d_ts, kind="mergesort")
        d_sorted = d_ts[d_order]
        late_pref = np.concatenate([[0.0], np.cumsum(is_late[idx][d_order])])
        delay_pref = np.concatenate([[0.0], np.cumsum(delay_days[idx][d_order])])

        pos_d = np.searchsorted(d_sorted, q_ts, side="left")
        hist_orders[idx] = pos_d
        hist_late_sum[idx] = late_pref[pos_d]
        hist_delay_sum[idx] = delay_pref[pos_d]

        # Review timeline for this seller (only rows with valid review_answer_ts)
        rev_valid = has_review.to_numpy()[idx]
        if rev_valid.any():
            r_idx = idx[rev_valid]
            r_ts = obs_rev_ns[r_idx]
            r_order = np.argsort(r_ts, kind="mergesort")
            r_sorted = r_ts[r_order]
            bad_pref = np.concatenate([[0.0], np.cumsum(is_bad_rev[r_idx][r_order])])

            pos_r = np.searchsorted(r_sorted, q_ts, side="left")
            hist_rev_orders[idx] = pos_r
            hist_bad_rev_sum[idx] = bad_pref[pos_r]

    out["seller_hist_orders"] = hist_orders
    out["seller_hist_late_rate_smoothed"] = (
        hist_late_sum + prior_weight * prior_late_rate
    ) / (hist_orders + prior_weight)
    out["seller_hist_avg_delay_days"] = np.where(
        hist_orders > 0, hist_delay_sum / np.maximum(hist_orders, 1), 0.0
    )
    out["seller_hist_review_orders"] = hist_rev_orders
    out["seller_hist_bad_review_rate_smoothed"] = (
        hist_bad_rev_sum + prior_weight * prior_bad_rev_rate
    ) / (hist_rev_orders + prior_weight)
    out.attrs["prior_late_rate_train"] = prior_late_rate
    out.attrs["prior_bad_review_rate_train"] = prior_bad_rev_rate
    return out


def build_warehouse_and_features(config_path: str | Path | None = None) -> dict[str, Any]:
    """Build DuckDB Star Schema and export strictly pre-dispatch mart_order_risk_features."""
    cfg = load_config(config_path)
    parquet_dir = resolve_path(cfg["paths"]["parquet_dir"])
    warehouse_db = resolve_path(cfg["paths"]["warehouse_db"])
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    warehouse_db.parent.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Deduplicate geolocation with Polars first for clean Brazil median coordinates
    geo_df = pl.read_parquet(parquet_dir / "geolocation.parquet")
    geo_clean = (
        geo_df.filter(
            pl.col("geolocation_lat").is_between(-34.0, 6.0)
            & pl.col("geolocation_lng").is_between(-74.0, -34.0)
        )
        .group_by("geolocation_zip_code_prefix")
        .agg(
            pl.col("geolocation_lat").median().alias("lat"),
            pl.col("geolocation_lng").median().alias("lng"),
            pl.col("geolocation_city").first().alias("city"),
            pl.col("geolocation_state").first().alias("state"),
            pl.len().alias("geo_point_count"),
        )
    )

    # Prepare category-enriched products table
    products_df = pl.read_parquet(parquet_dir / "products.parquet")
    cat_trans_df = pl.read_parquet(parquet_dir / "category_translation.parquet")
    fallback_df = pl.DataFrame(
        {
            "product_category_name": list(CATEGORY_TRANSLATION_FALLBACK.keys()),
            "fallback_en": list(CATEGORY_TRANSLATION_FALLBACK.values()),
        }
    )
    dim_products_pl = (
        products_df.join(cat_trans_df, on="product_category_name", how="left")
        .join(fallback_df, on="product_category_name", how="left")
        .with_columns(
            pl.coalesce(
                [
                    pl.col("product_category_name_english"),
                    pl.col("fallback_en"),
                    pl.lit("unknown"),
                ]
            ).alias("product_category_name_english"),
            (
                pl.col("product_length_cm").fill_null(0.0)
                * pl.col("product_height_cm").fill_null(0.0)
                * pl.col("product_width_cm").fill_null(0.0)
            ).alias("product_volume_cm3"),
        )
        .drop("fallback_en")
    )

    if warehouse_db.exists():
        warehouse_db.unlink()

    con = duckdb.connect(str(warehouse_db))
    try:
        con.register("geo_clean_rel", geo_clean)
        con.register("dim_products_rel", dim_products_pl)

        con.execute("CREATE TABLE dim_geolocation AS SELECT * FROM geo_clean_rel;")
        con.execute("CREATE TABLE dim_products AS SELECT * FROM dim_products_rel;")

        con.execute(
            f"""
            CREATE TABLE dim_customers AS
            SELECT
                c.customer_id,
                c.customer_unique_id,
                c.customer_zip_code_prefix,
                c.customer_city,
                c.customer_state,
                g.lat AS customer_lat,
                g.lng AS customer_lng
            FROM read_parquet('{(parquet_dir / "customers.parquet").as_posix()}') c
            LEFT JOIN dim_geolocation g
                ON c.customer_zip_code_prefix = g.geolocation_zip_code_prefix;
            """
        )

        con.execute(
            f"""
            CREATE TABLE dim_sellers AS
            SELECT
                s.seller_id,
                s.seller_zip_code_prefix,
                s.seller_city,
                s.seller_state,
                g.lat AS seller_lat,
                g.lng AS seller_lng
            FROM read_parquet('{(parquet_dir / "sellers.parquet").as_posix()}') s
            LEFT JOIN dim_geolocation g
                ON s.seller_zip_code_prefix = g.geolocation_zip_code_prefix;
            """
        )

        con.execute(
            f"""
            CREATE TABLE dim_reviews AS
            WITH ranked AS (
                SELECT
                    review_id,
                    order_id,
                    CAST(review_score AS INTEGER) AS review_score,
                    review_comment_title,
                    review_comment_message,
                    TRY_CAST(review_creation_date AS TIMESTAMP) AS review_creation_ts,
                    TRY_CAST(review_answer_timestamp AS TIMESTAMP) AS review_answer_ts,
                    ROW_NUMBER() OVER (
                        PARTITION BY order_id
                        ORDER BY TRY_CAST(review_creation_date AS TIMESTAMP) ASC NULLS LAST, review_id ASC
                    ) AS rn
                FROM read_parquet('{(parquet_dir / "order_reviews.parquet").as_posix()}')
            )
            SELECT
                review_id,
                order_id,
                review_score,
                review_comment_title,
                review_comment_message,
                review_creation_ts,
                review_answer_ts
            FROM ranked
            WHERE rn = 1;
            """
        )

        con.execute(
            f"""
            CREATE TABLE fact_orders AS
            WITH item_agg AS (
                SELECT
                    oi.order_id,
                    COUNT(*) AS n_items,
                    COUNT(DISTINCT oi.product_id) AS n_unique_products,
                    COUNT(DISTINCT oi.seller_id) AS n_unique_sellers,
                    SUM(oi.price) AS total_price,
                    SUM(oi.freight_value) AS total_freight,
                    SUM(COALESCE(dp.product_weight_g, 0.0)) AS total_weight_g,
                    SUM(COALESCE(dp.product_volume_cm3, 0.0)) AS total_volume_cm3,
                    AVG(COALESCE(dp.product_photos_qty, 0.0)) AS avg_photos_qty,
                    AVG(COALESCE(dp.product_description_lenght, 0.0)) AS avg_desc_length,
                    FIRST(oi.product_id ORDER BY oi.price DESC, oi.order_item_id ASC) AS primary_product_id,
                    FIRST(oi.seller_id ORDER BY oi.price DESC, oi.order_item_id ASC) AS primary_seller_id,
                    FIRST(dp.product_category_name_english ORDER BY oi.price DESC, oi.order_item_id ASC) AS primary_category_en
                FROM read_parquet('{(parquet_dir / "order_items.parquet").as_posix()}') oi
                LEFT JOIN dim_products dp ON oi.product_id = dp.product_id
                GROUP BY oi.order_id
            ),
            pay_agg AS (
                SELECT
                    order_id,
                    SUM(payment_value) AS total_payment_value,
                    MAX(payment_installments) AS payment_installments,
                    COUNT(DISTINCT payment_type) AS n_payment_types,
                    FIRST(payment_type ORDER BY payment_value DESC, payment_sequential ASC) AS primary_payment_type
                FROM read_parquet('{(parquet_dir / "order_payments.parquet").as_posix()}')
                GROUP BY order_id
            )
            SELECT
                o.order_id,
                o.customer_id,
                dc.customer_unique_id,
                o.order_status,
                TRY_CAST(o.order_purchase_timestamp AS TIMESTAMP) AS purchase_ts,
                TRY_CAST(o.order_approved_at AS TIMESTAMP) AS approved_ts,
                TRY_CAST(o.order_delivered_carrier_date AS TIMESTAMP) AS carrier_ts,
                TRY_CAST(o.order_delivered_customer_date AS TIMESTAMP) AS delivered_ts,
                TRY_CAST(o.order_estimated_delivery_date AS TIMESTAMP) AS estimated_ts,
                ia.primary_product_id,
                ia.primary_seller_id,
                COALESCE(ia.primary_category_en, 'unknown') AS primary_category_en,
                COALESCE(ia.n_items, 0) AS n_items,
                COALESCE(ia.n_unique_products, 0) AS n_unique_products,
                COALESCE(ia.n_unique_sellers, 0) AS n_unique_sellers,
                COALESCE(ia.total_price, 0.0) AS total_price,
                COALESCE(ia.total_freight, 0.0) AS total_freight,
                COALESCE(ia.total_weight_g, 0.0) AS total_weight_g,
                COALESCE(ia.total_volume_cm3, 0.0) AS total_volume_cm3,
                COALESCE(ia.avg_photos_qty, 0.0) AS avg_photos_qty,
                COALESCE(ia.avg_desc_length, 0.0) AS avg_desc_length,
                COALESCE(pa.total_payment_value, 0.0) AS total_payment_value,
                COALESCE(pa.payment_installments, 1) AS payment_installments,
                COALESCE(pa.n_payment_types, 1) AS n_payment_types,
                COALESCE(pa.primary_payment_type, 'unknown') AS primary_payment_type,
                dc.customer_state,
                dc.customer_lat,
                dc.customer_lng,
                ds.seller_state,
                ds.seller_lat,
                ds.seller_lng,
                dr.review_score,
                dr.review_answer_ts
            FROM read_parquet('{(parquet_dir / "orders.parquet").as_posix()}') o
            LEFT JOIN dim_customers dc ON o.customer_id = dc.customer_id
            LEFT JOIN item_agg ia ON o.order_id = ia.order_id
            LEFT JOIN pay_agg pa ON o.order_id = pa.order_id
            LEFT JOIN dim_sellers ds ON ia.primary_seller_id = ds.seller_id
            LEFT JOIN dim_reviews dr ON o.order_id = dr.order_id;
            """
        )

        # Pull fact_orders into pandas to compute vectorized domain + strict as-of seller history
        fact_pdf = con.execute("SELECT * FROM fact_orders").fetchdf()

        # Table counts for warehouse summary
        table_counts = {}
        for tbl in [
            "dim_geolocation",
            "dim_customers",
            "dim_sellers",
            "dim_products",
            "dim_reviews",
            "fact_orders",
        ]:
            table_counts[tbl] = int(con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
    finally:
        con.close()

    # Vectorized domain features (strictly pre-dispatch)
    fact_pdf["freight_to_price_ratio"] = np.where(
        fact_pdf["total_price"] > 0,
        fact_pdf["total_freight"] / np.maximum(fact_pdf["total_price"], 1.0),
        0.0,
    )
    fact_pdf["payment_to_price_ratio"] = np.where(
        fact_pdf["total_price"] > 0,
        fact_pdf["total_payment_value"] / np.maximum(fact_pdf["total_price"], 1.0),
        1.0,
    )
    fact_pdf["estimated_lead_time_days"] = np.maximum(
        0.0,
        (
            pd.to_datetime(fact_pdf["estimated_ts"]) - pd.to_datetime(fact_pdf["purchase_ts"])
        ).dt.total_seconds()
        / 86400.0,
    )
    approval_lag = (
        pd.to_datetime(fact_pdf["approved_ts"]) - pd.to_datetime(fact_pdf["purchase_ts"])
    ).dt.total_seconds() / 3600.0
    fact_pdf["approval_lag_hours"] = np.maximum(0.0, approval_lag.fillna(0.0))

    raw_haversine = compute_haversine_km(
        fact_pdf["customer_lat"].to_numpy(dtype=float),
        fact_pdf["customer_lng"].to_numpy(dtype=float),
        fact_pdf["seller_lat"].to_numpy(dtype=float),
        fact_pdf["seller_lng"].to_numpy(dtype=float),
    )
    fact_pdf["geo_missing_flag"] = np.isnan(raw_haversine).astype(int)
    median_dist = float(np.nanmedian(raw_haversine))
    fact_pdf["haversine_km"] = np.where(np.isnan(raw_haversine), median_dist, raw_haversine)
    fact_pdf["is_cross_state"] = (
        fact_pdf["customer_state"].fillna("") != fact_pdf["seller_state"].fillna("")
    ).astype(int)
    fact_pdf["seller_state"] = fact_pdf["seller_state"].fillna("unknown")
    fact_pdf["customer_state"] = fact_pdf["customer_state"].fillna("unknown")

    pts = pd.to_datetime(fact_pdf["purchase_ts"])
    fact_pdf["purchase_dow"] = pts.dt.day_of_week.astype(int)
    fact_pdf["purchase_hour"] = pts.dt.hour.astype(int)
    fact_pdf["purchase_month"] = pts.dt.month.astype(int)
    fact_pdf["is_weekend"] = (fact_pdf["purchase_dow"] >= 5).astype(int)

    train_end = pd.Timestamp(cfg["temporal_splits"]["train_end"])
    prior_weight = float(cfg["risk_model"]["seller_prior_weight"])
    mart_pdf = compute_asof_seller_history(fact_pdf, prior_weight=prior_weight, train_end=train_end)

    # Keep identifier, timestamps, target metadata, and strictly pre-dispatch features
    keep_cols = (
        [
            "order_id",
            "customer_id",
            "customer_unique_id",
            "primary_seller_id",
            "order_status",
            "purchase_ts",
            "review_score",
        ]
        + PRE_DISPATCH_FEATURES
    )
    mart_clean = mart_pdf[keep_cols].copy()
    mart_clean["review_score"] = pd.to_numeric(mart_clean["review_score"], errors="coerce")
    mart_clean["is_bad_review"] = np.where(
        mart_clean["review_score"].notna(),
        (mart_clean["review_score"].fillna(5) <= cfg["risk_model"]["bad_review_threshold"]).astype(float),
        np.nan,
    )

    mart_path = processed_dir / "mart_order_risk_features.parquet"
    mart_clean.to_parquet(mart_path, index=False)

    # Also store mart inside DuckDB for unified SQL access
    con = duckdb.connect(str(warehouse_db))
    try:
        con.register("mart_rel", mart_clean)
        con.execute("CREATE OR REPLACE TABLE mart_order_risk_features AS SELECT * FROM mart_rel;")
    finally:
        con.close()

    summary = {
        "duckdb_path": str(cfg["paths"]["warehouse_db"]),
        "star_schema_table_counts": table_counts,
        "geolocation_dedup_zips": table_counts["dim_geolocation"],
        "mart_rows": int(len(mart_clean)),
        "reviewed_orders": int(mart_clean["review_score"].notna().sum()),
        "bad_review_orders": int((mart_clean["review_score"] <= 2).sum()),
        "median_haversine_km": round(median_dist, 2),
        "geo_missing_orders": int(mart_clean["geo_missing_flag"].sum()),
        "pre_dispatch_feature_count": len(PRE_DISPATCH_FEATURES),
    }
    update_metrics_summary("warehouse", summary, cfg["paths"]["metrics_summary_path"])
    logger.info(
        "Warehouse built: fact_orders=%d, dim_geolocation=%d zips, reviewed_orders=%d",
        table_counts["fact_orders"],
        table_counts["dim_geolocation"],
        summary["reviewed_orders"],
    )
    return summary


if __name__ == "__main__":
    build_warehouse_and_features()

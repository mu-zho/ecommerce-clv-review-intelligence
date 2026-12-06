"""Pandera schema validation and data quality anomaly auditing for Olist Parquet tables."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import polars as pl
from pandera.pandas import Check, Column, DataFrameSchema

from src.utils.config import (
    load_config,
    resolve_path,
    update_metrics_summary,
    write_json_atomic,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Known Olist categories absent from product_category_name_translation.csv
CATEGORY_TRANSLATION_FALLBACK: dict[str, str] = {
    "pc_gamer": "pc_gamer",
    "portateis_cozinha_e_preparadores_de_alimentos": "small_kitchen_appliances",
}


def build_schemas() -> dict[str, DataFrameSchema]:
    """Return Pandera validation schemas for the core Olist relational tables."""
    return {
        "orders": DataFrameSchema(
            {
                "order_id": Column(str, nullable=False, unique=True),
                "customer_id": Column(str, nullable=False, unique=True),
                "order_status": Column(str, nullable=False),
                "order_purchase_timestamp": Column(str, nullable=False),
            },
            coerce=False,
        ),
        "customers": DataFrameSchema(
            {
                "customer_id": Column(str, nullable=False, unique=True),
                "customer_unique_id": Column(str, nullable=False),
                "customer_state": Column(str, nullable=False, checks=Check.str_length(2, 2)),
            },
            coerce=False,
        ),
        "order_items": DataFrameSchema(
            {
                "order_id": Column(str, nullable=False),
                "order_item_id": Column(int, nullable=False, checks=Check.ge(1)),
                "product_id": Column(str, nullable=False),
                "seller_id": Column(str, nullable=False),
                "price": Column(float, nullable=False, checks=Check.ge(0.0)),
                "freight_value": Column(float, nullable=False, checks=Check.ge(0.0)),
            },
            coerce=True,
        ),
        "order_payments": DataFrameSchema(
            {
                "order_id": Column(str, nullable=False),
                "payment_sequential": Column(int, nullable=False, checks=Check.ge(1)),
                "payment_type": Column(str, nullable=False),
                "payment_installments": Column(int, nullable=False, checks=Check.ge(0)),
                "payment_value": Column(float, nullable=False, checks=Check.ge(0.0)),
            },
            coerce=True,
        ),
        "order_reviews": DataFrameSchema(
            {
                "review_id": Column(str, nullable=False),
                "order_id": Column(str, nullable=False),
                "review_score": Column(int, nullable=False, checks=Check.in_range(1, 5)),
            },
            coerce=True,
        ),
        "products": DataFrameSchema(
            {
                "product_id": Column(str, nullable=False, unique=True),
            },
            coerce=False,
        ),
        "sellers": DataFrameSchema(
            {
                "seller_id": Column(str, nullable=False, unique=True),
                "seller_state": Column(str, nullable=False, checks=Check.str_length(2, 2)),
            },
            coerce=False,
        ),
        "category_translation": DataFrameSchema(
            {
                "product_category_name": Column(str, nullable=False, unique=True),
                "product_category_name_english": Column(str, nullable=False),
            },
            coerce=False,
        ),
    }


def run_validation(config_path: str | Path | None = None) -> dict[str, Any]:
    """Validate all Olist Parquet tables with Pandera and audit relational/timestamp anomalies."""
    cfg = load_config(config_path)
    parquet_dir = resolve_path(cfg["paths"]["parquet_dir"])

    tables = {
        name: pl.read_parquet(parquet_dir / f"{name}.parquet")
        for name in [
            "orders",
            "customers",
            "order_items",
            "order_payments",
            "order_reviews",
            "products",
            "sellers",
            "geolocation",
            "category_translation",
        ]
    }

    schemas = build_schemas()
    pandera_results: dict[str, str] = {}
    for name, schema in schemas.items():
        pdf = tables[name].to_pandas()
        schema.validate(pdf, lazy=True)
        pandera_results[name] = "passed"
        logger.info("Pandera schema check PASSED for %s (%d rows)", name, len(pdf))

    orders = tables["orders"].with_columns(
        pl.col("order_purchase_timestamp").str.to_datetime(strict=False).alias("purchase_ts"),
        pl.col("order_approved_at").str.to_datetime(strict=False).alias("approved_ts"),
        pl.col("order_delivered_carrier_date").str.to_datetime(strict=False).alias("carrier_ts"),
        pl.col("order_delivered_customer_date").str.to_datetime(strict=False).alias("delivered_ts"),
        pl.col("order_estimated_delivery_date").str.to_datetime(strict=False).alias("estimated_ts"),
    )
    customers = tables["customers"]
    reviews = tables["order_reviews"]
    products = tables["products"]
    cat_map = tables["category_translation"]
    geo = tables["geolocation"]

    duplicate_order_ids = int(orders.height - orders["order_id"].n_unique())
    unique_customer_ids = int(customers["customer_id"].n_unique())
    unique_customer_unique_ids = int(customers["customer_unique_id"].n_unique())
    repeat_ratio_raw = round(unique_customer_ids / max(unique_customer_unique_ids, 1), 4)

    joined_cust = orders.join(customers.select(["customer_id", "customer_unique_id"]), on="customer_id", how="left")
    unmatched_customer_joins = int(joined_cust["customer_unique_id"].null_count())
    customer_join_integrity_pct = round(100.0 * (1.0 - unmatched_customer_joins / max(orders.height, 1)), 4)

    # Timestamp anomaly checks
    delivered_before_purchase = int(
        orders.filter(pl.col("delivered_ts").is_not_null() & (pl.col("delivered_ts") < pl.col("purchase_ts"))).height
    )
    approved_before_purchase = int(
        orders.filter(pl.col("approved_ts").is_not_null() & (pl.col("approved_ts") < pl.col("purchase_ts"))).height
    )
    delivered_before_carrier = int(
        orders.filter(
            pl.col("delivered_ts").is_not_null()
            & pl.col("carrier_ts").is_not_null()
            & (pl.col("delivered_ts") < pl.col("carrier_ts"))
        ).height
    )
    carrier_before_purchase = int(
        orders.filter(pl.col("carrier_ts").is_not_null() & (pl.col("carrier_ts") < pl.col("purchase_ts"))).height
    )

    # Review uniqueness / multi-review check
    total_review_rows = int(reviews.height)
    unique_reviewed_orders = int(reviews["order_id"].n_unique())
    multi_review_extra_rows = total_review_rows - unique_reviewed_orders
    duplicate_review_ids = int(reviews.height - reviews["review_id"].n_unique())

    # Category translation coverage
    prod_joined = products.join(cat_map, on="product_category_name", how="left")
    null_pt_categories = int(products.filter(pl.col("product_category_name").is_null()).height)
    untranslated_non_null = (
        prod_joined.filter(
            pl.col("product_category_name").is_not_null()
            & pl.col("product_category_name_english").is_null()
        )["product_category_name"]
        .unique()
        .to_list()
    )
    fallback_covered = [c for c in untranslated_non_null if c in CATEGORY_TRANSLATION_FALLBACK]

    # Geolocation stats
    geo_raw_rows = int(geo.height)
    geo_unique_zips = int(geo["geolocation_zip_code_prefix"].n_unique())
    geo_out_of_brazil_bounds = int(
        geo.filter(
            (pl.col("geolocation_lat") < -34.0)
            | (pl.col("geolocation_lat") > 6.0)
            | (pl.col("geolocation_lng") < -74.0)
            | (pl.col("geolocation_lng") > -34.0)
        ).height
    )

    audit: dict[str, Any] = {
        "pandera_validation": pandera_results,
        "orders_total": int(orders.height),
        "duplicate_order_ids": duplicate_order_ids,
        "unique_customer_ids": unique_customer_ids,
        "unique_customer_unique_ids": unique_customer_unique_ids,
        "orders_per_unique_customer_avg": repeat_ratio_raw,
        "customer_join_integrity_pct": customer_join_integrity_pct,
        "unmatched_customer_joins": unmatched_customer_joins,
        "timestamp_anomalies": {
            "delivered_before_purchase": delivered_before_purchase,
            "approved_before_purchase": approved_before_purchase,
            "delivered_before_carrier": delivered_before_carrier,
            "carrier_before_purchase": carrier_before_purchase,
        },
        "reviews_audit": {
            "total_review_rows": total_review_rows,
            "unique_reviewed_orders": unique_reviewed_orders,
            "extra_multi_review_rows": multi_review_extra_rows,
            "duplicate_review_ids": duplicate_review_ids,
        },
        "products_category_audit": {
            "total_products": int(products.height),
            "null_portuguese_category_products": null_pt_categories,
            "untranslated_in_csv_categories": untranslated_non_null,
            "resolved_via_explicit_fallback": fallback_covered,
        },
        "geolocation_audit": {
            "raw_rows": geo_raw_rows,
            "unique_zip_prefixes": geo_unique_zips,
            "out_of_brazil_bounds_rows": geo_out_of_brazil_bounds,
        },
    }

    audit_path = resolve_path(cfg["paths"]["data_quality_audit_path"])
    write_json_atomic(audit_path, audit)
    update_metrics_summary("data_quality", audit, cfg["paths"]["metrics_summary_path"])
    logger.info(
        "Data quality audit saved to %s | Orders=%d, UniqueCustomers=%d, JoinIntegrity=%.2f%%",
        audit_path,
        audit["orders_total"],
        audit["unique_customer_unique_ids"],
        audit["customer_join_integrity_pct"],
    )
    return audit


if __name__ == "__main__":
    run_validation()

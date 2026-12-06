"""Tests for Pandera schema contracts, bundled demo artifacts, and DuckDB warehouse quality."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import pandera.errors
import polars as pl
import pytest

from src.data.ingest import OLIST_CSV_FILES
from src.data.validate import build_schemas
from src.utils.config import load_config, resolve_path

CFG = load_config()
PARQUET_DIR = resolve_path(CFG["paths"]["parquet_dir"])
WAREHOUSE_DB = resolve_path(CFG["paths"]["warehouse_db"])
DATA_EXISTS = (PARQUET_DIR / "orders.parquet").exists() and WAREHOUSE_DB.exists()


def test_warehouse_path_configured() -> None:
    assert isinstance(Path(CFG["paths"]["warehouse_db"]), Path)


def test_pandera_contracts_accept_valid_and_reject_invalid_rows() -> None:
    schemas = build_schemas()

    valid_orders = pd.DataFrame(
        {
            "order_id": ["ord_1", "ord_2"],
            "customer_id": ["cust_1", "cust_2"],
            "order_status": ["delivered", "shipped"],
            "order_purchase_timestamp": ["2018-05-01 10:00:00", "2018-05-02 11:00:00"],
        }
    )
    assert len(schemas["orders"].validate(valid_orders)) == 2

    dup_orders = pd.concat([valid_orders.iloc[[0]], valid_orders.iloc[[0]]], ignore_index=True)
    with pytest.raises(pandera.errors.SchemaError):
        schemas["orders"].validate(dup_orders)

    bad_reviews = pd.DataFrame(
        {"review_id": ["rev_1"], "order_id": ["ord_1"], "review_score": [6]}
    )
    with pytest.raises(pandera.errors.SchemaError):
        schemas["order_reviews"].validate(bad_reviews)

    valid_customers = pd.DataFrame(
        {
            "customer_id": ["c1"],
            "customer_unique_id": ["cu1"],
            "customer_state": ["SP"],
        }
    )
    assert len(schemas["customers"].validate(valid_customers)) == 1


def test_bundled_demo_artifacts_integrity() -> None:
    demo_dir = resolve_path("app/data")
    expected_files = [
        "cohort_retention.parquet",
        "global_shap_importance.parquet",
        "nlp_by_category.parquet",
        "nlp_by_state.parquet",
        "nlp_root_cause_bundle.joblib",
        "nlp_worst_sellers.parquet",
        "test_risk_predictions.parquet",
    ]
    for fname in expected_files:
        assert (demo_dir / fname).is_file(), f"Missing tracked demo asset: {fname}"

    preds = pd.read_parquet(demo_dir / "test_risk_predictions.parquet")
    assert len(preds) == 25731
    assert preds["pred_prob_calibrated"].between(0.0, 1.0).all()
    assert preds["order_id"].is_unique

    cohort = pd.read_parquet(demo_dir / "cohort_retention.parquet")
    assert {"cohort_month", "period_number", "retention_pct"}.issubset(cohort.columns)


@pytest.mark.skipif(not DATA_EXISTS, reason="Full local Parquet/DuckDB warehouse not built (CI skips Kaggle download)")
def test_all_nine_parquet_files_exist() -> None:
    for table_name in OLIST_CSV_FILES:
        path = PARQUET_DIR / f"{table_name}.parquet"
        assert path.is_file(), f"Missing Parquet file: {path}"
        assert path.stat().st_size > 0


@pytest.mark.skipif(not DATA_EXISTS, reason="Full local Parquet/DuckDB warehouse not built (CI skips Kaggle download)")
def test_duckdb_star_schema_tables_and_counts() -> None:
    con = duckdb.connect(str(WAREHOUSE_DB), read_only=True)
    try:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        expected = {
            "dim_geolocation",
            "dim_customers",
            "dim_sellers",
            "dim_products",
            "dim_reviews",
            "fact_orders",
            "mart_order_risk_features",
        }
        assert expected.issubset(tables)
        orders_n = con.execute("SELECT COUNT(*) FROM fact_orders").fetchone()[0]
        geo_n = con.execute("SELECT COUNT(*) FROM dim_geolocation").fetchone()[0]
        assert orders_n == 99441
        assert geo_n == 19010
    finally:
        con.close()


@pytest.mark.skipif(not DATA_EXISTS, reason="Full local Parquet/DuckDB warehouse not built (CI skips Kaggle download)")
def test_customer_unique_id_join_integrity_100_percent() -> None:
    con = duckdb.connect(str(WAREHOUSE_DB), read_only=True)
    try:
        nulls = con.execute("SELECT COUNT(*) FROM fact_orders WHERE customer_unique_id IS NULL").fetchone()[0]
        assert nulls == 0
    finally:
        con.close()


@pytest.mark.skipif(not DATA_EXISTS, reason="Full local Parquet/DuckDB warehouse not built (CI skips Kaggle download)")
def test_pandera_orders_and_customers_pass() -> None:
    schemas = build_schemas()
    for tbl in ["orders", "customers"]:
        pdf = pl.read_parquet(PARQUET_DIR / f"{tbl}.parquet").to_pandas()
        validated = schemas[tbl].validate(pdf)
        assert len(validated) == len(pdf)


@pytest.mark.skipif(not DATA_EXISTS, reason="Full local Parquet/DuckDB warehouse not built (CI skips Kaggle download)")
def test_category_english_translation_has_no_nulls() -> None:
    con = duckdb.connect(str(WAREHOUSE_DB), read_only=True)
    try:
        null_cats = con.execute(
            "SELECT COUNT(*) FROM dim_products WHERE product_category_name_english IS NULL"
        ).fetchone()[0]
        assert null_cats == 0
        geo_dup = con.execute(
            "SELECT COUNT(*) - COUNT(DISTINCT geolocation_zip_code_prefix) FROM dim_geolocation"
        ).fetchone()[0]
        assert geo_dup == 0
    finally:
        con.close()

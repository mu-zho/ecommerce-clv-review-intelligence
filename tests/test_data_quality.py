"""Tests for data ingestion, Pandera contracts, and DuckDB star schema quality."""

from __future__ import annotations

from pathlib import Path

import duckdb
import polars as pl
import pytest

from src.data.ingest import OLIST_CSV_FILES
from src.data.validate import build_schemas
from src.utils.config import load_config, resolve_path

CFG = load_config()
PARQUET_DIR = resolve_path(CFG["paths"]["parquet_dir"])
WAREHOUSE_DB = resolve_path(CFG["paths"]["warehouse_db"])
DATA_EXISTS = (PARQUET_DIR / "orders.parquet").exists() and WAREHOUSE_DB.exists()


@pytest.mark.skipif(not DATA_EXISTS, reason="Parquet/DuckDB data not yet built")
def test_all_nine_parquet_files_exist() -> None:
    for table_name in OLIST_CSV_FILES:
        path = PARQUET_DIR / f"{table_name}.parquet"
        assert path.is_file(), f"Missing Parquet file: {path}"
        assert path.stat().st_size > 0


@pytest.mark.skipif(not DATA_EXISTS, reason="Parquet/DuckDB data not yet built")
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


@pytest.mark.skipif(not DATA_EXISTS, reason="Parquet/DuckDB data not yet built")
def test_customer_unique_id_join_integrity_100_percent() -> None:
    con = duckdb.connect(str(WAREHOUSE_DB), read_only=True)
    try:
        nulls = con.execute("SELECT COUNT(*) FROM fact_orders WHERE customer_unique_id IS NULL").fetchone()[0]
        assert nulls == 0
    finally:
        con.close()


@pytest.mark.skipif(not DATA_EXISTS, reason="Parquet/DuckDB data not yet built")
def test_pandera_orders_and_customers_pass() -> None:
    schemas = build_schemas()
    for tbl in ["orders", "customers"]:
        pdf = pl.read_parquet(PARQUET_DIR / f"{tbl}.parquet").to_pandas()
        validated = schemas[tbl].validate(pdf)
        assert len(validated) == len(pdf)


@pytest.mark.skipif(not DATA_EXISTS, reason="Parquet/DuckDB data not yet built")
def test_category_english_translation_has_no_nulls() -> None:
    con = duckdb.connect(str(WAREHOUSE_DB), read_only=True)
    try:
        null_cats = con.execute(
            "SELECT COUNT(*) FROM dim_products WHERE product_category_name_english IS NULL"
        ).fetchone()[0]
        assert null_cats == 0
        # Verify geolocation uniqueness
        geo_dup = con.execute(
            "SELECT COUNT(*) - COUNT(DISTINCT geolocation_zip_code_prefix) FROM dim_geolocation"
        ).fetchone()[0]
        assert geo_dup == 0
    finally:
        con.close()


def test_warehouse_path_configured() -> None:
    assert isinstance(Path(CFG["paths"]["warehouse_db"]), Path)

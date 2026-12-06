"""Ingest the 9 raw Olist Brazilian E-Commerce CSV files via Kaggle CLI and convert to zstd Parquet."""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

import polars as pl

from src.utils.config import load_config, resolve_path, update_metrics_summary

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

KAGGLE_DATASET = "olistbr/brazilian-ecommerce"

OLIST_CSV_FILES: dict[str, str] = {
    "customers": "olist_customers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

SCHEMA_OVERRIDES: dict[str, dict[str, pl.DataType]] = {
    "customers": {"customer_zip_code_prefix": pl.Utf8},
    "geolocation": {"geolocation_zip_code_prefix": pl.Utf8},
    "sellers": {"seller_zip_code_prefix": pl.Utf8},
}


def all_raw_csvs_present(raw_dir: Path) -> bool:
    """Return True only if every one of the 9 expected Olist CSV files exists and is non-empty."""
    return all((raw_dir / fname).is_file() and (raw_dir / fname).stat().st_size > 0 for fname in OLIST_CSV_FILES.values())


def download_olist_dataset(raw_dir: Path) -> bool:
    """Download Olist dataset via Kaggle CLI if any CSV is missing. Returns True if download ran."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    if all_raw_csvs_present(raw_dir):
        logger.info("All 9 Olist CSV files already present in %s; skipping Kaggle download.", raw_dir)
        return False

    kaggle_exe = Path(sys.executable).parent / ("kaggle.exe" if sys.platform == "win32" else "kaggle")
    cmd = [
        str(kaggle_exe) if kaggle_exe.exists() else "kaggle",
        "datasets",
        "download",
        "-d",
        KAGGLE_DATASET,
        "-p",
        str(raw_dir),
        "--unzip",
    ]
    logger.info("Downloading %s via Kaggle CLI: %s", KAGGLE_DATASET, " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"Kaggle download failed (exit {result.returncode}). "
            f"STDOUT: {result.stdout}\nSTDERR: {result.stderr}\n"
            "Ensure ~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY/KAGGLE_API_TOKEN is configured."
        )
    if not all_raw_csvs_present(raw_dir):
        missing = [f for f in OLIST_CSV_FILES.values() if not (raw_dir / f).is_file()]
        raise FileNotFoundError(f"Download completed but missing CSV files: {missing}")
    return True


def convert_csvs_to_parquet(raw_dir: Path, parquet_dir: Path) -> dict[str, Any]:
    """Convert all 9 Olist CSV files to zstd-compressed Parquet and collect storage stats."""
    parquet_dir.mkdir(parents=True, exist_ok=True)
    table_stats: dict[str, Any] = {}
    total_csv_bytes = 0
    total_parquet_bytes = 0

    for table_name, csv_name in OLIST_CSV_FILES.items():
        csv_path = raw_dir / csv_name
        parquet_path = parquet_dir / f"{table_name}.parquet"

        overrides = SCHEMA_OVERRIDES.get(table_name)
        df = pl.read_csv(
            csv_path,
            schema_overrides=overrides,
            infer_schema_length=10000,
            try_parse_dates=False,
        )
        df.write_parquet(parquet_path, compression="zstd", compression_level=3)

        csv_bytes = csv_path.stat().st_size
        pq_bytes = parquet_path.stat().st_size
        total_csv_bytes += csv_bytes
        total_parquet_bytes += pq_bytes

        table_stats[table_name] = {
            "csv_file": csv_name,
            "parquet_file": f"{table_name}.parquet",
            "rows": int(df.height),
            "columns": int(df.width),
            "csv_mb": round(csv_bytes / (1024 * 1024), 3),
            "parquet_mb": round(pq_bytes / (1024 * 1024), 3),
        }
        logger.info(
            "Converted %-22s | %7d rows | CSV %.2f MB -> Parquet %.2f MB",
            table_name,
            df.height,
            csv_bytes / (1024 * 1024),
            pq_bytes / (1024 * 1024),
        )

    compression_ratio = round(total_csv_bytes / max(total_parquet_bytes, 1), 2)
    return {
        "dataset": KAGGLE_DATASET,
        "table_count": len(OLIST_CSV_FILES),
        "total_csv_mb": round(total_csv_bytes / (1024 * 1024), 2),
        "total_parquet_mb": round(total_parquet_bytes / (1024 * 1024), 2),
        "zstd_compression_ratio": compression_ratio,
        "tables": table_stats,
    }


def run_ingest(config_path: str | Path | None = None) -> dict[str, Any]:
    """Execute full ingestion pipeline: Kaggle download (if needed) + CSV to zstd Parquet."""
    cfg = load_config(config_path)
    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    parquet_dir = resolve_path(cfg["paths"]["parquet_dir"])

    downloaded = download_olist_dataset(raw_dir)
    stats = convert_csvs_to_parquet(raw_dir, parquet_dir)
    stats["downloaded_now"] = downloaded
    update_metrics_summary("ingestion", stats, cfg["paths"]["metrics_summary_path"])
    logger.info("Ingestion complete. Compression ratio: %.2fx", stats["zstd_compression_ratio"])
    return stats


if __name__ == "__main__":
    run_ingest()

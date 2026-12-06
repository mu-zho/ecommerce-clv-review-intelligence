"""Tests for Streamlit Dashboard smoke run, editorial copy hygiene, and Single-Source-of-Truth reporting."""

from __future__ import annotations

from pypdf import PdfReader
from streamlit.testing.v1 import AppTest

from src.utils.config import load_config, load_metrics_summary, resolve_path

CFG = load_config()
METRICS_PATH = resolve_path(CFG["paths"]["metrics_summary_path"])
PDF_PATH = resolve_path("docs/Ecommerce_CLV_Review_Case_Study.pdf")
README_PATH = resolve_path("README.md")
DRIFT_FIG_PATH = resolve_path(CFG["paths"]["figures_dir"]) / "temporal_drift_summary.png"


def test_streamlit_dashboard_renders_without_exception() -> None:
    at = AppTest.from_file(str(resolve_path("app/dashboard.py")))
    at.run(timeout=30)
    assert not at.exception, f"Streamlit dashboard raised exception: {at.exception}"
    assert len(at.tabs) == 4


def test_metrics_summary_json_has_all_required_sections() -> None:
    m = load_metrics_summary(METRICS_PATH)
    for key in ["ingestion", "data_quality", "warehouse", "clv", "risk_model", "intervention", "nlp", "monitoring"]:
        assert key in m, f"Missing section '{key}' in metrics_summary.json"
    mon = m["monitoring"]
    for drift_key in ["monitored_columns", "drifted_columns_count", "drift_share_pct", "column_drifts"]:
        assert drift_key in mon, f"Missing monitoring key '{drift_key}'"
    assert len(mon["column_drifts"]) == mon["monitored_columns"]
    assert DRIFT_FIG_PATH.is_file()


def test_executive_pdf_has_exact_11_pages() -> None:
    reader = PdfReader(str(PDF_PATH))
    assert len(reader.pages) == 11


def test_single_source_of_truth_and_editorial_hygiene() -> None:
    m = load_metrics_summary(METRICS_PATH)
    readme_txt = README_PATH.read_text(encoding="utf-8")
    pdf_txt = "\n".join(page.extract_text() or "" for page in PdfReader(str(PDF_PATH)).pages)

    required_tokens = [
        "Rifqi Sirojul Muzhoffar (mu-zho)",
        f"{m['data_quality']['orders_total']:,}",
        f"{m['clv']['total_unique_customers']:,}",
        f"{m['clv']['repeat_customer_rate_pct']:.2f}%",
        f"{m['risk_model']['holdout_test_metrics']['roc_auc']:.4f}",
        f"{m['risk_model']['holdout_test_metrics']['lift_at_top_10_pct']:.2f}x",
        f"R$ {m['intervention']['holdout_test_policy']['realized_net_benefit_brl']:,.2f}",
        f"{m['intervention']['holdout_test_policy']['realized_roi_pct']:.2f}%",
        f"R$ {m['nlp']['total_revenue_at_risk_all_brl']:,.2f}",
    ]
    for token in required_tokens:
        assert token in readme_txt, f"Token '{token}' missing from README.md"
        assert token in pdf_txt, f"Token '{token}' missing from PDF Case Study"

    # Editorial and cross-project visual parity checks
    assert "workflows/ci.yml/badge.svg" in readme_txt
    assert "```mermaid" in readme_txt
    assert "evidently_drift_report.html)" not in readme_txt
    for forbidden in ("End-to-end", "end-to-end", "Production-grade", "production-grade", "\u2014"):
        assert forbidden not in readme_txt, f"Forbidden copy token '{forbidden}' in README.md"
        assert forbidden not in pdf_txt, f"Forbidden copy token '{forbidden}' in PDF Case Study"

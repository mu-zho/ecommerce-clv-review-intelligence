"""Tests for Streamlit Dashboard smoke run and Single-Source-of-Truth report consistency."""

from __future__ import annotations

import pytest
from pypdf import PdfReader
from streamlit.testing.v1 import AppTest

from src.utils.config import load_config, load_metrics_summary, resolve_path

CFG = load_config()
METRICS_PATH = resolve_path(CFG["paths"]["metrics_summary_path"])
PDF_PATH = resolve_path("docs/Ecommerce_CLV_Review_Case_Study.pdf")
README_PATH = resolve_path("README.md")
DRIFT_HTML_PATH = resolve_path(CFG["paths"]["drift_report_path"])
REPORTS_READY = METRICS_PATH.exists() and PDF_PATH.exists() and README_PATH.exists()


@pytest.mark.skipif(not REPORTS_READY, reason="Dashboard/report artifacts not yet generated")
def test_streamlit_dashboard_renders_without_exception() -> None:
    at = AppTest.from_file(str(resolve_path("app/dashboard.py")))
    at.run(timeout=30)
    assert not at.exception, f"Streamlit dashboard raised exception: {at.exception}"
    assert len(at.tabs) == 4


@pytest.mark.skipif(not REPORTS_READY, reason="Report artifacts not yet generated")
def test_metrics_summary_json_has_all_required_sections() -> None:
    m = load_metrics_summary(METRICS_PATH)
    for key in ["ingestion", "data_quality", "warehouse", "clv", "risk_model", "intervention", "nlp", "monitoring"]:
        assert key in m, f"Missing section '{key}' in metrics_summary.json"
    assert DRIFT_HTML_PATH.exists()


@pytest.mark.skipif(not REPORTS_READY, reason="PDF not yet generated")
def test_executive_pdf_has_exact_11_pages() -> None:
    reader = PdfReader(str(PDF_PATH))
    assert len(reader.pages) == 11


@pytest.mark.skipif(not REPORTS_READY, reason="Reports not yet generated")
def test_single_source_of_truth_consistency_across_json_readme_and_pdf() -> None:
    m = load_metrics_summary(METRICS_PATH)
    readme_txt = README_PATH.read_text(encoding="utf-8")
    pdf_txt = "\n".join(page.extract_text() or "" for page in PdfReader(str(PDF_PATH)).pages)

    required_tokens = [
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

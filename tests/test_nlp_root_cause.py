"""Tests for Portuguese Review Root-Cause NLP Engine."""

from __future__ import annotations

import joblib
import pandas as pd
import pytest

from src.nlp.root_cause import analyze_review_text, normalize_portuguese_text
from src.utils.config import load_config, resolve_path

CFG = load_config()
NLP_BUNDLE_PATH = resolve_path(CFG["paths"]["models_dir"]) / "nlp_root_cause_bundle.joblib"
SELLERS_PATH = resolve_path(CFG["paths"]["processed_dir"]) / "nlp_worst_sellers.parquet"


def test_normalize_portuguese_text_strips_accents_and_stopwords() -> None:
    cleaned = normalize_portuguese_text("A entrega está MUITO atrasada!! https://example.com 123")
    assert "entrega" in cleaned
    assert "atrasada" in cleaned
    assert "https" not in cleaned
    assert "123" not in cleaned


@pytest.mark.skipif(not NLP_BUNDLE_PATH.exists(), reason="NLP bundle not yet trained")
def test_negative_portuguese_delay_review_detected() -> None:
    bundle = joblib.load(NLP_BUNDLE_PATH)
    res = analyze_review_text("Produto atrasado, ainda nao recebi pelos correios.", bundle, review_score=1)
    assert res["root_cause"] == "Late Delivery / Logistics Delay"
    assert res["severity"] == "high"
    assert res["confidence"] > 0.2


@pytest.mark.skipif(not NLP_BUNDLE_PATH.exists(), reason="NLP bundle not yet trained")
def test_positive_portuguese_review_detected() -> None:
    bundle = joblib.load(NLP_BUNDLE_PATH)
    res = analyze_review_text("Excelente produto, entrega super rapida, recomendo!", bundle, review_score=5)
    assert res["root_cause"] == "Positive Praise / Satisfied"
    assert res["severity"] == "positive"


@pytest.mark.skipif(not SELLERS_PATH.exists(), reason="NLP seller breakdown not yet built")
def test_worst_sellers_meet_minimum_order_threshold() -> None:
    df = pd.read_parquet(SELLERS_PATH)
    assert len(df) > 0
    assert (df["total_orders"] >= CFG["nlp"]["min_seller_orders_for_ranking"]).all()
    assert (df["rev_at_risk_brl"] > 0.0).all()

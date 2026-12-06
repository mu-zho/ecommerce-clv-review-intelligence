"""Strict anti-leakage tests covering feature allow-list, temporal split, and as-of seller history."""

from __future__ import annotations

import joblib
import pandas as pd
import pytest

from src.features.build_star_schema import (
    FORBIDDEN_POST_DISPATCH_COLUMNS,
    PRE_DISPATCH_FEATURES,
    compute_asof_seller_history,
)
from src.utils.config import load_config, resolve_path

CFG = load_config()
MART_PATH = resolve_path(CFG["paths"]["processed_dir"]) / "mart_order_risk_features.parquet"
BUNDLE_PATH = resolve_path(CFG["paths"]["models_dir"]) / "risk_model_bundle.joblib"


def test_no_forbidden_post_dispatch_columns_in_feature_list() -> None:
    overlap = set(PRE_DISPATCH_FEATURES) & FORBIDDEN_POST_DISPATCH_COLUMNS
    assert not overlap, f"Forbidden post-dispatch features found: {overlap}"


def test_asof_seller_history_excludes_unobservable_and_future_orders() -> None:
    """Verify order 2 cannot see order 1 if order 1 wasn't delivered/reviewed before order 2 purchase_ts."""
    df = pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3"],
            "primary_seller_id": ["s1", "s1", "s1"],
            "order_status": ["delivered", "delivered", "delivered"],
            "purchase_ts": pd.to_datetime(["2018-01-01", "2018-01-05", "2018-01-25"]),
            # Order 1 delivered on Jan 20 (AFTER Jan 5, BEFORE Jan 25) and late!
            "delivered_ts": pd.to_datetime(["2018-01-20", "2018-01-08", "2018-01-28"]),
            "estimated_ts": pd.to_datetime(["2018-01-10", "2018-01-15", "2018-02-05"]),
            "review_score": [1.0, 5.0, 5.0],
            "review_answer_ts": pd.to_datetime(["2018-01-22", "2018-01-09", "2018-01-30"]),
        }
    )
    res = compute_asof_seller_history(df, prior_weight=5.0, train_end=pd.Timestamp("2018-03-01"))
    # Order 1 (Jan 1): 0 prior observable orders
    assert res.loc[0, "seller_hist_orders"] == 0
    assert res.loc[0, "seller_hist_review_orders"] == 0
    # Order 2 (Jan 5): Order 1 is NOT yet delivered/estimated/reviewed on Jan 5 -> MUST be 0!
    assert res.loc[1, "seller_hist_orders"] == 0
    assert res.loc[1, "seller_hist_review_orders"] == 0
    # Order 3 (Jan 25): Both Order 1 (deliv Jan 20, rev Jan 22) and Order 2 (deliv Jan 8, rev Jan 9) are observable!
    assert res.loc[2, "seller_hist_orders"] == 2
    assert res.loc[2, "seller_hist_review_orders"] == 2


@pytest.mark.skipif(not MART_PATH.exists(), reason="Feature mart not yet built")
def test_temporal_split_strict_chronological_separation() -> None:
    mart = pd.read_parquet(MART_PATH)
    mart["purchase_ts"] = pd.to_datetime(mart["purchase_ts"])
    df = mart[mart["review_score"].notna()]

    train_end = pd.Timestamp(CFG["temporal_splits"]["train_end"])
    val_end = pd.Timestamp(CFG["temporal_splits"]["val_end"])

    tr = df[df["purchase_ts"] < train_end]
    va = df[(df["purchase_ts"] >= train_end) & (df["purchase_ts"] < val_end)]
    te = df[df["purchase_ts"] >= val_end]

    assert len(tr) > 0 and len(va) > 0 and len(te) > 0
    assert tr["purchase_ts"].max() < va["purchase_ts"].min()
    assert va["purchase_ts"].max() < te["purchase_ts"].min()


@pytest.mark.skipif(not MART_PATH.exists(), reason="Feature mart not yet built")
def test_all_reviewed_orders_included_no_delivered_selection_bias() -> None:
    mart = pd.read_parquet(MART_PATH)
    reviewed = mart[mart["review_score"].notna()]
    statuses = set(reviewed["order_status"].unique())
    assert "canceled" in statuses or "shipped" in statuses, "Expected non-delivered reviewed orders to be retained"


@pytest.mark.skipif(not BUNDLE_PATH.exists(), reason="Risk model bundle not yet trained")
def test_saved_model_bundle_features_have_zero_leakage() -> None:
    bundle = joblib.load(BUNDLE_PATH)
    assert set(bundle["feature_names"]) == set(PRE_DISPATCH_FEATURES)
    assert not (set(bundle["feature_names"]) & FORBIDDEN_POST_DISPATCH_COLUMNS)

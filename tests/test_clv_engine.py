"""Tests for customer_unique_id granularity and BG-NBD + Gamma-Gamma CLV models."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.clv_engine import BGNBDModel, GammaGammaModel
from src.utils.config import load_config, resolve_path

CFG = load_config()
CLV_PATH = resolve_path(CFG["paths"]["processed_dir"]) / "clv_customers.parquet"
HOLDOUT_PATH = resolve_path(CFG["paths"]["processed_dir"]) / "clv_holdout_eval.parquet"


def test_bgnbd_synthetic_fit_and_predictions_valid() -> None:
    rng = np.random.default_rng(42)
    n = 400
    T = rng.uniform(10.0, 52.0, size=n)
    x = rng.poisson(0.3, size=n)
    t_x = np.where(x > 0, rng.uniform(1.0, T), 0.0)

    model = BGNBDModel(penalizer_coef=0.001).fit(x, t_x, T)
    p_alive = model.prob_alive(x, t_x, T)
    exp_tx = model.expected_purchases(26.0, x, t_x, T)

    assert np.all((p_alive >= 0.0) & (p_alive <= 1.0))
    assert np.all(np.isfinite(exp_tx)) and np.all(exp_tx >= 0.0)


def test_gamma_gamma_enforces_q_gt_1_and_positive_aov() -> None:
    rng = np.random.default_rng(7)
    n_orders = rng.integers(2, 6, size=200)
    spend = rng.gamma(shape=3.0, scale=60.0, size=200)

    gg = GammaGammaModel(penalizer_coef=0.001).fit(n_orders, spend)
    assert gg.q > 1.0
    pred_aov = gg.expected_average_spend(n_orders, spend)
    assert np.all(pred_aov > 0.0) and np.all(np.isfinite(pred_aov))


@pytest.mark.skipif(not CLV_PATH.exists(), reason="CLV outputs not yet generated")
def test_clv_customers_strictly_keyed_by_customer_unique_id() -> None:
    df = pd.read_parquet(CLV_PATH)
    assert "customer_unique_id" in df.columns
    assert "customer_id" not in df.columns
    assert df["customer_unique_id"].is_unique
    assert df["pred_clv_180d_brl"].ge(0.0).all()
    assert df["prob_alive"].between(0.0, 1.0).all()


@pytest.mark.skipif(not HOLDOUT_PATH.exists(), reason="CLV holdout output not yet generated")
def test_clv_holdout_predictions_finite() -> None:
    df = pd.read_parquet(HOLDOUT_PATH)
    assert len(df) > 50000
    assert np.isfinite(df["pred_holdout_revenue"]).all()
    assert df["actual_holdout_revenue"].sum() > 0.0

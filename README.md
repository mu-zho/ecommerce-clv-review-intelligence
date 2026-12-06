# Olist E-Commerce CLV, Pre-Dispatch Risk & Review Root-Cause System

[![CI](https://github.com/mu-zho/ecommerce-clv-review-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/mu-zho/ecommerce-clv-review-intelligence/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Polars](https://img.shields.io/badge/Polars-1.12%2B-CD792C?logo=polars&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-1.1%2B-FFF000?logo=duckdb&logoColor=black)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.57%2B-FF4B4B?logo=streamlit&logoColor=white)
![Ruff](https://img.shields.io/badge/Lint-Ruff-261230?logo=ruff&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Customer lifetime value, pre-dispatch bad-review risk, and Portuguese review root-cause system built on the real 9-table **Olist Brazilian E-Commerce** dataset (`olistbr/brazilian-ecommerce`, 2016 to 2018). Designed for E-Commerce Operations, Customer Experience, and Growth teams. Every number below reads directly from [`reports/metrics_summary.json`](reports/metrics_summary.json) and matches [`docs/Ecommerce_CLV_Review_Case_Study.pdf`](docs/Ecommerce_CLV_Review_Case_Study.pdf).

**Live Demo:** [Open Interactive Streamlit Workbench](https://olist-clv-risk.streamlit.app/) | [View 11-Slide Case Study PDF](docs/Ecommerce_CLV_Review_Case_Study.pdf)

---

## Verified Results Summary

| Workstream | Metric | Verified Result |
|---|---|---|
| **Data & Warehouse** | Orders / Unique Buyers | **99,441** orders / **96,096** `customer_unique_id` (100.0% join integrity, 3.49x zstd compression) |
| **Customer Retention** | Repeat Purchase Rate & Revenue | **3.04%** repeat rate (2,888 of 94,990 buyers), **R$ 15,739,481.25** realized revenue |
| **Probabilistic CLV** | BG-NBD + Gamma-Gamma Holdout | Predicted **792.6** vs **721** actual orders; Top-10% CLV captures **21.39%** of holdout revenue (vs 14.42% naive) |
| **Pre-Dispatch Risk** | Out-of-Time Test (`>= 2018-05-01`) | **LightGBM** ROC-AUC **0.6391**, PR-AUC **0.2429**, Lift@10% **2.49x**, ECE **0.02985** |
| **NLP Root-Cause** | 1-2 Star Revenue at Risk | **R$ 2,762,830.03** across **14,475** low-rated orders (**91.46%** from Late Delivery / Logistics Delay) |
| **Intervention ROI** | 3-Zone Out-of-Sample Net Savings | **R$ 10,031.03** net savings (**74.49% ROI**) vs **R$ -7,062.93** random targeting (**+R$ 17,093.96** net lift) |
| **Drift Monitoring** | Evidently AI (`< 2018-03-01` vs `>= 2018-05-01`) | **7 of 19** monitored columns shifted (**36.84%**) |

---

## System Architecture

```mermaid
flowchart LR
    A["9 Olist Kaggle CSVs (120 MB)"] --> B["Polars ZSTD Parquet (34.5 MB)"]
    B --> C["Pandera Validation & DuckDB Star Schema"]
    C --> D["Strict As-Of Pre-Dispatch Feature Mart"]
    C --> E["RFM Cohorts & BG-NBD / Gamma-Gamma CLV"]
    C --> F["Portuguese TF-IDF + NMF Root-Cause NLP"]
    D --> G["Calibrated LightGBM + SHAP + 3-Zone ROI"]
    E --> H["reports/metrics_summary.json"]
    F --> H
    G --> H
    G --> I["Evidently AI Temporal Drift Audit"]
    H --> J["11-Slide Case Study PDF, FastAPI & Streamlit"]
```

---

## 1. Data Engineering & Anti-Leakage Safeguards

1. **Real Data Only**: Downloaded via Kaggle CLI (`olistbr/brazilian-ecommerce`) and converted from 120.34 MB CSV into 34.46 MB zstd Parquet (3.49x compression).
2. **Pandera Contracts & Quality Audit**: All 8 core tables passed Pandera schema validation. Geolocation (1,000,163 raw rows) was filtered to Brazil bounds (42 outliers removed) and deduplicated to **19,010** unique zip prefixes using median lat/lng. Multi-review orders (551 extra rows) were deduplicated to 1 review per `order_id`.
3. **True Buyer Key (`customer_unique_id`)**: All RFM, monthly cohort retention, and BG-NBD + Gamma-Gamma CLV models aggregate strictly on `customer_unique_id` (`96,096` unique buyers) instead of order-level `customer_id` (`99,441`).
4. **Pre-Dispatch Leakage Protection**:
   - **3-Way Temporal Split**: Train `< 2018-03-01` (58,911 orders), Validation `2018-03-01` to `2018-05-01` (14,031 orders), Holdout Test `>= 2018-05-01` (25,731 orders).
   - **No Selection Bias**: Retains all **98,673** reviewed orders regardless of final `order_status`.
   - **Strict As-Of Seller History**: Seller historical late rate and bad-review rate only include prior orders whose outcome was observable before `order_purchase_timestamp` (`COALESCE(delivered_ts, estimated_ts) < purchase_ts` and `review_answer_ts < purchase_ts`), smoothed with Train-only Bayesian priors.

---

## 2. Customer Retention, RFM & Probabilistic CLV

<p>
  <img src="reports/figures/rfm_revenue_share.png" width="49%" alt="RFM Revenue Share vs Buyer Share" />
  <img src="reports/figures/clv_decile_lift.png" width="49%" alt="CLV Holdout Decile Lift" />
</p>

| RFM Segment | Buyers (Share) | Realized Revenue (Share) | Avg Spend | Avg Orders |
|---|---:|---:|---:|---:|
| One-Time High-Value | 14,683 (15.46%) | R$ 5,665,417.45 (35.99%) | R$ 385.85 | 1.00 |
| Hibernating | 30,505 (32.11%) | R$ 4,983,742.37 (31.66%) | R$ 163.37 | 1.00 |
| At-Risk | 23,963 (25.23%) | R$ 2,135,598.27 (13.57%) | R$ 89.12 | 1.00 |
| Recent One-Time | 22,951 (24.16%) | R$ 2,064,137.21 (13.11%) | R$ 89.94 | 1.00 |
| Loyal Repeat | 2,210 (2.33%) | R$ 596,598.24 (3.79%) | R$ 269.95 | 2.08 |
| Champions | 678 (0.71%) | R$ 293,987.71 (1.87%) | R$ 433.61 | 2.22 |

- **Retention Reality**: Only **3.04%** of Olist buyers return. Customer-weighted M+1 retention across mature cohorts (`>= 100` buyers) is **0.45%**, dropping to **0.26%** by M+3.
- **BG-NBD + Gamma-Gamma Temporal Holdout (`<= 2018-02-28` to `2018-08-31`)**: Using daily shopping-occasion aggregation (`freq='D'`), both models converged (`freq_monetary_corr = -0.0002`). Predicted holdout revenue **R$ 123,367.82** vs **R$ 107,066.00** actual, and Top-10% predicted CLV buyers captured **21.39%** of holdout revenue vs **14.42%** for naive historical spend.

---

## 3. Pre-Dispatch Bad-Review Risk & SHAP Explainability

<p>
  <img src="reports/figures/risk_calibration.png" width="49%" alt="Risk Model Calibration Curve" />
  <img src="reports/figures/shap_global_drivers.png" width="49%" alt="Top Pre-Dispatch SHAP Risk Drivers" />
</p>

- **Model Benchmark (Validation PR-AUC)**: LightGBM (**0.3095** PR-AUC, **0.6537** ROC-AUC) outperformed XGBoost (**0.3054** PR-AUC, **0.6499** ROC-AUC).
- **Holdout Test (`>= 2018-05-01`)**: ROC-AUC **0.6391**, PR-AUC **0.2429** (base rate 11.25%), Lift@Top10% **2.49x**, Lift@Top20% **1.88x**, Calibrated ECE **0.02985** (Brier **0.09568**).

| Rank | Pre-Dispatch Risk Driver (SHAP) | Mean \|SHAP\| |
|---:|---|---:|
| 1 | Seller Historical Bad-Review Rate (As-Of) (`seller_hist_bad_review_rate_smoothed`) | 0.17744 |
| 2 | Purchase Month (`purchase_month`) | 0.16653 |
| 3 | Total Items in Order (`n_items`) | 0.12383 |
| 4 | Customer State (`customer_state`) | 0.09170 |
| 5 | Seller Historical Late Rate (As-Of) (`seller_hist_late_rate_smoothed`) | 0.07446 |

---

## 4. Portuguese Review Root-Cause NLP & Revenue at Risk

<p>
  <img src="reports/figures/nlp_revenue_at_risk.png" width="560" alt="Portuguese Review Root-Cause Revenue at Risk" />
</p>

Across **42,229** commented reviews (42.8% text coverage), TF-IDF + NMF topic modeling mapped Portuguese feedback into English business root causes:

| Root Cause Category | 1-2 Star Reviews (Share) | Revenue at Risk (Share) | Avg Order Value |
|---|---:|---:|---:|
| Late Delivery / Logistics Delay | 9,849 (90.29%) | R$ 1,976,923.17 (91.46%) | R$ 200.72 |
| Product Quality / Expectation Mismatch | 473 (4.34%) | R$ 62,188.72 (2.88%) | R$ 131.48 |
| Wrong or Missing Item | 208 (1.91%) | R$ 47,279.09 (2.19%) | R$ 227.30 |
| Poor Communication / Order Cancellation | 138 (1.27%) | R$ 29,602.55 (1.37%) | R$ 214.51 |
| Positive Praise / Satisfied | 140 (1.28%) | R$ 26,048.02 (1.21%) | R$ 186.06 |
| Damaged or Defective Product | 100 (0.92%) | R$ 19,510.13 (0.90%) | R$ 195.10 |

- **Top State at Risk**: `SP` (**R$ 699,653.62**) followed by `RJ` (**R$ 379,964.98**).
- **Top Category at Risk**: `bed_bath_table` (**R$ 179,619.01**).

---

## 5. Proactive 3-Zone Intervention ROI & Drift Audit

<p>
  <img src="reports/figures/intervention_roi_comparison.png" width="49%" alt="Intervention ROI Comparison" />
  <img src="reports/figures/intervention_sensitivity.png" width="49%" alt="Intervention ROI Sensitivity" />
</p>

Thresholds optimized strictly on Validation (`t_low = 0.1961`, `t_high = 0.4834`) under a 25% operational intervention cap:

- **Holdout Test Allocation**: **3,788** Zone-1 Proactive CS Alerts (R$ 2.50/order) + **222** Zone-2 Voucher & Priority Logistics (R$ 18.00/order) = **15.58%** of orders.
- **Out-of-Sample Financial Outcome**: Cost **R$ 13,466.00** yields Realized Gross Savings **R$ 23,497.03**, producing **R$ 10,031.03 Net Benefit (74.49% ROI)** vs **R$ -7,062.93** for random targeting.
- **Temporal Drift Monitoring**: Comparing `< 2018-03-01` (58,911 rows) against `>= 2018-05-01` (25,731 rows), Evidently AI detected **7 of 19** shifted columns (36.84%), logged in [`reports/metrics_summary.json`](reports/metrics_summary.json) and plotted in [`reports/figures/temporal_drift_summary.png`](reports/figures/temporal_drift_summary.png).

| Sensitivity Scenario | Expected Net Benefit | Realized Net Benefit | Realized ROI |
|---|---:|---:|---:|
| Conservative (-25% uplift, +15% cost) | R$ 4,235.64 | R$ 2,136.88 | 13.80% |
| Base Case (Config Default) | R$ 12,829.38 | R$ 10,031.03 | 74.49% |
| Optimistic (+20% uplift, -10% cost) | R$ 19,435.06 | R$ 16,077.04 | 132.66% |

---

## 6. Reproduction & Local Development

Prerequisites: Python 3.12, `uv`, and a Kaggle API token (`~/.kaggle/kaggle.json`) if running ingestion from scratch. Note that Streamlit Community Cloud runs directly from the compact tracked demo bundle under `app/data/` and `reports/metrics_summary.json` without needing the raw Kaggle CSVs.

```bash
# 1. Install dependencies
uv sync

# 2. Download Kaggle Olist data & run the full pipeline (ingest -> warehouse -> CLV -> risk -> NLP -> drift -> reports)
kaggle datasets download -d olistbr/brazilian-ecommerce -p data/raw/ --unzip
make pipeline

# 3. Launch FastAPI scoring & NLP service (http://localhost:8000/docs)
make api

# 4. Launch Streamlit 4-tab workbench (http://localhost:8501)
make dashboard

# 5. Verify lint & automated tests
uv run ruff check .
uv run pytest -v
```

- [`docs/Ecommerce_CLV_Review_Case_Study.pdf`](docs/Ecommerce_CLV_Review_Case_Study.pdf): 11-slide GitHub Light minimalist case study deck
- [`reports/metrics_summary.json`](reports/metrics_summary.json): Single source of truth for metrics and temporal drift audit (`make drift` builds the local interactive HTML report in `reports/evidently_drift_report.html`)
- [`src/api/main.py`](src/api/main.py): FastAPI service (`/health`, `/model-info`, `/predict-order-risk`, `/analyze-review`)
- [`app/dashboard.py`](app/dashboard.py): Minimalist 4-tab Streamlit workbench with live ROI simulator and drift audit panel

---

## 7. License & Author

- Source code licensed under the [MIT License](LICENSE).
- Underlying Olist Brazilian E-Commerce dataset (`olistbr/brazilian-ecommerce`) remains subject to Kaggle's `CC-BY-NC-SA-4.0` license.
- Author: **Rifqi Sirojul Muzhoffar (mu-zho)** ([github.com/mu-zho](https://github.com/mu-zho))

# Olist E-Commerce CLV, Pre-Dispatch Risk & Review Root-Cause System

[![CI](https://github.com/mu-zho/ecommerce-clv-review-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/mu-zho/ecommerce-clv-review-intelligence/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.57%2B-FF4B4B?logo=streamlit&logoColor=white)
![Ruff](https://img.shields.io/badge/Lint-Ruff-261230?logo=ruff&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Customer lifetime value, pre-dispatch bad-review risk, and Portuguese review root-cause system built on the 9-table **Olist Brazilian E-Commerce** dataset (`olistbr/brazilian-ecommerce`, 2016 to 2018). Designed for E-Commerce Operations, Customer Experience, and Growth teams. All metrics below come from [`reports/metrics_summary.json`](reports/metrics_summary.json) and match [`docs/Ecommerce_CLV_Review_Case_Study.pdf`](docs/Ecommerce_CLV_Review_Case_Study.pdf).

**Live Demo:** [Open Interactive Streamlit Workbench](https://olist-clv-risk.streamlit.app/) | [View 11-Slide Case Study PDF](docs/Ecommerce_CLV_Review_Case_Study.pdf)

---

## Business Impact & Executive Summary

Only **3.04%** of Olist's **94,990** active buyers ever return, while **14,475** low-rated orders (1-2 stars) expose **R$ 2,762,830.03** in revenue at risk. Scoring low-rating risk at checkout and routing high-risk orders to targeted proactive outreach generates **R$ 10,031.03** out-of-sample net savings (**74.49% ROI**), compared to **R$ -7,062.93** under random targeting:

| Workstream | Metric | Verified Result |
|---|---|---|
| **Data & Warehouse** | Orders / Unique Buyers | **99,441** orders / **96,096** `customer_unique_id` (`100.0%` join integrity, `3.49x` zstd compression) |
| **Customer Retention** | Repeat Purchase Rate & Revenue | **3.04%** repeat rate (`2,888` of `94,990` buyers), **R$ 15,739,481.25** realized revenue |
| **Probabilistic CLV** | BG-NBD + Gamma-Gamma Holdout | Predicted **792.6** vs **721** actual orders; Top-10% CLV captures **21.39%** of holdout revenue (vs `14.42%` naive) |
| **Pre-Dispatch Risk** | Out-of-Time Test (`>= 2018-05-01`) | **LightGBM** ROC-AUC **0.6391**, PR-AUC **0.2429**, Lift@10% **2.49x**, ECE **0.02985** |
| **NLP Root-Cause** | 1-2 Star Revenue at Risk | **R$ 2,762,830.03** across **14,475** low-rated orders (**91.46%** from Late Delivery / Logistics Delay) |
| **Intervention ROI** | 3-Zone Out-of-Sample Net Savings | **R$ 10,031.03** net savings (**74.49% ROI**) vs **R$ -7,062.93** random targeting (**+R$ 17,093.96** net lift) |
| **Drift Monitoring** | Evidently AI (`< 2018-03-01` vs `>= 2018-05-01`) | **7 of 19** monitored columns shifted (**36.84%**) |

<p>
  <img src="reports/figures/nlp_revenue_at_risk.png" width="49%" alt="Portuguese Review Root-Cause Revenue at Risk" />
  <img src="reports/figures/intervention_roi_comparison.png" width="49%" alt="Intervention ROI Comparison" />
</p>

### Financial Sensitivity Analysis (Holdout `>= 2018-05-01`)

Thresholds optimized strictly on Validation (`t_low = 0.1961`, `t_high = 0.4834`) under a 25% intervention cap allocate `3,788` Zone-1 CS alerts (`R$ 2.50`/order) and `222` Zone-2 priority vouchers (`R$ 18.00`/order, `15.58%` total share):

| Sensitivity Scenario | Expected Net Benefit | Realized Net Benefit | Realized ROI |
|---|---:|---:|---:|
| Conservative (-25% uplift, +15% cost) | R$ 4,235.64 | R$ 2,136.88 | 13.80% |
| Base Case (Config Default) | R$ 12,829.38 | R$ 10,031.03 | 74.49% |
| Optimistic (+20% uplift, -10% cost) | R$ 19,435.06 | R$ 16,077.04 | 132.66% |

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
    H --> J["FastAPI, Streamlit & Static Figures"]
```

All marts, model metrics, and sensitivity outputs flow into [`reports/metrics_summary.json`](reports/metrics_summary.json), keeping FastAPI endpoints (`/predict-order-risk`, `/analyze-review`, interactive schema at `/docs`), the 4-tab Streamlit workbench, and generated figures synchronized.

---

## Key Engineering Decisions

### 1. Pandera Contracts & Star-Schema Deduplication

All 8 core tables pass Pandera schema checks ([`src/data/validate.py`](src/data/validate.py), [`src/features/build_star_schema.py`](src/features/build_star_schema.py)). Geolocation (`1,000,163` raw rows) filters `42` out-of-Brazil outliers and collapses to `19,010` unique zip median coordinates; `551` duplicate multi-review records deduplicate to 1 review per `order_id`.

### 2. True Buyer Key & Probabilistic CLV

RFM cohorts and BG-NBD + Gamma-Gamma models aggregate strictly on `customer_unique_id` (`96,096` unique buyers) rather than order-level `customer_id` (`99,441`) ([`src/models/clv_engine.py`](src/models/clv_engine.py)). Using daily shopping-occasion framing (`freq='D'`), `freq_monetary_corr = -0.0002` holds and Top-10% CLV captures `21.39%` of 6-month holdout revenue (`792.6` predicted vs `721` actual orders).

<p>
  <img src="reports/figures/rfm_revenue_share.png" width="49%" alt="RFM Customer Segment Revenue Share" />
  <img src="reports/figures/clv_decile_lift.png" width="49%" alt="BG-NBD and Gamma-Gamma CLV Decile Lift" />
</p>

### 3. Pre-Dispatch Temporal & As-Of Anti-Leakage

Enforces a strict 3-way split (Train `< 2018-03-01`: `58,911`, Val: `14,031`, Holdout `>= 2018-05-01`: `25,731`) across all `98,673` reviewed orders (avoiding delivered-only survivorship bias) ([`src/models/risk_model.py`](src/models/risk_model.py)). Seller historical late and bad-review rates use only prior outcomes observable before `order_purchase_timestamp` (`COALESCE(delivered_ts, estimated_ts) < purchase_ts` and `review_answer_ts < purchase_ts`) with Train-only Bayesian smoothing.

<p>
  <img src="reports/figures/risk_calibration.png" width="49%" alt="Risk Model Calibration Curve" />
  <img src="reports/figures/shap_global_drivers.png" width="49%" alt="Top Pre-Dispatch SHAP Risk Drivers" />
</p>

### 4. Portuguese NMF Root-Cause & Temporal Drift

TF-IDF + NMF across `42,229` commented reviews (`42.8%` text coverage) attributes `91.46%` of written 1-2 star revenue at risk (`R$ 1,976,923.17`) to Late Delivery (`SP`: `R$ 699,653.62`, `bed_bath_table`: `R$ 179,619.01`) ([`src/nlp/root_cause.py`](src/nlp/root_cause.py), [`src/monitoring/drift_report.py`](src/monitoring/drift_report.py)). Evidently AI detects `7 of 19` (`36.84%`) drifted features between Train and Holdout.

<p align="center">
  <img src="reports/figures/temporal_drift_summary.png" width="72%" alt="Evidently AI Temporal Feature Drift Summary" />
</p>

---

## Project Structure

```text
ecommerce-clv-review-intelligence/
├── .devcontainer/devcontainer.json       # Reproducible dev container configuration
├── .github/workflows/ci.yml              # GitHub Actions: Ruff + Pytest on every push
├── .python-version                       # Pinned Python 3.12 runtime
├── .streamlit/config.toml                # Streamlit theme configuration
├── app/
│   ├── dashboard.py                      # 4-tab Streamlit workbench with live ROI simulator
│   └── data/                             # Compact demo bundle for Streamlit Community Cloud
├── configs/config.yaml                   # Centralized splits, cost matrix & file paths
├── docs/Ecommerce_CLV_Review_Case_Study.pdf # 11-slide minimalist PDF case study
├── reports/
│   ├── figures/                          # 8 tracked Matplotlib analysis PNG charts
│   ├── data_quality_audit.json           # Pandera & table integrity audit log
│   └── metrics_summary.json              # Single source of truth for all metrics & drift
├── src/
│   ├── api/main.py                       # FastAPI service (/health, /model-info, /predict-order-risk, /analyze-review)
│   ├── data/{ingest.py,validate.py}      # Kaggle CLI + Polars ZSTD Parquet + Pandera
│   ├── features/build_star_schema.py     # DuckDB star schema + strict as-of feature mart
│   ├── models/{clv_engine.py,risk_model.py,calibration.py,intervention_engine.py}
│   ├── monitoring/drift_report.py        # Evidently AI temporal drift summary & HTML output
│   ├── nlp/root_cause.py                 # Portuguese TF-IDF + NMF topic attribution
│   ├── reporting/build_figures.py        # Matplotlib chart generator from metrics_summary.json
│   └── utils/config.py                   # Typed YAML and path resolver
├── tests/                                # 34 automated tests (anti-leakage, API, CLV, NLP, UI)
├── Dockerfile
├── docker-compose.yml                    # API (:8000) + Dashboard (:8501)
├── Makefile
├── pyproject.toml
└── requirements.txt                      # Lean dependency list for Streamlit Community Cloud
```

---

## Quickstart

Prerequisites: Python 3.12, `uv`, and Docker (optional). Streamlit Community Cloud and automated tests run directly from `app/data/` and `reports/metrics_summary.json` without requiring raw Kaggle CSVs.

```bash
# 1. Install dependencies & verify lint/tests
uv sync
uv run ruff check .
uv run pytest -v

# 2. Launch FastAPI (/docs) and 4-tab Streamlit workbench (:8501)
make api
make dashboard

# 3. Or run full stack via Docker Compose
docker compose up --build

# 4. Reproduce full Kaggle pipeline (requires ~/.kaggle/kaggle.json)
kaggle datasets download -d olistbr/brazilian-ecommerce -p data/raw/ --unzip
make pipeline
```

---

## License & Author

- Source code licensed under the [MIT License](LICENSE); underlying Olist dataset (`olistbr/brazilian-ecommerce`) remains subject to Kaggle's `CC-BY-NC-SA-4.0` license.
- Author: **Rifqi Sirojul Muzhoffar (mu-zho)** ([github.com/mu-zho](https://github.com/mu-zho))

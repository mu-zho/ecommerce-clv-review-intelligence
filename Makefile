.PHONY: install ingest warehouse clv risk nlp drift reports pipeline api dashboard test lint

install:
	uv sync

ingest:
	uv run python -m src.data.ingest
	uv run python -m src.data.validate

warehouse:
	uv run python -m src.features.build_star_schema

clv:
	uv run python -m src.models.clv_engine

risk:
	uv run python -m src.models.risk_model
	uv run python -m src.models.intervention_engine

nlp:
	uv run python -m src.nlp.root_cause

drift:
	uv run python -m src.monitoring.drift_report

reports:
	uv run python -m src.reporting.build_reports

pipeline: ingest warehouse clv risk nlp drift reports

api:
	uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

dashboard:
	uv run streamlit run app/dashboard.py --server.port 8501

test:
	uv run pytest -v

lint:
	uv run ruff check .

.PHONY: lint test test-integration run docker-build

lint:
	ruff check src/ tests/
	mypy src/ tests/

test:
	pytest -m "not integration" --cov=src --cov-report=term-missing

test-integration:
	pytest -m integration

run:
	uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload

docker-build:
	docker build -t policy-rag-guardrails-api .

.PHONY: install train test lint serve docker-build docker-run

install:
	pip install -r requirements-dev.txt

train:
	PYTHONPATH=src python -m riskmodel.train

test:
	python -m pytest

lint:
	ruff check src tests

serve:
	uvicorn riskmodel.api:app --app-dir src --reload --port 8000

docker-build:
	docker build -t diabetes-risk-api .

docker-run:
	docker run --rm -p 8000:8000 diabetes-risk-api

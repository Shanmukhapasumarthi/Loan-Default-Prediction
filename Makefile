.PHONY: help install data eda train train-fast test api dashboard docker clean all

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS=":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install:  ## install dependencies
	pip install -r requirements.txt

data:  ## generate the raw dataset
	python -m src.data.make_dataset

eda:  ## run exploratory analysis and write figures
	python -m src.data.eda

train:  ## full pipeline with Optuna tuning
	python -m src.pipeline

train-fast:  ## pipeline without tuning (about a minute)
	python -m src.pipeline --no-tune

test:  ## run the test suite
	pytest tests/ -q

api:  ## serve the API at localhost:8000
	uvicorn api.main:app --reload --port 8000

dashboard:  ## serve the dashboard at localhost:8501
	streamlit run dashboard/app.py

docker:  ## build and run everything with compose
	docker compose up --build

clean:  ## remove generated artifacts
	rm -rf artifacts/models/* artifacts/reports/* artifacts/figures/* data/raw/* data/processed/*
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

all: install data eda train test  ## everything, in order

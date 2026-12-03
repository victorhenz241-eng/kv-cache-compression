.PHONY: help setup data check-model quick experiments report errors test lint format demo docker-build docker-run clean

PY ?= python3
VENV ?= .venv
BIN = $(VENV)/bin
CONFIG ?= configs/config.yaml
NAME ?= main

help:
	@echo "make setup         Create $(VENV) and install requirements.txt"
	@echo "make data          Download WikiText-103 and save the experiment tasks (needs internet)"
	@echo "make check-model   Check the hand-written engine against Hugging Face on the real weights"
	@echo "make quick         Run every stage on a few short tasks (a few minutes)"
	@echo "make experiments   Run the full experiment (about 1-2 hours on an Apple Silicon Mac, resumable)"
	@echo "make report        Rebuild artifacts/\$$NAME/results.md and the charts from saved results"
	@echo "make errors        Write artifacts/\$$NAME/errors.csv for the hand review of errors"
	@echo "make test          Unit tests with coverage (offline, tiny random model)"
	@echo "make lint          Style checks (ruff: PEP8, imports, docstrings)"
	@echo "make format        Auto-format the code"
	@echo "make demo          Start the demo on http://localhost:8501"
	@echo "make docker-build  Build the demo image (downloads the model into the image)"
	@echo "make docker-run    Run the demo from Docker on http://localhost:8501"

setup:
	@test -d $(VENV) || $(PY) -m venv $(VENV)
	@$(BIN)/pip install -q --upgrade pip
	@$(BIN)/pip install -r requirements.txt

data:
	@$(BIN)/python -m data.scripts.download --config $(CONFIG)

check-model:
	@$(BIN)/python -m src.inference --check

quick:
	@$(BIN)/python train.py --config configs/quick.yaml
	@$(BIN)/python -m src.reporting --name quick > /dev/null && echo "see artifacts/quick/results.md"

experiments:
	@$(BIN)/python train.py --config $(CONFIG)
	@$(MAKE) --no-print-directory report

report:
	@$(BIN)/python -m src.reporting --name $(NAME) > /dev/null && echo "see artifacts/$(NAME)/results.md"

errors:
	@$(BIN)/python -m src.reporting --name $(NAME) --errors | tail -1

test:
	@$(BIN)/python -m pytest --cov=src --cov=models --cov-report=term-missing

lint:
	@$(BIN)/ruff check .
	@$(BIN)/ruff format --check .

format:
	@$(BIN)/ruff check --fix .
	@$(BIN)/ruff format .

demo:
	@$(BIN)/streamlit run app.py

docker-build:
	docker build -t kv-cache-lab .

docker-run:
	docker run --rm -p 8501:8501 kv-cache-lab

clean:
	@find . -name __pycache__ -type d -prune -exec rm -rf {} +
	@rm -rf .pytest_cache .ruff_cache .coverage

.PHONY: install test lint train-tiny serve

PYTHON ?= python3

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check .

train-tiny:
	$(PYTHON) -m kiln.train --config configs/tiny.yaml

serve:
	uvicorn kiln.server.app:app --host 0.0.0.0 --port 8000

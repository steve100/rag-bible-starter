# Makefile for RAG Bible project

VENV := .venv
PYTHON := $(VENV)/bin/python

help:
	@echo "Available commands:"
	@echo "  make venv        - Create virtual environment & install requirements"
	@echo "  make run         - Run rag_bible.py (default local mode)"
	@echo "  make query Q='text' CANON='Gospels' - Run a query"
	@echo "  make api         - Start FastAPI server with uvicorn"
	@echo "  make estimate    - Run token estimator"
	@echo "  make clean       - Remove cache and venv"

venv:
	python -m venv $(VENV)
	$(PYTHON) -m pip install -U pip
	$(PYTHON) -m pip install -r requirements.txt

run:
	$(PYTHON) rag_bible.py

query:
	$(PYTHON) rag_bible.py --q "$(Q)" --canon $(CANON)

api:
	uvicorn main:app --reload

estimate:
	$(PYTHON) estimate_tokens.py --window 4 --stride 3 --k 8

clean:
	rm -rf .rag_cache $(VENV)

.PHONY: install install-dev test test-cov lint format check download-data notebook register-kernel

install:
	uv sync

install-dev:
	uv sync --extra dev

test:
	uv run pytest tests/ -v

test-cov:
	uv run pytest tests/ --cov=sbu --cov-report=term-missing

lint:
	uv run ruff check .
	uv run black --check .

format:
	uv run black .
	uv run ruff check --fix .

check: lint test

download-data:
	uv run python scripts/download_data.py

notebook:
	uv run jupyter lab

register-kernel:
	uv run python -m ipykernel install --user --name sbu --display-name "SBU Project (Python 3.11)"

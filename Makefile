.PHONY: install install-dev test lint download-data notebook

install:
	uv sync

install-dev:
	uv sync --extra dev

test:
	uv run pytest tests/ -v

lint:
	uv run ruff check sbu/

download-data:
	uv run python scripts/download_data.py

notebook:
	uv run jupyter lab

.PHONY: setup lint test eval demo

setup:
	uv sync

lint: setup
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy

test: setup
	uv run pytest

eval: setup
	uv run raglab eval --k 5 --check

# A no-keys search against the seeded corpus; override Q/TENANT to try your own.
TENANT ?= acme
Q ?= my secret key leaked, make a new one
demo: setup
	uv run raglab search "$(TENANT)" "$(Q)"

.PHONY: install test lint run bench

install:
	pip install -e ".[dev]"

test:
	pytest --cov=fbk --cov-report=term

lint:
	ruff check src tests

run:
	fbk --skus 60 --days 540

bench:
	python benchmark/bench.py

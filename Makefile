.PHONY: test lint typecheck format clean

test:
	python -m pytest -v

lint:
	python -m ruff check backtester strategies tests

typecheck:
	python -m mypy backtester strategies

format:
	python -m black backtester strategies tests
	python -m ruff check --fix backtester strategies tests

clean:
	rm -rf .mypy_cache .ruff_cache .pytest_cache htmlcov .coverage
	find . -type d -name __pycache__ -exec rm -rf {} +

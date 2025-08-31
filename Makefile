.PHONY: help install install-dev test lint format clean build docs

help:
	@echo "Available commands:"
	@echo "  install     Install the package"
	@echo "  install-dev Install with development dependencies"
	@echo "  test        Run tests"
	@echo "  lint        Run linting"
	@echo "  format      Format code"
	@echo "  clean       Clean build artifacts"
	@echo "  build       Build the package"
	@echo "  docs        Generate documentation"

install:
	pip install -e .

install-dev:
	pip install -e . -r requirements-dev.txt

test:
	pytest

lint:
	flake8 src/
	mypy src/

format:
	black src/
	isort src/

clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf .coverage
	rm -rf htmlcov/
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

build:
	python -m build

docs:
	sphinx-build docs/ docs/_build/html/

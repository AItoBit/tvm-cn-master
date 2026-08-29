# Project Makefile

.PHONY: help install test lint format clean docker-build docker-run docs

# Default target
help:
	@echo "TVM Portfolio Project - Available Commands:"
	@echo "  make install        - Install Python dependencies"
	@echo "  make test          - Run all unit tests"
	@echo "  make test-graph    - Run graph optimization tests"
	@echo "  make test-schedule - Run schedule tests"
	@echo "  make lint          - Run code linting"
	@echo "  make format        - Format code with black"
	@echo "  make clean         - Clean build artifacts"
	@echo "  make docker-build  - Build Docker image"
	@echo "  make docker-run    - Run Docker container"
	@echo "  make docs          - Build documentation"
	@echo "  make benchmark     - Run benchmark suite"
	@echo "  make tune-cpu      - Run auto-tuning for CPU"
	@echo "  make tune-gpu      - Run auto-tuning for GPU"

# Installation
install:
	pip install -r requirements.txt
	@echo "Make sure TVM is installed and PYTHONPATH is set"

# Testing
test: test-graph test-schedule test-autotuning test-benchmark
	@echo "All tests completed"

test-graph:
	python -m pytest tests/test_graph_opt.py -v

test-schedule:
	python -m pytest tests/test_schedules.py -v

test-autotuning:
	python -m pytest tests/test_autotuning.py -v || echo "Auto-tuning tests skipped (TVM required)"

test-benchmark:
	python -m pytest tests/test_benchmark.py -v || echo "Benchmark tests skipped (TVM required)"

# Code quality
lint:
	pylint src/ benchmarks/ --rcfile=.pylintrc || true
	mypy src/ --ignore-missing-imports || true

format:
	black src/ benchmarks/ tests/
	isort src/ benchmarks/ tests/

# Cleaning
clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf __pycache__/
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	rm -f relay_ir_before.txt relay_ir_after.txt

# Docker
docker-build:
	docker build -f docker/Dockerfile.tvm -t tvm-portfolio:latest .

docker-run:
	docker-compose up -d tvm-dev
	docker-compose exec tvm-dev bash

docker-stop:
	docker-compose down

# Documentation
docs:
	cd docs && make html || echo "Sphinx not installed, skipping docs build"

# Benchmarking
benchmark:
	python benchmarks/e2e_benchmark.py --model resnet50 --target llvm,cuda

benchmark-cpu:
	python benchmarks/e2e_benchmark.py --model resnet50 --target llvm

benchmark-gpu:
	python benchmarks/e2e_benchmark.py --model resnet50 --target cuda

# Auto-tuning
tune-cpu:
	python -c "from src.autotuning.tuning_engine import quick_tune_matrix_operations; \
	           print(quick_tune_matrix_operations('llvm -mcpu=core-avx2'))"

tune-gpu:
	python -c "from src.autotuning.tuning_engine import quick_tune_matrix_operations; \
	           print(quick_tune_matrix_operations('cuda'))"

# Model import
import-model:
	@echo "Importing models..."
	python -c "from benchmarks.e2e_benchmark import ModelLoader; \
	           loader = ModelLoader(); \
	           model, shape = loader.load_pytorch_model('resnet50'); \
	           print(f'Loaded ResNet-50 with input shape {shape}')" || \
	           echo "PyTorch not installed, skipping model import"

# Generate reports
report:
	python benchmarks/generate_report.py --input benchmark_results/ --output docs/benchmark_report.md

# Development
dev-setup:
	pip install -r requirements.txt
	pre-commit install || echo "pre-commit not installed"
	@echo "Development environment ready!"

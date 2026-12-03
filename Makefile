.PHONY: help install install-dev lint type test cov demo serve realtime realtime-bench train benchmark clean

PY ?= python

help:
	@echo "install       install runtime deps (numpy/pyyaml/pillow/fastapi/uvicorn)"
	@echo "install-dev   install package + dev + torch deps (editable)"
	@echo "lint          ruff check"
	@echo "type          mypy"
	@echo "test          pytest"
	@echo "cov           pytest with coverage"
	@echo "demo          render a headless demo frame set into artifacts/"
	@echo "serve         launch the real-time dashboard on :8000"
	@echo "train         train the segmentation model on synthetic LiDAR"
	@echo "realtime      run the headless live loop with configs/realtime_laptop.yaml"
	@echo "realtime-bench run the live-runner latency benchmark"
	@echo "benchmark     run the latency/memory/accuracy benchmark"
	@echo "clean         remove caches and build artefacts"

install:
	$(PY) -m pip install -e .

install-dev:
	$(PY) -m pip install -e ".[dev]" torch --extra-index-url https://download.pytorch.org/whl/cpu

lint:
	$(PY) -m ruff check src tests

type:
	$(PY) -m mypy

test:
	$(PY) -m pytest -q

cov:
	$(PY) -m pytest --cov=fovea_lidar --cov-report=term-missing --cov-report=xml

demo:
	$(PY) -m fovea_lidar.cli demo --frames 40 --out artifacts/demo

serve:
	$(PY) -m fovea_lidar.cli serve --host 0.0.0.0 --port 8000

realtime:
	$(PY) -m fovea_lidar run --config configs/realtime_laptop.yaml --log-every 1

realtime-bench:
	$(PY) -m fovea_lidar benchmark --config configs/fast.yaml --frames 40 --realtime

train:
	$(PY) -m fovea_lidar.cli train --config configs/train_synthetic.yaml

benchmark:
	$(PY) -m fovea_lidar.cli benchmark --frames 80 --out benchmarks

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage coverage.xml
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +

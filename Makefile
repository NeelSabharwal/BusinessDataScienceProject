# TradeLens AI — pipeline entry points (SPEC §3). Run `make setup` first.
SHELL := /bin/bash
VENV := .venv
PY := $(VENV)/bin/python
# Colab sets MPLBACKEND to its inline backend, which the project venv does not have; figures are written to files.
export MPLBACKEND := Agg
# Colab also sets PYTHONPATH to its own packages; keep them out of the project venv.
unexport PYTHONPATH
TOOLS := .tools
UV := $(TOOLS)/uvenv/bin/uv

.PHONY: setup test test-all lint format data download dataset results regimes regimes-v2 regression cards smoke smoke-share

# Creates .venv with Python 3.12 (no sudo). Uses the system python3.12 when it can build a venv with pip;
# otherwise (e.g. Colab, where python3.12 has no ensurepip) it installs into that venv, or a new one, with uv: an existing `uv`, else a project-local copy.
UV_TARGET := $(TOOLS)/uvpkg
setup:
	@set -e; \
	if command -v python3.12 >/dev/null 2>&1 && python3.12 -m venv $(VENV) >/dev/null 2>&1 && $(PY) -m pip --version >/dev/null 2>&1; then \
		$(PY) -m pip install -q --upgrade pip; \
		$(PY) -m pip install -q -r requirements.txt; \
		$(PY) -m pip install -q -e . --no-deps; \
	else \
		if command -v uv >/dev/null 2>&1; then UVBIN=uv; \
		elif [ -x $(UV) ]; then UVBIN=$(UV); \
		elif [ -x $(UV_TARGET)/bin/uv ]; then UVBIN=$(UV_TARGET)/bin/uv; \
		elif python3 -c 'import ensurepip' >/dev/null 2>&1; then \
			python3 -m venv $(TOOLS)/uvenv && $(TOOLS)/uvenv/bin/pip install -q uv; UVBIN=$(UV); \
		else \
			python3 -m pip install -q --target $(UV_TARGET) uv; UVBIN=$(UV_TARGET)/bin/uv; \
		fi; \
		[ -x $(PY) ] || UV_PYTHON_INSTALL_DIR=$(CURDIR)/$(TOOLS)/python $$UVBIN venv --python 3.12 $(VENV); \
		$$UVBIN pip install --python $(PY) -q --index-strategy unsafe-best-match -r requirements.txt; \
		$$UVBIN pip install --python $(PY) -q -e . --no-deps; \
	fi; \
	$(PY) --version

# CI and default: fast tests on fixtures only.
test:
	$(PY) -m pytest -q -m "not slow"

test-all:
	$(PY) -m pytest -q

lint:
	$(VENV)/bin/ruff check .

format:
	$(VENV)/bin/ruff format .

download:
	$(PY) scripts/download_binance.py

dataset:
	$(PY) scripts/build_dataset.py

.PHONY: corpus
corpus:
	$(PY) scripts/build_corpus.py

.PHONY: chunks index eval-dev tau
chunks:
	$(PY) scripts/build_chunks.py

index:
	$(PY) scripts/build_index.py

eval-dev:
	$(PY) scripts/eval_retrieval.py

tau:
	$(PY) scripts/choose_tau.py

# Downloads Binance Vision zips (checksum-verified) and builds data/processed/klines_1h.parquet + reports/data_quality.md
data: download dataset

results:
	$(PY) scripts/run_results.py

regimes:
	$(PY) scripts/run_regimes.py

regimes-v2:
	$(PY) scripts/run_regimes_v2.py

regression:
	$(PY) scripts/run_regression.py

cards:
	$(PY) scripts/build_cards.py

# ZeroGPU smoke app (AC1.10). Backend via TRADELENS_LLM_BACKEND=extractive|cpu|gpu|auto (default cpu).
smoke:
	cd space_smoke && ../$(PY) app.py

smoke-share:
	cd space_smoke && ../$(PY) app.py --share

.PHONY: app app-extractive app-share app-data
app:
	$(PY) app/app.py

app-extractive:
	TRADELENS_LLM_BACKEND=extractive $(PY) app/app.py

app-share:
	$(PY) app/app.py --share

app-data:
	$(PY) scripts/build_app_data.py

.PHONY: intents
intents:
	$(PY) scripts/build_intents.py

.PHONY: intent-baselines classifier intent-report calibrate
intent-baselines:
	$(PY) scripts/run_intent_baselines.py

classifier:
	$(PY) scripts/train_classifier.py

.PHONY: compare-intent-models
compare-intent-models:
	PYTHONPATH=$(CURDIR)/src $(PY) scripts/compare_intent_models.py

calibrate:
	$(PY) scripts/calibrate_classifier.py

.PHONY: classifier-latency
classifier-latency:
	$(PY) scripts/measure_latency.py

intent-report:
	$(PY) scripts/intent_report.py

.PHONY: all eval space report-tables
all:
	$(MAKE) data
	$(MAKE) results
	$(MAKE) regimes
	$(MAKE) cards
	$(MAKE) app-data
	$(MAKE) corpus
	$(MAKE) eval

eval:
	$(MAKE) chunks
	$(MAKE) index
	$(MAKE) eval-dev

space:
	$(PY) scripts/build_space.py --out build/space

report-tables:
	$(PY) scripts/build_report_tables.py

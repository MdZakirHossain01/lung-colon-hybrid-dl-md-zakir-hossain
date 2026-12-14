PY ?= python
export PYTHONPATH = src
CLI = $(PY) -m lung_colon_hybrid.cli

.PHONY: install download prepare validate train reduce report test lint all

install:
	$(PY) -m pip install -e ".[dev,notebook]"
download:
	$(CLI) download
prepare:
	$(CLI) prepare
validate:
	$(CLI) validate
train:
	$(CLI) train --model all
reduce:
	$(CLI) reduce
report:
	$(CLI) report
test:
	$(PY) -m compileall -q src app.py
	$(PY) -m pytest -q
lint:
	$(PY) -m ruff check .
all: download prepare validate train reduce report test

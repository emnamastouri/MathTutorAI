PY ?= python

.PHONY: test reproduce dataset

test:
	$(PY) scripts/run_tests.py

reproduce:
	$(PY) scripts/reproduce_cpu.py --out results/cpu

dataset:
	$(PY) scripts/fetch_dataset.py

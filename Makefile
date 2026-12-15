.PHONY: install test demo download run report interpret all wrds-rv robustness
install:
	pip install -r requirements.txt && pip install -e . --no-deps
test:
	python -m pytest
# Offline demo on synthetic data (pipeline check only; results are NOT research results)
demo:
	volreg run --config configs/fast.yaml --source synthetic --out results/demo \
	  --test-start 2010-01-01 --assets SPY AAPL
	volreg report --config configs/fast.yaml --source synthetic --out results/demo
download:
	volreg download
run:
	volreg run --out results/main
report:
	volreg report --out results/main
interpret:
	volreg interpret --out results/main --interp-model gbm --interp-cutoff 2015-01-01
all: download run report interpret
wrds-rv:
	volreg wrds-rv --symbols SPY --rv-start 2003-01-01 --out data/rv_5min.csv
robustness:
	volreg robustness --rv-path data/rv_5min.csv --out results/robust

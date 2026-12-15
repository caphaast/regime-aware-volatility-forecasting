# Where Does Machine Learning Actually Help?

### Regime-Dependent Equity Volatility Forecasting

A systematic comparison of econometric and machine learning models for forecasting equity variance across market regimes and investment horizons.

The central research question is whether machine learning improves volatility forecasts through greater model complexity or through access to richer predictive information — and whether those improvements persist across market conditions.

## Key Findings

The empirical study covers **11 equity assets, 24 model–feature configurations, three forecasting horizons, and approximately 3.58 million out-of-sample predictions** over the 2008–2025 evaluation period.

- **Regularized linear models lead on log-MSE.** Ridge and Elastic Net outperform more complex tree ensembles and neural networks in the pooled evaluation.
- **Additional information matters.** Feature ablations suggest that returns, VIX and macroeconomic indicators contribute more to forecasting improvements than nonlinear model complexity alone.
- **Market regimes matter.** Ridge reduces five-day log-MSE by 11.26% relative to HAR in high-volatility regimes, compared with 6.11% in medium-volatility regimes.
- **Forecast horizon and loss function matter.** The benefits of machine learning weaken at the 22-day horizon, and model rankings differ between log-MSE and QLIKE.

### Out-of-sample performance

Percentage reduction in pooled log-MSE relative to the Heterogeneous Autoregressive (HAR) benchmark. Positive values indicate improved forecasts. ML models below use the full feature set.

| Model | 1 day | 5 days | 22 days |
|:--|--:|--:|--:|
| Ridge | **6.90%** | 8.57% | 3.12% |
| Elastic Net | 6.81% | **8.72%** | **4.31%** |
| Lasso | 6.63% | 7.78% | 2.49% |
| Multilayer perceptron | 6.19% | 7.45% | −2.70% |
| Gradient-boosted trees | 4.68% | 2.86% | −5.96% |
| Random forest | 3.58% | 1.82% | −3.72% |
| HAR | 0.00% | 0.00% | 0.00% |

Across all feature configurations, Elastic Net without the final feature block achieves a slightly higher five-day improvement of 8.75%.

### Performance across volatility regimes

![Five-day forecast skill by volatility regime](results/main/figures/r2_by_regime_h5.png)

### Feature ablation

![Feature-group ablation results](results/main/figures/ablation_ladder.png)

See the [full results summary](results/main/summary.md), [evaluation tables](results/main/tables/) and [figures](results/main/figures/) for detailed results.

## Experimental Design

| Component | Specification |
|:--|:--|
| Asset universe | SPY, AAPL, MSFT, JPM, XOM, JNJ, PG, WMT, GE, HD, T |
| Historical data | 1999–2025, including feature warm-up |
| Out-of-sample evaluation | 2008–2025 |
| Forecast horizons | 1, 5 and 22 trading days |
| Primary target | Garman–Klass range-based variance |
| Validation | Expanding-window walk-forward evaluation |
| Model refitting | Monthly |
| Hyperparameter tuning | Annually by default, using gapped inner walk-forward folds |
| Evaluation metrics | Log-MSE, QLIKE and out-of-sample skill relative to HAR |
| Statistical evaluation | Diebold–Mariano tests and Model Confidence Set |

### Models

| Family | Models |
|:--|:--|
| Naive benchmarks | Random walk, expanding mean |
| Econometric | GARCH, GJR-GARCH, HAR, HAR-X |
| Regularized linear | Ridge, Lasso, Elastic Net |
| Tree ensembles | Random forest, gradient-boosted trees |
| Neural networks | Multilayer perceptron |

Each ML model is evaluated using both HAR-only and full feature sets. Elastic Net and gradient-boosted trees additionally undergo incremental feature-group ablation to distinguish the contribution of information from that of model complexity.

### Data and features

Market data are obtained from [Yahoo Finance](https://finance.yahoo.com/) and macroeconomic series from [FRED](https://fred.stlouisfed.org/). The feature set includes trailing variance over daily, weekly and monthly windows; lagged returns; VIX; Treasury yields and term and credit spreads; volume; overnight gaps; and available calendar features.

The primary target is the log of average future daily Garman–Klass variance over each forecast horizon. This OHLC-based estimator measures open-to-close variance rather than directly observed intraday realized variance.

### Time-series validation and leakage controls

- Features at forecast origin `t` use information available through the close of `t`, with macroeconomic observations lagged an additional day.
- A training observation at `i` is eligible only when its entire forward target has been realized (`i + h <= t`).
- Inner hyperparameter tuning uses chronological folds with horizon-dependent gaps, rather than random cross-validation.
- Volatility regimes are assigned using trailing VIX observations only.
- Unit tests check feature stability under truncation and future-data perturbations, as well as forecast stability under changes to future observations.

Log forecasts are converted to variance forecasts for QLIKE using a smearing correction estimated from inner-validation residuals. GARCH forecasts are rescaled using the historical ratio of range-based variance to squared returns to improve comparability.

### Regime and statistical analysis

Low-, medium- and high-volatility regimes are defined by terciles of the VIX percentile rank within a trailing 1,260-trading-day window. Historical episode analysis covers the global financial crisis (September 2008–June 2009), the COVID-19 market disruption (February–June 2020, with a February–April shock subsample), and calendar year 2022.

Forecast comparisons use Diebold–Mariano tests with HAC variance estimates and a small-sample correction. Model Confidence Sets use a moving-block bootstrap and are calculated for SPY at each horizon under both loss functions. Permutation importance and partial dependence provide additional interpretation of boosted-tree forecasts.

## Repository Structure

```text
vol-regime-ml/
├── configs/                 # Experiment configurations
├── data/                    # Local data inputs and calendar template
├── src/volreg/
│   ├── data.py              # Data acquisition and dataset assembly
│   ├── volatility.py        # Range-based variance estimators
│   ├── features.py          # Feature engineering and targets
│   ├── splits.py            # Chronological validation and training eligibility
│   ├── models/              # Econometric and ML implementations
│   ├── pipeline.py         # Resumable walk-forward forecasting
│   ├── regimes.py          # Market regime classification
│   ├── evaluation/         # Metrics, statistical tests and reporting
│   └── interpret.py        # Model interpretation
├── tests/                   # Unit and leakage tests
├── results/main/            # Main experiment outputs
├── Makefile
├── pyproject.toml
└── requirements.txt
```

## Reproducing the Experiments

Python 3.10 or later is required. From the repository root, create a virtual environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
python -m pytest
```

Run the offline synthetic-data demonstration to check the pipeline:

```bash
make demo
```

The synthetic demonstration is a pipeline validation exercise, not empirical evidence for the research findings.

### Full empirical experiment

```bash
volreg download
volreg run --out results/main
volreg report --out results/main
volreg interpret --out results/main
```

For a smaller three-asset, two-horizon experiment:

```bash
volreg run --config configs/fast.yaml --out results/fast
volreg report --out results/fast
```

Custom YAML configurations are layered over `configs/default.yaml`. Full experiments are computationally intensive; completed asset/model results are cached locally so interrupted runs can be resumed.

Raw market data, proprietary data, prediction-level files and intermediate caches are intended to remain local rather than be distributed with the repository. Data downloads require internet access and are subject to the respective providers' terms.

## Limitations and Future Research

- **Variance measurement:** The reported results use Garman–Klass variance. A matched-sample robustness experiment using five-minute realized variance is implemented but has not been completed because WRDS TAQ access was unavailable during the study. The pipeline also supports the Parkinson estimator as an alternative target.
- **Scheduled monetary policy announcements:** The FOMC calendar is incomplete, so the announcement indicator is excluded from the reported experiments.
- **Asset selection:** The contemporary large-cap universe introduces survivorship and selection bias, limiting generalization to the broader equity market.
- **Macroeconomic vintages:** Lagging macroeconomic data reduces timing leakage but does not fully address revisions to historical observations.
- **Benchmark comparability:** GARCH uses close-to-close returns, while Garman–Klass measures open-to-close variance. Rescaling mitigates but does not eliminate this difference.
- **Economic significance:** Forecast accuracy improvements do not establish trading profitability or portfolio-level benefits.

### Optional intraday robustness experiment

The framework supports a separate matched-sample comparison of Garman–Klass and five-minute realized variance. Both targets are evaluated using identical dates, training windows and regimes, with forecast skill measured against each target's own HAR benchmark.

With an authorized WRDS account, the intended workflow is:

```bash
pip install wrds
volreg wrds-rv --symbols SPY --rv-start 2003-01-01 --out data/rv_5min.csv
volreg robustness --rv-path data/rv_5min.csv --out results/robust
```

The WRDS integration has mock-based tests but has not been validated against a live WRDS schema. Table names, columns and trade-cleaning rules should be verified before use. Intraday variance is calculated from five-minute regular-session trade prices, excluding overnight returns. The optional LSTM implementation is also outside the reported empirical results.

## Technology Stack

Python · NumPy · pandas · SciPy · scikit-learn · arch · LightGBM · XGBoost · PyTorch · Matplotlib · PyArrow · pytest

---

This project is intended for empirical research and educational purposes, not investment advice.

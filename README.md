# Where Does Machine Learning Actually Help?

Regime-dependent comparison of GARCH, HAR and ML models for forecasting realized variance
at 1-, 5- and 22-day horizons. Code for the proposal: baselines (random walk, expanding mean,
GARCH, GJR-GARCH, HAR, HAR-X), regularized linear models, tree ensembles and neural nets, with a
leakage-aware walk-forward evaluation, regime/episode breakdowns, feature-group ablations,
Diebold-Mariano tests and the Model Confidence Set.

## Quick start

```bash
pip install -r requirements.txt && pip install -e . --no-deps
python -m pytest                      # ~25 s, tests, no internet needed

make demo                             # offline end-to-end run on SYNTHETIC data (pipeline check only)

volreg download                       # Yahoo Finance + FRED -> data/raw/ (needs internet)
volreg run --out results/main         # walk-forward forecasts (long; resumable)
volreg report --out results/main      # tables, figures, summary.md
volreg interpret --out results/main   # permutation importance + partial dependence
```

`volreg run --config configs/fast.yaml` is a cheaper 3-asset, 2-horizon version. Any YAML you pass
is layered over `configs/default.yaml`.

## Layout

| Path | What it does | Proposal section |
|---|---|---|
| `src/volreg/volatility.py` | Garman-Klass / Parkinson variance proxies, OHLC cleaning | 3.1 |
| `src/volreg/data.py` | Yahoo + FRED download, cache, dataset assembly, optional 5-min RV override | 3.1 |
| `src/volreg/features.py` | HAR / return / VIX / volume / gap / macro / calendar features, log-mean RV targets | 3.1 |
| `src/volreg/splits.py` | Monthly refit groups, training-row rule, gapped inner walk-forward folds | 3.2 |
| `src/volreg/models/` | GARCH (`arch`), baselines, sklearn/LightGBM/PyTorch models, tuning wrapper | 3.2 |
| `src/volreg/pipeline.py` | One walk-forward engine for every model; resumable per-model cache | 3.2 |
| `src/volreg/evaluation/` | MSE(log), QLIKE, OOS R² vs HAR, DM-HAC, MCS, tables and figures | 3.3 |
| `src/volreg/regimes.py` | Low/medium/high from trailing 5-year VIX percentile | 3.3 |
| `src/volreg/interpret.py` | Permutation importance (all rows and high-vol rows), partial dependence | 3.3 |
| `tests/` | Unit tests, written before the layer above them (splits and lags first) | 3.2 |

Model identifiers are `name|feature_set`, e.g. `gbm|full`, `enet|har_ret_vix`, `har|har`.
HAR (`har|har`) is the benchmark for every R²_OOS.

## How leakage is prevented (and tested)

* Features at row *t* use only information through the close of *t*; macro series are lagged one
  extra day; the calendar block describes the *next* day (scheduled, so known in advance).
* A row *i* is a training row at a refit only if `i + h <= first forecast origin`, i.e. its h-day
  target is fully realized (`splits.train_positions`).
* Inner tuning folds train on rows with `i + h <= val_start` (a gap of h days); no random K-fold.
* Regime labels use a trailing window that includes only past VIX values.
* Tests: `test_features_leakage.py` rebuilds features on truncated and on future-shocked data and
  checks that every earlier row is unchanged; `test_models_pipeline.py::test_future_perturbation...`
  alters all data after day T and checks forecasts issued before T are identical.

## Decisions you should know about (deviations / interpretations of the proposal)

1. **Hyperparameter re-tuning cadence.** Models are refit every month (expanding window) as
   proposed, but re-tuned every `evaluation.tune_every` refits (default 12 = annually) to keep
   runtime sane. Set `tune_every: 1` to tune every month.
2. **HAR features** use the log of the trailing *mean* RV over 1/5/22 days (as in Corsi), not the
   mean of log RV.
3. **GARCH** is estimated monthly on returns up to the refit date, then filtered forward with
   fixed parameters; h-day variance is the average of the analytic 1..h-step forecasts. Because
   close-to-close GARCH variance and the range-based proxy have different scales, forecasts are
   rescaled by `mean(RV)/mean(r²)` over the estimation window (`garch_rescale`). Its "log forecast"
   is `log(variance forecast)` with no Jensen correction, which slightly disadvantages GARCH in
   log-MSE; QLIKE is unaffected by this.
4. **Mapping log forecasts to variance (for QLIKE):** `exp(ŷ + b)` where `b = log mean(exp(resid))`
   (Duan smearing) from the inner validation residuals. Turn off with `bias_correction: false`.
5. **Regimes:** terciles of the VIX's percentile rank within its trailing 1260 days.
   Episodes (config): `2008-09` (Sep 2008-Jun 2009), `2020` (Feb-Jun), `2022` (calendar year), plus
   the robustness slice `2020_shock` (Feb-Apr 2020, the initial COVID crash; it overlaps `2020`).
6. **DM test:** `d_t = loss_model - loss_HAR` (negative = model better), Bartlett HAC with lag
   `max(h-1, 4(T/100)^(2/9))`, Harvey-Leybourne-Newbold correction. Reported for MSE(log) and QLIKE.
7. **MCS:** T_max statistic, moving-block bootstrap (block `max(10,h)`), computed per horizon for
   the primary asset (SPY) on both losses.
8. **Ablation ladder:** `har -> har_ret -> har_ret_vix -> har_ret_vix_macro -> full`, run for the
   models in `models.ablation_models` (default elastic net and boosted trees). Every ML model also
   runs on HAR-only features (nonlinearity vs information). `har_x` = HAR + VIX with OLS.
9. **Survivorship:** the default stock list is today's large caps (AAPL, MSFT, JPM, XOM, JNJ, PG,
   WMT, GE, HD, T), which has survivorship/selection bias. Worth a sentence in the write-up.

## Intraday RV and the estimator-robustness check

Design: the **main results stay on the Garman-Klass target over the full 2000-2025 sample.** The
intraday check is a *separate, matched-sample* experiment, so that nothing about the main results
is sacrificed for intraday coverage.

```bash
# 1. Build the 5-minute RV file (needs a WRDS account; SPY first, add tickers with --symbols)
pip install wrds
volreg wrds-rv --symbols SPY --rv-start 2003-01-01 --out data/rv_5min.csv   # resumable; slow
#    (no WRDS? compute from your own trades: volreg trades-rv --trades trades.parquet --asset SPY)

# 2. Run both targets on identical rows, then compare
volreg robustness --rv-path data/rv_5min.csv --out results/robust
```

What `robustness` does:
* Builds the GK target and the 5-min-RV target for each asset in the file (SPY by default).
* Keeps **only dates where both exist** (reporting any interior days lost), so both targets get the
  *same* training window, test origins and VIX regimes. Absolute losses are not comparable across
  targets, so the comparison is on skill vs each target's own HAR.
* Runs the full pipeline twice (`results/robust/gk`, `results/robust/rv5`), each with its own
  `summary.md`, then writes `results/robust/robustness/`: overall / by-regime / by-episode skill
  side by side, Spearman rank agreement and sign agreement, best model under each target, DM-verdict
  confusion table, MCS overlap (Jaccard), and the scatter `r2_gk_vs_rv5.png`.
* `robustness.min_train` (default 750 rows) lets the first training window be shorter, since the
  matched sample starts where intraday data start (WRDS millisecond TAQ starts around 2003, so
  2008 test origins leave only ~4 years of training; if coverage starts later, lower it or move
  `evaluation.test_start`, and say so in the write-up).
* The test slice means the matched sample's initial window differs from the main run's (2000-2007).
  Differences between the main GK results and the matched GK results are therefore a *sample* effect,
  while differences between the matched GK and matched RV5 results are a *target* effect.

Sampling convention (`src/volreg/intraday.py`): last trade per 5-minute bin over 09:30-16:00 ET,
first trade of the session as the anchor, empty bins forward-filled, early-close days use their
shorter session, days with fewer than 40 non-empty bins are dropped. Like Garman-Klass this is an
open-to-close measure, so both targets exclude the overnight return.

**WRDS caveat:** `wrds_rv.py` was written without access to WRDS. The SQL targets
`taqm_YYYY.ctm_YYYYMMDD` with `sym_root, sym_suffix, time_m, price, tr_corr` and aggregates to <=79
rows per day inside the database. The binning/RV/checkpointing logic is unit-tested with a mock
connection, but the table and column names (and cleaning rules, e.g. sale-condition filters) must be
checked against your WRDS schema browser; they are all overridable under `wrds:` in the config.

## Things you need to do / check

* **FOMC dates:** `data/fomc_dates.csv` is an empty template (header `date`). I did not hard-code
  dates from memory. Fill it with scheduled announcement dates (one `YYYY-MM-DD` per line, from
  federalreserve.gov). Until you do, the `fomc_next` feature is dropped with a warning; everything
  else runs.
* **Intraday RV (5-minute, WRDS TAQ):** see "Intraday RV and the estimator-robustness check" below.
  The Parkinson robustness check is still available via `features.rv_estimator: parkinson`.
* **Downloads were not tested here.** The sandbox this was built in had no access to Yahoo or FRED,
  so `data.py`'s downloaders are written against the documented `yfinance` / FRED CSV interfaces
  but have never been run. Everything downstream was exercised on synthetic data
  (`volreg.synthetic`). If `volreg download` misbehaves, check column handling in
  `data.download_yahoo` / `download_fred` first.
* The LSTM (`models: ml: [..., lstm]`) is implemented and unit-tested for window alignment, but was
  not run at scale. It is off by default (stretch goal).

## Runtime expectations

Measured on a small sandbox: 2 assets x 2 horizons x 4 years of test data with annual-or-rarer
tuning took ~3 minutes with 2 workers (random forest and the torch MLP are the slow parts).
The full default config (11 assets, 3 horizons, 17 test years, ~40 model/feature-set combinations)
is likely a few hours on 4 cores. Tips: use `configs/fast.yaml`, lower `rf_n_estimators`, raise
`tune_every`, or drop `rf`. Runs are **resumable**: finished (asset, model) results are cached in
`results/<run>/cache/` keyed by a hash of the settings that change forecasts, so rerunning
`volreg run` after a crash or timeout continues where it stopped (`--no-resume` to ignore).

## Outputs

`results/<run>/predictions/<asset>.parquet` (one row per asset, horizon, model, origin date),
`regimes.csv`, `tables/*.csv` (overall, by asset, by regime, by episode, DM vs HAR, MCS),
`figures/*.png`, `summary.md`, and `interpretation/*` after `volreg interpret`.

## About the synthetic demo

`volreg.synthetic` simulates log-volatility with long memory, leverage, crisis shocks and a VIX that
is a noisy function of expected volatility. It exists to test the pipeline (e.g. VIX-based models
beating HAR is *built in*). Do not report results from it.

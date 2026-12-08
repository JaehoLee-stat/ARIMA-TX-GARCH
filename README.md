# ARIMA-TX-GARCH

**Paper:** Modeling and forecasting for European Carbon Emission Allowance futures by time-series models: Optimal correlation-threshold and exogenous variable approach  
**Journal:** Applied Stochastic Models in Business and Industry

Selected research code for the supplied revision manuscript and supplementary analysis. This collection retains the original statistical calculations and parameter settings, with unused code, comments and duplicate plots removed. Computation runs sequentially, with native numerical libraries limited to one thread.

## Data

Daily EUA and Brent futures prices, **2019-01-02 to 2024-12-31**:

- [EUA historical data](https://www.investing.com/commodities/carbon-emissions-historical-data)
- [Brent historical data](https://www.investing.com/commodities/brent-oil-historical-data)

Data are **not included** because redistribution permission has not been established. Obtain the data under the provider's applicable terms and confirm the historical instrument/contract-series definition. Place the following CSV files beside the notebooks:

| Filename | Required columns | Historical input rows |
| --- | --- | ---: |
| EU_Carbon Emissions Futures Historical Data_sort.csv | Date, Close | 1544 |
| Brent_futures_Historical Data_sort.csv | Date, Close | 1550 |

The original EUA file uses month/day/year dates; Brent uses year.month.day dates. If a download uses `Price` for the closing-price column, supply the historical schema with that column named `Close`.

Each notebook independently reads the inputs, parses and sorts dates, converts numeric columns, aligns to the **union** of dates, linearly interpolates, and forward/backward fills. The historical inputs produce 1551 aligned prices and 1550 first differences. Do not substitute an inner join. Outlier interpolation belongs only to the supplementary sensitivity analysis.

## Files

| File | Role |
| --- | --- |
| 01_data_analysis.ipynb | Preprocessing, price/difference plots, rolling correlations, descriptive statistics, ADF and AutoARIMA selection |
| 02_estimation_and_optimization.ipynb | TX decomposition, MLE/OLSE/WLSE, residual GARCH, grid search and optimization plots |
| 03_model_comparison.ipynb | ARIMA/X/TX fits and variance-loss comparisons; redundant fitted-price plots removed |
| 04_forecasting.ipynb | Sequential rolling forecasts, point/interval evaluation and forecast plots |
| 05_diagnostics_and_sensitivity.ipynb | Data and standardized-residual diagnostics, outlier sensitivity |
| TS_utils.py | Shared differences, statistics, TX plots and ARIMA fit metrics |
| TS_test.py | ADF helper |
| arima_garch_pipeline.py | AutoARIMA selection and summaries |
| arima_tx_grid_final.py | TX estimators, grid search, result sorting and optimization plots |
| arima_tx_printing.py | Estimation summaries |
| arima_tx_forecasting_final.py | Sequential forecast driver, forecast estimators, evaluation and interval plotting |
| Outlier_analysis.py | Outlier detection, interpolation and GARCH sensitivity |

Notebook metadata identifies the original source cells and their positions in GitHub01. Outputs and execution counts are cleared. The only needed function from `arima_tx_grid_feasible.py`, `show_sorted`, is retained in `arima_tx_grid_final.py`; the unused module is omitted. The existing sequential forecast driver replaces the parallel notebook driver and keeps results in memory, without Joblib save/reload steps. Per-fit grid summaries and repetitive forecast messages are suppressed; estimation failures and warnings remain visible.

## Environment

The limited execution checks used **Python 3.9.6**, with NumPy 1.26.4, pandas 2.3.3, SciPy 1.13.1, matplotlib 3.9.4, statsmodels 0.14.5, arch 7.2.0, pmdarima 2.0.4, scikit-learn 1.6.1, JupyterLab 4.4.3 and nbformat 5.10.4. `threadpoolctl` 3.6.0 is also required to limit native numerical threads. These are the checked environment's versions, not a claim about every historical run. Python 3.13 execution was not validated.

## Running

Start JupyterLab in this folder (`python -m jupyterlab`). Keep all Python modules beside the notebooks, use a fresh kernel for each notebook, and work through 01 to 05. The data overview plots appear only in 01; later notebooks retain the input preparation needed for independent execution.

- **Notebook 02's grid-search cell is active and expensive.** It retains ell=100,...,500 and rho0=-0.30,...,0.50 in steps of 0.01, with the original feasibility restriction. It writes `final_1_grid_eua_ALL.csv` and the original per-estimator CSVs for the subsequent summaries and plots. No cached results are supplied. To inspect fixed-pair fits only, skip the grid/search-summary and optimization-plot sections.
- Notebook 04 retains windows 200,225,...,1250 and alpha=0.05,0.20. All 15 variants run sequentially. The full run can take a long time; its table and plot cells use the in-memory `forecast_results` dictionary.
- Plotting uses relative paths; required output directories are created by the relevant code. No generated result or figure files are distributed.
- The original ADF significance setting, AutoARIMA arguments, residual-evaluation cutoffs and separate main/supplementary QLIKE formulas are retained. Their interpretation must be reconciled with the manuscript before claiming complete numerical reproduction.

Limited execution checks passed for preprocessing, plots, fixed-pair fits and diagnostics. At (ell,rho0)=(117,0.17), all six MLE/OLSE/WLSE fit metrics matched the original stored grid rows exactly. All 15 forecast variants ran sequentially at m=750 and alpha=0.05 (800 one-step forecasts each); all nine evaluated metrics matched the original saved notebook values to six decimal places. Optimization summaries and plots were checked using the original stored grid results. The full grid search, full forecasting window/alpha range and output-file writing were not executed. Validation read original inputs/results in place with file output disabled; no data or executed outputs are included. Complete end-to-end manuscript reproduction is not claimed.

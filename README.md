# ARIMA-TX-GARCH

**Paper:** Modeling and forecasting for European Carbon Emission Allowance futures by time-series models: Optimal correlation-threshold and exogenous variable approach  
**Journal:** Applied Stochastic Models in Business and Industry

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

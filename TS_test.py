from typing import Dict, Any
import numpy as np
import pandas as pd

from statsmodels.tsa.stattools import adfuller

__all__ = ['check_stationarity']

def check_stationarity(data, signif: float = 0.05) -> Dict[str, Any]:
    if isinstance(data, pd.DataFrame):
        data = data.iloc[:, 0]
    if not isinstance(data, (list, np.ndarray, pd.Series)):
        raise ValueError("Data must be a list, array or Series.")

    s = pd.Series(data, dtype="float64").dropna()
    adf_stat, p_value, usedlag, nobs, crit_vals, icbest = adfuller(s)
    print(f"ADF test statistic: {adf_stat:.4f}, p-value: {p_value:.4f}")
    print(f"Critical values: {crit_vals}")
    if p_value < signif:
        print("Stationary (no unit root)")
    else:
        print("Nonstationary (unit root present)")

    return {
        "adf_stat": adf_stat,
        "p_value": p_value,
        "usedlag": usedlag,
        "nobs": nobs,
        "crit_values": crit_vals,
        "icbest": icbest,
        "stationary": bool(p_value < signif),
    }

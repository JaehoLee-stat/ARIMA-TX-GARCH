from typing import Sequence, Dict

import numpy as np
from scipy.stats import norm
from scipy.stats import t as student_t

from statsmodels.tsa.arima.model import ARIMA
from arch import arch_model

import arima_tx_grid_final as txf

def run_all_forecasting_models(
    *,
    Y_diff,
    X_levels,
    W_diff,
    window_list: Sequence[int],
    alpha_list: Sequence[float],

    tx_params: Dict[str, Dict[str, float]] = None,
):

    if tx_params is None:
        tx_params = {
            "MLE":  {"ell": 235, "rho0": 0.17, "lag": 1},
            "OLSE": {"ell": 117, "rho0": 0.17, "lag": 1},
            "WLSE": {"ell": 117, "rho0": 0.17, "lag": 1},
        }

    forecast_results = {}

    for window in window_list:
        for alpha in alpha_list:

            res = ARIMA_forecasting(
                Y_diff=Y_diff,
                X_levels=X_levels,
                in_sample=window,
                alpha=alpha
            )
            forecast_results[("ARIMA", None, None, window, alpha)] = res

            for dist in ["normal", "t"]:
                res = ARIMA_forecasting_MLE_GARCH(
                    Y_diff=Y_diff,
                    X_levels=X_levels,
                    in_sample=window,
                    alpha=alpha,
                    dist=dist
                )
                forecast_results[("ARIMA-GARCH", "MLE", dist, window, alpha)] = res

            res = ARIMAX_forecasting_MLE(
                Y_diff=Y_diff,
                X_levels=X_levels,
                W_diff=W_diff,
                in_sample=window,
                alpha=alpha
            )
            forecast_results[("ARIMA-X", "MLE", None, window, alpha)] = res

            for dist in ["normal", "t"]:
                res = ARIMAX_forecasting_MLE_GARCH(
                    Y_diff=Y_diff,
                    X_levels=X_levels,
                    W_diff=W_diff,
                    in_sample=window,
                    alpha=alpha,
                    dist=dist
                )
                forecast_results[("ARIMA-X-GARCH", "MLE", dist, window, alpha)] = res

            for method, p in tx_params.items():

                if method == "MLE":
                    res = tx_forecasting_MLE(
                        Y_diff=Y_diff,
                        X_levels=X_levels,
                        W_diff=W_diff,
                        in_sample=window,
                        alpha=alpha,
                        **p
                    )

                elif method == "OLSE":
                    res = tx_forecasting_olse(
                        Y_diff=Y_diff,
                        X_levels=X_levels,
                        W_diff=W_diff,
                        in_sample=window,
                        alpha=alpha,
                        **p
                    )

                elif method == "WLSE":
                    res = tx_forecasting_wlse(
                        Y_diff=Y_diff,
                        X_levels=X_levels,
                        W_diff=W_diff,
                        in_sample=window,
                        alpha=alpha,
                        **p
                    )

                forecast_results[("ARIMA-TX", method, None, window, alpha)] = res

            for method, p in tx_params.items():
                for dist in ["normal", "t"]:

                    if method == "MLE":
                        res = tx_forecasting_MLE_GARCH(
                            Y_diff=Y_diff,
                            X_levels=X_levels,
                            W_diff=W_diff,
                            in_sample=window,
                            alpha=alpha,
                            dist=dist,
                            **p
                        )

                    elif method == "OLSE":
                        res = tx_forecasting_olse_GARCH(
                            Y_diff=Y_diff,
                            X_levels=X_levels,
                            W_diff=W_diff,
                            in_sample=window,
                            alpha=alpha,
                            dist=dist,
                            **p
                        )

                    elif method == "WLSE":
                        res = tx_forecasting_wlse_GARCH(
                            Y_diff=Y_diff,
                            X_levels=X_levels,
                            W_diff=W_diff,
                            in_sample=window,
                            alpha=alpha,
                            dist=dist,
                            **p
                        )

                    forecast_results[
                        ("ARIMA-TX-GARCH", method, dist, window, alpha)
                    ] = res

    return forecast_results

def compute_forecast_metrics(
    X_true,
    X_hat,
    lower,
    upper,
    alpha=0.05,
    sigma=None,
    eps=1e-12,
    round_digits=6
):
    X_true = np.asarray(X_true, dtype=float)
    X_hat  = np.asarray(X_hat,  dtype=float)
    lower  = np.asarray(lower,  dtype=float)
    upper  = np.asarray(upper,  dtype=float)

    if not (len(X_true) == len(X_hat) == len(lower) == len(upper)):
        raise ValueError("X_true, X_hat, lower, upper must have the same length.")

    err = X_true - X_hat
    abs_err = np.abs(err)
    sq_err = err**2

    PRMSE_k = np.sqrt(np.mean(sq_err))
    PMAE_k  = np.mean(abs_err)

    denom_level = np.where(np.abs(X_true) < eps, eps, X_true)
    RSMSE_k = np.mean((err / denom_level) ** 2)
    RSMAE_k = np.mean(np.abs(err / denom_level))

    PHMSE_k = None
    PHMAE_k = None
    if sigma is not None:
        sigma = np.asarray(sigma, dtype=float)

        if sigma.ndim == 0:
            sigma = np.full_like(X_true, float(sigma))
        if len(sigma) != len(X_true):
            raise ValueError("sigma must be scalar or have the same length as X_true.")

        denom_sig = np.where(np.abs(sigma) < eps, eps, sigma)
        PHMSE_k = np.mean((err / denom_sig) ** 2)
        PHMAE_k = np.mean(np.abs(err / denom_sig))

    inside = (X_true >= lower) & (X_true <= upper)
    CP = np.mean(inside)
    AL = np.mean(upper - lower)

    below = np.maximum(0.0, lower - X_true)
    above = np.maximum(0.0, X_true - upper)
    MIS = np.mean((upper - lower) + (2.0 / alpha) * below + (2.0 / alpha) * above)

    metrics = {
        "PRMSE_k": round(PRMSE_k, round_digits),
        "PMAE_k":  round(PMAE_k,  round_digits),

        "RSMSE_k": round(RSMSE_k, round_digits),
        "RSMAE_k": round(RSMAE_k, round_digits),

        "PHMSE_k": None if PHMSE_k is None else round(PHMSE_k, round_digits),
        "PHMAE_k": None if PHMAE_k is None else round(PHMAE_k, round_digits),

        "CP":  round(CP,  round_digits),
        "AL":  round(AL,  round_digits),
        "MIS": round(MIS, round_digits),
    }

    return metrics

def ARIMA_forecasting(Y_diff, X_levels, in_sample, alpha=0.05):

    T = len(X_levels)
    if isinstance(in_sample, int):
        n = in_sample
    elif isinstance(in_sample, (float, int)) and 0 < in_sample <= 1:
        n = int(round(in_sample * T))
    else:
        raise ValueError(f"Error in in_sample size: {in_sample}")

    list_X_hat, list_Y_hat = [], []
    X_true, Y_true = [], []
    Y_hat_p, Y_hat_pp = Y_diff[n-1], Y_diff[n-2]
    X_hat_p = X_levels[n-1]

    list_lower, list_upper = [], []

    list_sigma = []

    for i in range(T - n):

        Y_INS = Y_diff[i:i+n]
        X_INS = X_levels[i:i+n]

        res_arima = ARIMA(X_INS, order=(2,1,0), trend='n').fit()

        resid = res_arima.resid
        resid = resid[~np.isnan(resid)]

        sigma_hat = np.sqrt(res_arima.params[2])
        list_sigma.append(sigma_hat)

        phi1 = res_arima.params[0]
        phi2 = res_arima.params[1]

        Y_actual = Y_diff[i+n]
        X_actual = X_levels[i+n]

        Y_hat = phi1 * Y_hat_p + phi2 * Y_hat_pp
        X_hat = X_hat_p + Y_hat

        Y_hat_pp = Y_hat_p
        Y_hat_p  = Y_actual
        X_hat_p  = X_actual

        z = norm.ppf(1 - alpha/2)

        lower = X_hat - z * sigma_hat
        upper = X_hat + z * sigma_hat

        list_Y_hat.append(Y_hat)
        list_X_hat.append(X_hat)
        Y_true.append(Y_actual)
        X_true.append(X_actual)
        list_lower.append(lower)
        list_upper.append(upper)

    X_true = np.array(X_true)
    X_hat  = np.array(list_X_hat)
    lower  = np.array(list_lower)
    upper  = np.array(list_upper)
    sigma  = np.array(list_sigma)

    metrics = compute_forecast_metrics(
        X_true=X_true,
        X_hat=X_hat,
        lower=lower,
        upper=upper,
        alpha=alpha,
        sigma=sigma
    )

    results = {
        "metrics": metrics,
        "X_true": X_true,
        "X_hat": X_hat,
        "sigma": sigma,
        "lower": lower,
        "upper": upper
    }

    return results

def ARIMA_forecasting_MLE_GARCH(Y_diff, X_levels, in_sample, alpha=0.05, dist = "normal"):

    T = len(X_levels)
    if isinstance(in_sample, int):
        n = in_sample
    elif isinstance(in_sample, (float, int)) and 0 < in_sample <= 1:
        n = int(round(in_sample * T))
    else:
        raise ValueError(f"Error in in_sample size: {in_sample}")

    list_X_hat, list_Y_hat = [], []
    X_true, Y_true = [], []
    Y_hat_p, Y_hat_pp = Y_diff[n-1], Y_diff[n-2]
    X_hat_p = X_levels[n-1]

    list_lower, list_upper = [], []

    list_sigma = []

    for i in range(T - n):

        Y_INS = Y_diff[i:i+n]
        X_INS = X_levels[i:i+n]

        res_arima = ARIMA(X_INS, order=(2, 1, 0)).fit()

        resid = res_arima.resid
        resid = resid[~np.isnan(resid)]

        res_garch = arch_model(resid, mean = 'Zero', vol = 'Garch', p = 1, q = 1, dist = dist).fit(disp = 'off')

        forecast_var = res_garch.forecast(horizon=1).variance.iloc[-1, 0]
        sigma_t1 = np.sqrt(forecast_var)
        list_sigma.append(sigma_t1)

        phi1 = res_arima.params[0]
        phi2 = res_arima.params[1]

        Y_actual = Y_diff[i+n]
        X_actual = X_levels[i+n]

        Y_hat = phi1 * Y_hat_p + phi2 * Y_hat_pp
        X_hat = X_hat_p + Y_hat

        Y_hat_pp = Y_hat_p
        Y_hat_p  = Y_actual
        X_hat_p  = X_actual

        if dist == "normal":
            z = norm.ppf(1 - alpha/2)
        elif dist == "t":
            df = res_garch.params['nu']
            z = student_t.ppf(1 - alpha/2, df) * np.sqrt((df-2)/df)
        else:
            raise ValueError("dist must be 'normal' or 't'")

        lower = X_hat - z * sigma_t1
        upper = X_hat + z * sigma_t1

        list_Y_hat.append(Y_hat)
        list_X_hat.append(X_hat)
        Y_true.append(Y_actual)
        X_true.append(X_actual)
        list_lower.append(lower)
        list_upper.append(upper)

    X_true = np.array(X_true)
    X_hat  = np.array(list_X_hat)
    lower  = np.array(list_lower)
    upper  = np.array(list_upper)
    sigma  = np.array(list_sigma)

    metrics = compute_forecast_metrics(
        X_true=X_true,
        X_hat=X_hat,
        lower=lower,
        upper=upper,
        alpha=alpha,
        sigma=sigma
    )

    results = {
        "metrics": metrics,
        "X_true": X_true,
        "X_hat": X_hat,
        "sigma": sigma,
        "lower": lower,
        "upper": upper
    }

    return results

def ARIMAX_forecasting_MLE(Y_diff, X_levels, W_diff, in_sample, alpha=0.05, dist = "normal"):

    T = len(X_levels)
    if isinstance(in_sample, int):
        n = in_sample
    elif isinstance(in_sample, (float, int)) and 0 < in_sample <= 1:
        n = int(round(in_sample * T))
    else:
        raise ValueError(f"Error in in_sample size: {in_sample}")

    list_X_hat, list_Y_hat = [], []
    X_true, Y_true = [], []
    Y_hat_p, Y_hat_pp = Y_diff[n-1], Y_diff[n-2]
    X_hat_p = X_levels[n-1]

    list_lower, list_upper = [], []

    list_sigma = []

    for i in range(T - n):

        Y_INS = Y_diff[i:i+n]
        X_INS = X_levels[i:i+n]
        W_INS = W_diff[i:i+n]
        W_INS.name = 'x1'

        res_arima = ARIMA(X_INS, order=(2, 1, 0), exog=W_INS).fit()

        resid = res_arima.resid.dropna()

        sigma_hat = np.sqrt(res_arima.params['sigma2'])
        list_sigma.append(sigma_hat)

        parmas = res_arima.params
        phi1 = res_arima.params['ar.L1']
        phi2 = res_arima.params['ar.L2']
        gamma1 = res_arima.params['x1']

        Y_actual = Y_diff[i+n]
        X_actual = X_levels[i+n]

        Y_hat = phi1 * Y_hat_p + phi2 * Y_hat_pp + gamma1 * W_INS.iloc[-1]

        X_hat = X_hat_p + Y_hat

        Y_hat_pp = Y_hat_p
        Y_hat_p  = Y_actual
        X_hat_p  = X_actual

        z = norm.ppf(1 - alpha/2)

        lower = X_hat - z * sigma_hat
        upper = X_hat + z * sigma_hat

        list_Y_hat.append(Y_hat)
        list_X_hat.append(X_hat)
        Y_true.append(Y_actual)
        X_true.append(X_actual)
        list_lower.append(lower)
        list_upper.append(upper)

    X_true = np.array(X_true)
    X_hat  = np.array(list_X_hat)
    lower  = np.array(list_lower)
    upper  = np.array(list_upper)

    sigma  = np.array(list_sigma)

    metrics = compute_forecast_metrics(
        X_true=X_true,
        X_hat=X_hat,
        lower=lower,
        upper=upper,
        alpha=alpha,
        sigma=sigma
    )

    results = {
        "metrics": metrics,
        "X_true": X_true,
        "X_hat": X_hat,
        "sigma": sigma,
        "lower": lower,
        "upper": upper
    }

    return results

def ARIMAX_forecasting_MLE_GARCH(Y_diff, X_levels, W_diff, in_sample, alpha=0.05, dist = "normal"):

    T = len(X_levels)
    if isinstance(in_sample, int):
        n = in_sample
    elif isinstance(in_sample, (float, int)) and 0 < in_sample <= 1:
        n = int(round(in_sample * T))
    else:
        raise ValueError(f"Error in in_sample size: {in_sample}")

    list_X_hat, list_Y_hat = [], []
    X_true, Y_true = [], []
    Y_hat_p, Y_hat_pp = Y_diff[n-1], Y_diff[n-2]
    X_hat_p = X_levels[n-1]

    list_lower, list_upper = [], []

    list_sigma = []

    for i in range(T - n):

        Y_INS = Y_diff[i:i+n]
        X_INS = X_levels[i:i+n]
        W_INS = W_diff[i:i+n]
        W_INS.name = 'x1'

        res_arima = ARIMA(X_INS, order=(2, 1, 0), exog=W_INS).fit()

        resid = res_arima.resid.dropna()

        res_garch = arch_model(resid, mean = 'Zero', vol = 'Garch', p = 1, q = 1, dist = dist).fit(disp = 'off')

        forecast_var = res_garch.forecast(horizon=1).variance.iloc[-1, 0]
        sigma_t1 = np.sqrt(forecast_var)
        list_sigma.append(sigma_t1)

        parmas = res_arima.params
        phi1 = res_arima.params['ar.L1']
        phi2 = res_arima.params['ar.L2']
        gamma1 = res_arima.params['x1']

        Y_actual = Y_diff[i+n]
        X_actual = X_levels[i+n]

        Y_hat = phi1 * Y_hat_p + phi2 * Y_hat_pp + gamma1 * W_INS.iloc[-1]

        X_hat = X_hat_p + Y_hat

        Y_hat_pp = Y_hat_p
        Y_hat_p  = Y_actual
        X_hat_p  = X_actual

        if dist == "normal":
            z = norm.ppf(1 - alpha/2)
        elif dist == "t":
            df = res_garch.params['nu']
            z = student_t.ppf(1 - alpha/2, df) * np.sqrt((df-2)/df)
        else:
            raise ValueError("dist must be 'normal' or 't'")

        lower = X_hat - z * sigma_t1
        upper = X_hat + z * sigma_t1

        list_Y_hat.append(Y_hat)
        list_X_hat.append(X_hat)
        Y_true.append(Y_actual)
        X_true.append(X_actual)
        list_lower.append(lower)
        list_upper.append(upper)

    X_true = np.array(X_true)
    X_hat = np.array(list_X_hat)
    lower = np.array(list_lower)
    upper = np.array(list_upper)

    sigma  = np.array(list_sigma)

    metrics = compute_forecast_metrics(
        X_true=X_true,
        X_hat=X_hat,
        lower=lower,
        upper=upper,
        alpha=alpha,
        sigma=sigma
    )

    results = {
        "metrics": metrics,
        "X_true": X_true,
        "X_hat": X_hat,
        "sigma": sigma,
        "lower": lower,
        "upper": upper
    }

    return results

def tx_forecasting_MLE(Y_diff, X_levels, W_diff, ell, rho0, lag, in_sample, alpha=0.05):

    T = len(X_levels)
    if isinstance(in_sample, int):
        n = in_sample
    elif isinstance(in_sample, (float, int)) and 0 < in_sample <= 1:
        n = int(round(in_sample * T))
    else:
        raise ValueError(f"Error in in_sample size: {in_sample}")

    list_X_hat, list_Y_hat = [], []
    X_true, Y_true = [], []
    Y_hat_p, Y_hat_pp = Y_diff[n-1], Y_diff[n-2]
    X_hat_p = X_levels[n-1]

    list_sigma = []

    z = norm.ppf(1 - alpha/2)
    list_lower, list_upper = [], []

    for i in range(T - n):
        Y_INS = Y_diff[i:i+n]
        X_INS = X_levels[i:i+n]
        W_INS = W_diff[i:i+n]

        tx, Wt_tx, X_aligned, Exo_aligned = txf.tx_split(
            Y_diff=Y_INS, X_levels=X_INS, W_diff=W_INS,
            ell=ell, rho0=rho0, lag=lag
        )

        res = ARIMA(X_aligned, order=(2, 1, 0), exog=Exo_aligned).fit()

        phi1 = res.params['ar.L1']
        phi2 = res.params['ar.L2']
        gamma1 = res.params['exo.tx1']
        gamma2 = res.params['exo.tx2']

        sigma_t1 = np.sqrt(res.params['sigma2'])
        list_sigma.append(sigma_t1)

        Y_actual = Y_diff[i+n]
        X_actual = X_levels[i+n]

        Y_hat = phi1 * Y_hat_p + phi2 * Y_hat_pp + gamma1 * Wt_tx['exo.tx1'].iloc[-1] + gamma2 * Wt_tx['exo.tx2'].iloc[-1]

        X_hat = X_hat_p + Y_hat

        Y_hat_pp = Y_hat_p
        Y_hat_p  = Y_actual
        X_hat_p  = X_actual

        lower = X_hat - z*sigma_t1
        upper = X_hat + z*sigma_t1

        list_Y_hat.append(Y_hat)
        list_X_hat.append(X_hat)
        Y_true.append(Y_actual)
        X_true.append(X_actual)
        list_lower.append(lower)
        list_upper.append(upper)

    X_true = np.array(X_true)
    X_hat  = np.array(list_X_hat)
    lower  = np.array(list_lower)
    upper  = np.array(list_upper)

    sigma  = np.array(list_sigma)

    metrics = compute_forecast_metrics(
        X_true=X_true,
        X_hat=X_hat,
        lower=lower,
        upper=upper,
        alpha=alpha,
        sigma=sigma
    )

    results = {
        "metrics": metrics,
        "X_true": X_true,
        "X_hat": X_hat,
        "sigma": sigma,
        "lower": lower,
        "upper": upper
    }

    return results

def tx_forecasting_olse(Y_diff, X_levels, W_diff, ell, rho0, lag, in_sample, alpha=0.05):

    T = len(X_levels)
    if isinstance(in_sample, int):
        n = in_sample
    elif isinstance(in_sample, (float, int)) and 0 < in_sample <= 1:
        n = int(round(in_sample * T))
    else:
        raise ValueError(f"Error in in_sample size: {in_sample}")

    list_X_hat, list_Y_hat = [], []
    X_true, Y_true = [], []
    Y_hat_p, Y_hat_pp = Y_diff[n-1], Y_diff[n-2]
    X_hat_p = X_levels[n-1]

    z = norm.ppf(1 - alpha/2)
    list_lower, list_upper = [], []
    list_sigma = []

    for i in range(T - n):
        Y_INS = Y_diff[i:i+n]
        X_INS = X_levels[i:i+n]
        W_INS = W_diff[i:i+n]

        tx, Wt_tx, X_aligned, Exo_aligned = txf.tx_split(
            Y_diff=Y_INS, X_levels=X_INS, W_diff=W_INS,
            ell=ell, rho0=rho0, lag=lag
        )

        olse_model = txf.pre_fit_olse_delta(Y_diff = Y_INS, Exo_aligned = Exo_aligned)

        phi1 = olse_model["params"]["phi1"]
        phi2 = olse_model["params"]["phi2"]
        gamma1 = olse_model["params"]["gamma1"]
        gamma2 = olse_model["params"]["gamma2"]

        sigma_t1 = np.sqrt(olse_model['sigma2']['value'])
        list_sigma.append(sigma_t1)

        Y_actual = Y_diff[i+n]
        X_actual = X_levels[i+n]

        Y_hat = phi1 * Y_hat_p + phi2 * Y_hat_pp + gamma1 * Wt_tx['exo.tx1'].iloc[-1] + gamma2 * Wt_tx['exo.tx2'].iloc[-1]

        X_hat = X_hat_p + Y_hat

        Y_hat_pp = Y_hat_p
        Y_hat_p  = Y_actual
        X_hat_p  = X_actual

        lower = X_hat - z * sigma_t1
        upper = X_hat + z * sigma_t1

        list_Y_hat.append(Y_hat)
        list_X_hat.append(X_hat)
        Y_true.append(Y_actual)
        X_true.append(X_actual)
        list_lower.append(lower)
        list_upper.append(upper)

    X_true = np.array(X_true)
    X_hat  = np.array(list_X_hat)
    lower  = np.array(list_lower)
    upper  = np.array(list_upper)

    sigma  = np.array(list_sigma)

    metrics = compute_forecast_metrics(
        X_true=X_true,
        X_hat=X_hat,
        lower=lower,
        upper=upper,
        alpha=alpha,
        sigma=sigma
    )

    results = {
        "metrics": metrics,
        "X_true": X_true,
        "X_hat": X_hat,
        "Y_hat" : Y_hat,
        "sigma": sigma,
        "lower": lower,
        "upper": upper
    }

    return results

def tx_forecasting_wlse(Y_diff, X_levels, W_diff, ell, rho0, lag, in_sample, alpha=0.05):

    T = len(X_levels)
    if isinstance(in_sample, int):
        n = in_sample
    elif isinstance(in_sample, (float, int)) and 0 < in_sample <= 1:
        n = int(round(in_sample * T))
    else:
        raise ValueError(f"Error in in_sample size: {in_sample}")

    list_X_hat, list_Y_hat = [], []
    X_true, Y_true = [], []
    Y_hat_p, Y_hat_pp = Y_diff[n-1], Y_diff[n-2]
    X_hat_p = X_levels[n-1]

    z = norm.ppf(1 - alpha/2)
    list_lower, list_upper = [], []
    list_sigma = []

    for i in range(T - n):
        Y_INS = Y_diff[i:i+n]
        X_INS = X_levels[i:i+n]
        W_INS = W_diff[i:i+n]

        tx, Wt_tx, X_aligned, Exo_aligned = txf.tx_split(
            Y_diff=Y_INS, X_levels=X_INS, W_diff=W_INS,
            ell=ell, rho0=rho0, lag=lag
        )

        wlse_model = txf.pre_fit_wlse_delta(Y_diff = Y_INS, exog_W12 = Exo_aligned, I1 = tx["I1"], I2 = tx["I2"])

        phi1 = wlse_model["params"]["phi1"]
        phi2 = wlse_model["params"]["phi2"]
        gamma1 = wlse_model["params"]["gamma1"]
        gamma2 = wlse_model["params"]["gamma2"]

        sigma = np.sqrt(wlse_model['sigma2']['value'])
        list_sigma.append(sigma)

        Y_actual = Y_diff[i+n]
        X_actual = X_levels[i+n]

        Y_hat = phi1 * Y_hat_p + phi2 * Y_hat_pp + gamma1 * Wt_tx['exo.tx1'].iloc[-1] + gamma2 * Wt_tx['exo.tx2'].iloc[-1]
        X_hat = X_hat_p + Y_hat

        Y_hat_pp = Y_hat_p
        Y_hat_p  = Y_actual
        X_hat_p  = X_actual

        lower = X_hat - z * sigma
        upper = X_hat + z * sigma

        list_Y_hat.append(Y_hat)
        list_X_hat.append(X_hat)
        Y_true.append(Y_actual)
        X_true.append(X_actual)
        list_lower.append(lower)
        list_upper.append(upper)

    X_true = np.array(X_true)
    X_hat  = np.array(list_X_hat)
    lower  = np.array(list_lower)
    upper  = np.array(list_upper)

    sigma  = np.array(list_sigma)

    metrics = compute_forecast_metrics(
        X_true=X_true,
        X_hat=X_hat,
        lower=lower,
        upper=upper,
        alpha=alpha,
        sigma=sigma
    )

    results = {
        "metrics": metrics,
        "X_true": X_true,
        "X_hat": X_hat,
        "sigma": sigma,
        "lower": lower,
        "upper": upper,
    }

    return results

def tx_forecasting_MLE_GARCH(Y_diff, X_levels, W_diff, ell, rho0, lag, in_sample, alpha=0.05, dist = "normal"):

    T = len(X_levels)
    if isinstance(in_sample, int):
        n = in_sample
    elif isinstance(in_sample, (float, int)) and 0 < in_sample <= 1:
        n = int(round(in_sample * T))
    else:
        raise ValueError(f"Error in in_sample size: {in_sample}")

    list_X_hat, list_Y_hat = [], []
    X_true, Y_true = [], []
    Y_hat_p, Y_hat_pp = Y_diff[n-1], Y_diff[n-2]
    X_hat_p = X_levels[n-1]

    list_lower, list_upper = [], []

    list_sigma = []

    for i in range(T - n):

        Y_INS = Y_diff[i:i+n]
        X_INS = X_levels[i:i+n]
        W_INS = W_diff[i:i+n]

        tx, Wt_tx, X_aligned, Exo_aligned = txf.tx_split(
            Y_diff=Y_INS, X_levels=X_INS, W_diff=W_INS,
            ell=ell, rho0=rho0, lag=lag
        )

        res_arima = ARIMA(X_aligned, order=(2, 1, 0), exog=Exo_aligned).fit()

        resid = res_arima.resid.dropna()

        res_garch = arch_model(resid, mean = 'Zero', vol = 'Garch', p = 1, q = 1, dist = dist).fit(disp = 'off')

        forecast_var = res_garch.forecast(horizon=1).variance.iloc[-1, 0]
        sigma_t1 = np.sqrt(forecast_var)
        list_sigma.append(sigma_t1)

        parmas = res_arima.params
        phi1 = res_arima.params['ar.L1']
        phi2 = res_arima.params['ar.L2']
        gamma1 = res_arima.params['exo.tx1']
        gamma2 = res_arima.params['exo.tx2']

        Y_actual = Y_diff[i+n]
        X_actual = X_levels[i+n]

        Y_hat = phi1 * Y_hat_p + phi2 * Y_hat_pp + gamma1 * Wt_tx['exo.tx1'].iloc[-1] + gamma2 * Wt_tx['exo.tx2'].iloc[-1]

        X_hat = X_hat_p + Y_hat

        Y_hat_pp = Y_hat_p
        Y_hat_p  = Y_actual
        X_hat_p  = X_actual

        if dist == "normal":
            z = norm.ppf(1 - alpha/2)
        elif dist == "t":
            df = res_garch.params['nu']
            z = student_t.ppf(1 - alpha/2, df) * np.sqrt((df-2)/df)
        else:
            raise ValueError("dist must be 'normal' or 't'")

        lower = X_hat - z * sigma_t1
        upper = X_hat + z * sigma_t1

        list_Y_hat.append(Y_hat)
        list_X_hat.append(X_hat)
        Y_true.append(Y_actual)
        X_true.append(X_actual)
        list_lower.append(lower)
        list_upper.append(upper)

    X_true = np.array(X_true)
    X_hat  = np.array(list_X_hat)
    lower  = np.array(list_lower)
    upper  = np.array(list_upper)
    sigma  = np.array(list_sigma)

    metrics = compute_forecast_metrics(
        X_true=X_true,
        X_hat=X_hat,
        lower=lower,
        upper=upper,
        alpha=alpha,
        sigma=sigma
    )

    results = {
        "metrics": metrics,
        "X_true": X_true,
        "X_hat": X_hat,
        "sigma": sigma,
        "lower": lower,
        "upper": upper
    }

    return results

def tx_forecasting_olse_GARCH(Y_diff, X_levels, W_diff, ell, rho0, lag, in_sample, alpha=0.05, dist = 'normal'):

    T = len(X_levels)
    if isinstance(in_sample, int):
        n = in_sample
    elif isinstance(in_sample, (float, int)) and 0 < in_sample <= 1:
        n = int(round(in_sample * T))
    else:
        raise ValueError(f"Error in in_sample size: {in_sample}")

    list_X_hat, list_Y_hat = [], []
    X_true, Y_true = [], []
    Y_hat_p, Y_hat_pp = Y_diff[n-1], Y_diff[n-2]
    X_hat_p = X_levels[n-1]

    list_lower, list_upper = [], []
    list_sigma = []

    for i in range(T - n):

        Y_INS = Y_diff[i:i+n]
        X_INS = X_levels[i:i+n]
        W_INS = W_diff[i:i+n]

        tx, Wt_tx, X_aligned, Exo_aligned = txf.tx_split(
            Y_diff=Y_INS, X_levels=X_INS, W_diff=W_INS,
            ell=ell, rho0=rho0, lag=lag
        )

        olse_model = txf.pre_fit_olse_delta(Y_diff = Y_INS, Exo_aligned = Exo_aligned)

        resid = olse_model['resid']

        res_garch = arch_model(resid, mean = 'Zero', vol = 'Garch', p = 1, q = 1, dist = dist).fit(disp = 'off')

        forecast_var = res_garch.forecast(horizon=1).variance.iloc[-1, 0]
        sigma_t1 = np.sqrt(forecast_var)
        list_sigma.append(sigma_t1)

        phi1 = olse_model["params"]["phi1"]
        phi2 = olse_model["params"]["phi2"]
        gamma1 = olse_model["params"]["gamma1"]
        gamma2 = olse_model["params"]["gamma2"]

        Y_actual = Y_diff[i+n]
        X_actual = X_levels[i+n]

        Y_hat = phi1 * Y_hat_p + phi2 * Y_hat_pp + gamma1 * Wt_tx['exo.tx1'].iloc[-1] + gamma2 * Wt_tx['exo.tx2'].iloc[-1]

        X_hat = X_hat_p + Y_hat

        Y_hat_pp = Y_hat_p
        Y_hat_p  = Y_actual
        X_hat_p  = X_actual

        if dist == "normal":
            z = norm.ppf(1 - alpha/2)
        elif dist == "t":
            df = res_garch.params['nu']
            z = student_t.ppf(1 - alpha/2, df) * np.sqrt((df-2)/df)
        else:
            raise ValueError("dist must be 'normal' or 't'")

        lower = X_hat - z * sigma_t1
        upper = X_hat + z * sigma_t1

        list_Y_hat.append(Y_hat)
        list_X_hat.append(X_hat)
        Y_true.append(Y_actual)
        X_true.append(X_actual)
        list_lower.append(lower)
        list_upper.append(upper)

    X_true = np.array(X_true)
    X_hat  = np.array(list_X_hat)
    lower  = np.array(list_lower)
    upper  = np.array(list_upper)
    sigma  = np.array(list_sigma)

    metrics = compute_forecast_metrics(
        X_true=X_true,
        X_hat=X_hat,
        lower=lower,
        upper=upper,
        alpha=alpha,
        sigma=sigma
    )

    results = {
        "metrics": metrics,
        "X_true": X_true,
        "X_hat": X_hat,
        "sigma": sigma,
        "lower": lower,
        "upper": upper
    }

    return results

def tx_forecasting_wlse_GARCH(Y_diff, X_levels, W_diff, ell, rho0, lag, in_sample, alpha=0.05, dist = "normal"):

    T = len(X_levels)
    if isinstance(in_sample, int):
        n = in_sample
    elif isinstance(in_sample, (float, int)) and 0 < in_sample <= 1:
        n = int(round(in_sample * T))
    else:
        raise ValueError(f"Error in in_sample size: {in_sample}")

    list_X_hat, list_Y_hat = [], []
    X_true, Y_true = [], []
    Y_hat_p, Y_hat_pp = Y_diff[n-1], Y_diff[n-2]
    X_hat_p = X_levels[n-1]

    list_lower, list_upper = [], []
    list_sigma = []

    for i in range(T - n):

        Y_INS = Y_diff[i:i+n]
        X_INS = X_levels[i:i+n]
        W_INS = W_diff[i:i+n]

        tx, Wt_tx, X_aligned, Exo_aligned = txf.tx_split(
            Y_diff=Y_INS, X_levels=X_INS, W_diff=W_INS,
            ell=ell, rho0=rho0, lag=lag
        )

        wlse_model = txf.pre_fit_wlse_delta(Y_diff = Y_INS, exog_W12 = Exo_aligned, I1 = tx["I1"], I2 = tx["I2"])
        ok = wlse_model.get('ok', False)

        resid = wlse_model['resid']

        res_garch = arch_model(resid, mean = 'Zero', vol = 'Garch', p = 1, q = 1, dist = dist).fit(disp = 'off')

        forecast_var = res_garch.forecast(horizon=1).variance.iloc[-1, 0]
        sigma_t1 = np.sqrt(forecast_var)
        list_sigma.append(sigma_t1)

        phi1 = wlse_model["params"]["phi1"]
        phi2 = wlse_model["params"]["phi2"]
        gamma1 = wlse_model["params"]["gamma1"]
        gamma2 = wlse_model["params"]["gamma2"]

        Y_actual = Y_diff[i+n]
        X_actual = X_levels[i+n]

        Y_hat = phi1 * Y_hat_p + phi2 * Y_hat_pp + gamma1 * Wt_tx['exo.tx1'].iloc[-1] + gamma2 * Wt_tx['exo.tx2'].iloc[-1]
        X_hat = X_hat_p + Y_hat

        Y_hat_pp = Y_hat_p
        Y_hat_p  = Y_actual
        X_hat_p  = X_actual

        if dist == "normal":
            z = norm.ppf(1 - alpha/2)
        elif dist == "t":
            df = res_garch.params['nu']
            z = student_t.ppf(1 - alpha/2, df) * np.sqrt((df-2)/df)
        else:
            raise ValueError("dist must be 'normal' or 't'")

        lower = X_hat - z * sigma_t1
        upper = X_hat + z * sigma_t1

        list_Y_hat.append(Y_hat)
        list_X_hat.append(X_hat)
        Y_true.append(Y_actual)
        X_true.append(X_actual)
        list_lower.append(lower)
        list_upper.append(upper)

    X_true = np.array(X_true)
    X_hat  = np.array(list_X_hat)
    lower  = np.array(list_lower)
    upper  = np.array(list_upper)

    sigma  = np.array(list_sigma)

    metrics = compute_forecast_metrics(
        X_true=X_true,
        X_hat=X_hat,
        lower=lower,
        upper=upper,
        alpha=alpha,
        sigma=sigma
    )

    results = {
        "metrics": metrics,
        "X_true": X_true,
        "X_hat": X_hat,
        "sigma": sigma,
        "lower": lower,
        "upper": upper,
    }

    return results

def plot_single_m_forecast(
    ax,
    full_true_data,
    forecast_items,
    m,
    last_n=None,
    title=None
):

    T = len(full_true_data)

    if last_n is not None and isinstance(last_n, int) and last_n < T:
        sl = slice(T - last_n, None)
    else:
        sl = slice(None)

    t_full = np.arange(T)
    t_sliced = t_full[sl]
    true_sliced = np.asarray(full_true_data)[sl]

    ax.plot(t_sliced, true_sliced, color="black", linewidth=1.0, label="True ($X_t$)", zorder=5)

    colors = ["#8FBC8F", "#006400"]

    if len(forecast_items) > 2:
        colors = ["skyblue", "#ffbb78", "#98df8a"]

    sorted_items = sorted(forecast_items, key=lambda x: x[0])

    for i, (alpha, res) in enumerate(sorted_items):

        raw_lower = np.asarray(res['lower'])
        raw_upper = np.asarray(res['upper'])

        pad_width = m

        if len(raw_lower) + pad_width > T:
             pad_width = T - len(raw_lower)

        full_lower = np.pad(raw_lower, (pad_width, 0), mode='constant', constant_values=np.nan)
        full_upper = np.pad(raw_upper, (pad_width, 0), mode='constant', constant_values=np.nan)

        lower_sliced = full_lower[sl]
        upper_sliced = full_upper[sl]

        conf_level = int((1 - alpha) * 100)

        fill_color = colors[i % len(colors)]

        fill_alpha = 0.4 if i == 0 else 0.6

        ax.fill_between(
            t_sliced, lower_sliced, upper_sliced,
            color=fill_color,
            alpha=fill_alpha,
            label=f"{conf_level}% PI",
            linewidth=0,
            zorder=2 + i
        )

    if len(forecast_items) > 0:
        base_res = forecast_items[0][1]
        raw_hat = np.asarray(base_res['X_hat'])

        full_hat = np.pad(raw_hat, (m, 0), mode='constant', constant_values=np.nan)
        hat_sliced = full_hat[sl]

        ax.plot(t_sliced, hat_sliced,
                color="red", linestyle="--", linewidth=1.2,
                label="Forecast ($\hat{X}_t$)", zorder=6)

    if t_sliced[0] <= m <= t_sliced[-1]:
        ax.axvline(x=m, color='gray', linestyle=':', linewidth=1.5, alpha=0.8)

    if title:
        ax.set_title(title, fontsize=12)
    ax.set_ylabel("EUA futures ($X_t$)")
    ax.grid(alpha=0.3, linestyle=':')

    handles, labels = ax.get_legend_handles_labels()

    by_label = dict(zip(labels, handles))

    desired_order = ["True ($X_t$)", "Forecast ($\hat{X}_t$)"]

    pi_labels = sorted([l for l in by_label.keys() if "%" in l], reverse=True)
    desired_order.extend(pi_labels)

    ordered_handles = [by_label[l] for l in desired_order if l in by_label]
    ordered_labels = [l for l in desired_order if l in by_label]

    ax.legend(ordered_handles, ordered_labels, loc="upper left", ncols=2, fontsize=9, framealpha=0.9)

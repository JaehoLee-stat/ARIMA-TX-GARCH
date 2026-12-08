from __future__ import annotations

import os
import math
from typing import Optional, Tuple, Sequence, Dict, List, Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable, get_cmap

import statsmodels.api as sm
from statsmodels.tsa.arima.model import ARIMA

def _to_series(x, name: Optional[str] = None) -> pd.Series:
    s = pd.Series(x, dtype=float).dropna().reset_index(drop=True)
    if name:
        s.name = name
    return s

def rolling_corr_rho(
    Y_diff: ArrayLike, W_diff: ArrayLike, window: int,
    *, min_periods: Optional[int] = None, center: bool = False
) -> pd.Series:
    s1 = _to_series(Y_diff, "X")
    s2 = _to_series(W_diff, "U")
    n = min(len(s1), len(s2))
    s1, s2 = s1.iloc[:n], s2.iloc[:n]
    if min_periods is None:
        min_periods = window
    rho = s1.rolling(window=window, min_periods=min_periods, center=center).corr(s2)
    rho.name = rf"rho_t({window})"
    return rho

def make_tx_exog(
    Y_diff: ArrayLike,
    W_diff: ArrayLike,
    *,
    window: int,
    rho0: float,
    lag: int = 1,
    min_periods: Optional[int] = None,
    center: bool = False,
    names: Tuple[str, str] = ("W1", "W2")
) -> Dict[str, pd.Series]:
    Y_s = _to_series(Y_diff, "X")
    W_s = _to_series(W_diff, "U")
    n = min(len(Y_s), len(W_s))
    Y_s, W_s = Y_s.iloc[:n], W_s.iloc[:n]

    rho = rolling_corr_rho(Y_s, W_s, window, min_periods=window, center=center)
    I = (rho.shift(lag) >= float(rho0)).fillna(0.0).astype(float)
    I1 = I
    I2 = 1 - I1

    W1 = (W_s * I).rename(names[0])
    W2 = (W_s * (1.0 - I)).rename(names[1])

    exog = pd.concat([W1, W2], axis=1)

    return {
        "rho": rho,
        "I": I.rename("I"),
        "I1" : I1,
        "I2" : I2,
        "W1": W1,
        "W2": W2,
        "exog": exog
    }

def align_for_autoarima(
    X_levels: Union[pd.Series, Iterable[float]],
    exog: Union[pd.Series, pd.DataFrame]
) -> Tuple[pd.Series, pd.DataFrame]:
    X = pd.Series(X_levels, dtype=float).reset_index(drop=True)

    if isinstance(exog, pd.Series):
        Exog = exog.astype(float).reset_index(drop=True).to_frame("exog")
    else:
        Exog = pd.DataFrame(exog).astype(float).reset_index(drop=True)

    Exog = Exog.reindex(range(len(X)))

    return X, Exog

def tx_split(Y_diff, X_levels, W_diff, ell, rho0, lag) :
    tx = make_tx_exog(Y_diff = Y_diff, W_diff = W_diff, window= ell, rho0 = rho0, lag=lag, names=("exo.tx1", "exo.tx2"))
    Wt_tx = tx["exog"]

    X_aligned, Exo_aligned = align_for_autoarima(X_levels, Wt_tx)
    return tx, Wt_tx, X_aligned, Exo_aligned

def fit_MLE(X_aligned, Exo_aligned, verbose=True) :
    arimatx_model_mle = ARIMA(X_aligned, order=(2, 1, 0), exog=Exo_aligned).fit()
    res = arimatx_model_mle
    if verbose:
        print(res.summary())

    y_hat_in = arimatx_model_mle.fittedvalues[3:]
    airmatx_210_resid_1    = arimatx_model_mle.resid[3:]

    y_true = X_aligned[5:]
    y_pred = y_hat_in

    mae = np.mean(np.abs(y_true - y_pred))

    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))

    nobs = len(airmatx_210_resid_1)
    ssr = rmse**2 * nobs

    coefs_dict = res.params.to_dict()

    rounded_coefs = {key: round(value, 4) for key, value in coefs_dict.items()}

    return {
        "params": rounded_coefs,
        "AIC":  round(float(res.aic), 4),
        "BIC":  round(float(res.bic), 4),
        "LLF":  round(float(res.llf), 4),
        "MAE" : round(float(mae), 4),
        "RMSE" : round(float(rmse), 4),
        "k":    int(res.params.size),
        "nobs" : nobs,
        "SSR" :round(float(ssr), 4),
        "resid" : airmatx_210_resid_1
    }

def _align_window_inputs(Y_INS, Exo_aligned):
    y = pd.Series(Y_INS, dtype=float).reset_index(drop=True)
    Xo = pd.DataFrame(Exo_aligned, dtype=float).reset_index(drop=True)

    if Xo.shape[1] < 2:
        raise ValueError("Exo_aligned must have at least 2 columns (exo.tx1, exo.tx2)")

    L = min(len(y), len(Xo))
    y  = y.iloc[:L].reset_index(drop=True)
    Xo = Xo.iloc[:L, :2].reset_index(drop=True)

    return y, Xo

def pre_fit_olse_delta(Y_diff: pd.Series, Exo_aligned: pd.DataFrame) -> Dict:
    try:
        y = pd.Series(Y_diff, dtype=float).copy()
        W12 = pd.DataFrame(Exo_aligned, dtype=float).copy()

        y, W12 = _align_window_inputs(y, W12)

        df = pd.DataFrame({
            "y": y,
            "y_lag1": y.shift(1),
            "y_lag2": y.shift(2),
            W12.columns[0]: W12.iloc[:, 0],
            W12.columns[1]: W12.iloc[:, 1]
        })

        df = df.dropna()

        if df.shape[0] < 5:
            return {"ok": False, "reason": "not_enough_data"}

        X = df[["y_lag1", "y_lag2", W12.columns[0], W12.columns[1]]]

        res = sm.OLS(df["y"], X).fit()

        yhat = pd.Series(res.fittedvalues, index=df.index)

        cut = 2
        resid_eff = (df["y"] - yhat).iloc[cut:]
        n_eff = int(resid_eff.shape[0])
        if n_eff <= 0:
            return {"ok": False, "reason": "not_enough_effective_obs"}

        errors = (df["y"] - yhat).iloc[cut:]
        mae = float(np.mean(np.abs(errors)))
        rmse = float(np.sqrt(np.mean(np.square(errors))))

        ssr = float(np.dot(resid_eff, resid_eff))
        sigma2_mle = ssr / n_eff
        se_sigma2 = math.sqrt(2.0 * (sigma2_mle ** 2) / n_eff) if n_eff > 0 else float("nan")
        z_sigma2 = sigma2_mle / se_sigma2 if se_sigma2 > 0 else float("nan")
        p_sigma2 = float(math.erfc(abs(z_sigma2) / math.sqrt(2.0))) if np.isfinite(z_sigma2) else float("nan")

        k_params = X.shape[1] + 1
        llf = -0.5 * n_eff * (math.log(2 * math.pi) + 1.0 + math.log(sigma2_mle))
        aic = 2.0 * k_params - 2.0 * llf
        bic = math.log(n_eff) * k_params - 2.0 * llf

        names = ["phi1", "phi2", "gamma1", "gamma2"]
        coef_table = []
        for nm, coef, se, tval, pval in zip(
            names, res.params, res.bse, res.tvalues, res.pvalues
        ):
            coef_table.append({
                "param": nm,
                "coef": float(coef),
                "std_err": float(se),
                "t_stat": float(tval),
                "p_value": float(pval),
            })

        coef_table.append({
            "param": "sigma2 (MLE)",
            "coef": float(sigma2_mle),
            "std_err": float(se_sigma2),
            "z_stat": float(z_sigma2),
            "p_value": float(p_sigma2),
        })

        return {
            "ok": True,
            "params": {nm: float(val) for nm, val in zip(names, res.params)},
            "coef_table": coef_table,
            "fitted": yhat,
            "resid": (df["y"] - yhat),
            "MAE": round(mae, 5),
            "RMSE": round(rmse, 5),
            "LLF": round(llf, 5),
            "AIC": round(aic, 5),
            "BIC": round(bic, 5),
            "nobs": n_eff,
            "SSR": round(ssr, 5),
            "sigma2": {
                "type": "MLE",
                "value": round(sigma2_mle, 5),
                "std_err": round(se_sigma2, 5),
                "z_stat": round(z_sigma2, 5) if np.isfinite(z_sigma2) else float("nan"),
                "p_value": round(p_sigma2, 5) if np.isfinite(p_sigma2) else float("nan"),
            },
            "cut_leading": cut,
        }

    except Exception as e:
        return {"ok": False, "reason": f"exception: {e}"}

def pre_fit_wlse_delta(
    Y_diff: pd.Series,
    exog_W12: pd.DataFrame,
    I1: pd.Series,
    I2: pd.Series,
    *,
    lag: int = 1,
    hac_lags: Optional[int] = None,
    p: int = 2,
    d: int = 1
) -> Dict:
    try:
        def _ols_fit(yv: np.ndarray, Xv: np.ndarray, hac: Optional[int]):
            res = sm.OLS(yv, Xv).fit()
            if hac is not None and hac > 0:
                res = res.get_robustcov_results(cov_type="HAC", maxlags=int(hac))
            return res

        y = pd.Series(Y_diff, dtype=float).copy()
        W12 = pd.DataFrame(exog_W12, dtype=float).copy()
        I1 = pd.Series(I1, dtype=float).copy()

        y, W12 = _align_window_inputs(y, W12)

        W = W12.iloc[:, 0].add(W12.iloc[:, 1], fill_value=0.0)

        df = pd.DataFrame({
            "y": y,
            "y_l1": y.shift(1),
            "y_l2": y.shift(2),
            "W": W,
            "I": I1
        })

        df = df.dropna().reset_index(drop=True)

        if df.shape[0] < 10:
            return {"ok": False, "reason": "not_enough_data"}

        df1 = df[df["I"] == 1.0]
        df2 = df[df["I"] == 0.0]
        n, n1, n2 = int(len(df)), int(len(df1)), int(len(df2))
        if n1 == 0 or n2 == 0:
            olse_res = pre_fit_olse_delta(Y_diff=y, Exo_aligned=W12)
            if not olse_res.get("ok", False):
                return olse_res

            phi1 = olse_res["params"]["phi1"]; phi2 = olse_res["params"]["phi2"]
            g1   = olse_res["params"]["gamma1"]; g2   = olse_res["params"]["gamma2"]
            q1 = float((df["I"]==1.0).mean()) if len(df)>0 else float("nan")
            q2 = 1.0 - q1 if np.isfinite(q1) else float("nan")

            ct = olse_res.get("coef_table", [])
            se_map = {row["param"]: row.get("std_err", np.nan) for row in ct if "param" in row}
            def _z(coef, se):
                return float(coef/se) if (se and np.isfinite(se) and se>0) else float("nan")
            coef_table_tilde = [
                {"param":"phi1~","coef":float(phi1),"std_err":float(se_map.get("phi1", np.nan)),"z_stat":_z(phi1,se_map.get("phi1", np.nan)),"p_value":float("nan")},
                {"param":"phi2~","coef":float(phi2),"std_err":float(se_map.get("phi2", np.nan)),"z_stat":_z(phi2,se_map.get("phi2", np.nan)),"p_value":float("nan")},
                {"param":"gamma1~","coef":float(g1),"std_err":float(se_map.get("gamma1", np.nan)),"z_stat":_z(g1,se_map.get("gamma1", np.nan)),"p_value":float("nan")},
                {"param":"gamma2~","coef":float(g2),"std_err":float(se_map.get("gamma2", np.nan)),"z_stat":_z(g2,se_map.get("gamma2", np.nan)),"p_value":float("nan")},
                {"param":"sigma2 (MLE)","coef":float(olse_res["sigma2"]["value"]),"std_err":float(olse_res["sigma2"].get("std_err", np.nan)),
                 "z_stat":float(olse_res["sigma2"].get("z_stat", np.nan)),"p_value":float(olse_res["sigma2"].get("p_value", np.nan))},
            ]
            return {
                "ok": True,
                "method": "OLSE_fallback",
                "params": {"phi1": float(phi1),"phi2": float(phi2),"gamma1": float(g1),"gamma2": float(g2),
                           "q1": float(q1), "q2": float(q2), "n1": int(n1), "n2": int(n2), "n": int(n),
                           "trim_leading": int(2)},
                "coef_table_tilde": coef_table_tilde,
                "AIC": float(olse_res.get("AIC", np.nan)),
                "BIC": float(olse_res.get("BIC", np.nan)),
                "RMSE": float(olse_res.get("RMSE", np.nan)),
                "MAE": float(olse_res.get("MAE", np.nan)),
                "LLF": float(olse_res.get("LLF", np.nan)),
                "nobs": int(olse_res.get("nobs", len(df))),
                "SSR": float(olse_res.get("SSR", np.nan)),
                "sigma2": olse_res.get("sigma2"),
                "resid": olse_res.get("resid"),
            }

        X1, y1 = df1[["y_l1", "y_l2", "W"]].to_numpy(), df1["y"].to_numpy()
        res1 = _ols_fit(y1, X1, hac_lags)
        phi1_1, phi2_1, gamma1_1 = [float(v) for v in res1.params]
        se1_phi1, se1_phi2, se1_gamma = [float(v) for v in res1.bse]

        X2, y2 = df2[["y_l1", "y_l2", "W"]].to_numpy(), df2["y"].to_numpy()
        res2 = _ols_fit(y2, X2, hac_lags)
        phi1_2, phi2_2, gamma2_2 = [float(v) for v in res2.params]
        se2_phi1, se2_phi2, se2_gamma = [float(v) for v in res2.bse]

        Z1 = (df["y"] - phi1_1*df["y_l1"] - phi2_1*df["y_l2"] - gamma1_1*df["W"])
        res_c1 = _ols_fit(Z1.loc[df2.index].to_numpy(), df2[["W"]].to_numpy(), hac_lags)
        c1_hat = float(res_c1.params[0]); se_c1 = float(res_c1.bse[0])
        gamma2_1 = gamma1_1 + c1_hat
        var_gamma2_1 = se1_gamma**2 + se_c1**2

        Z2 = (df["y"] - phi1_2*df["y_l1"] - phi2_2*df["y_l2"] - gamma2_2*df["W"])
        res_c2 = _ols_fit(Z2.loc[df1.index].to_numpy(), df1[["W"]].to_numpy(), hac_lags)
        c2_hat = float(res_c2.params[0]); se_c2 = float(res_c2.bse[0])
        gamma1_2 = gamma2_2 + c2_hat
        var_gamma1_2 = se2_gamma**2 + se_c2**2

        q1, q2 = n1 / n, n2 / n
        phi1_t  = q1*phi1_1  + q2*phi1_2
        phi2_t  = q1*phi2_1  + q2*phi2_2
        gamma1_t = q1*gamma1_1 + q2*gamma1_2
        gamma2_t = q1*gamma2_1 + q2*gamma2_2

        var_phi1_t   = (q1**2)*(se1_phi1**2) + (q2**2)*(se2_phi1**2)
        var_phi2_t   = (q1**2)*(se1_phi2**2) + (q2**2)*(se2_phi2**2)
        var_gamma1_t = (q1**2)*(se1_gamma**2) + (q2**2)*(var_gamma1_2)
        var_gamma2_t = (q1**2)*(var_gamma2_1) + (q2**2)*(se2_gamma**2)

        se_phi1_t   = float(np.sqrt(var_phi1_t))
        se_phi2_t   = float(np.sqrt(var_phi2_t))
        se_gamma1_t = float(np.sqrt(var_gamma1_t))
        se_gamma2_t = float(np.sqrt(var_gamma2_t))

        def _z_and_p(coef, se):
            if se is None or se <= 0 or not np.isfinite(se): return float("nan"), float("nan")
            z = float(coef / se)
            p = float(math.erfc(abs(z)/math.sqrt(2.0)))
            return z, p

        z_phi1, p_phi1 = _z_and_p(phi1_t, se_phi1_t)
        z_phi2, p_phi2 = _z_and_p(phi2_t, se_phi2_t)
        z_g1  , p_g1   = _z_and_p(gamma1_t, se_gamma1_t)
        z_g2  , p_g2   = _z_and_p(gamma2_t, se_gamma2_t)

        Iv = df["I"].to_numpy(); Wv = df["W"].to_numpy()
        yhat_all = (phi1_t*df["y_l1"] + phi2_t*df["y_l2"] + gamma1_t*(Wv*Iv) + gamma2_t*(Wv*(1.0 - Iv))).to_numpy()
        resid_all = (df["y"].to_numpy() - yhat_all)

        cut = 3
        resid_eval = pd.Series(resid_all, index=df.index).iloc[cut:]
        n_eff = int(resid_eval.shape[0])
        if n_eff < 3:
            return {"ok": False, "reason": "not_enough_effective_obs"}

        mae = float(np.mean(np.abs(resid_eval)))
        rmse = float(np.sqrt(np.mean(np.square(resid_eval))))
        ssr = float(np.dot(resid_eval, resid_eval))

        sigma2_mle = ssr / n_eff
        se_sigma2 = math.sqrt(2.0 * (sigma2_mle ** 2) / n_eff) if n_eff > 0 else float("nan")
        z_sigma2, p_sigma2 = _z_and_p(sigma2_mle, se_sigma2)

        k_params = 5
        llf = -0.5 * n_eff * (math.log(2 * math.pi) + 1.0 + math.log(sigma2_mle))
        aic = 2.0 * k_params - 2.0 * llf
        bic = math.log(n_eff) * k_params - 2.0 * llf

        coef_table_tilde = [
            {"param": "phi1~",   "coef": float(phi1_t),  "std_err": float(se_phi1_t),  "z_stat": z_phi1, "p_value": p_phi1},
            {"param": "phi2~",   "coef": float(phi2_t),  "std_err": float(se_phi2_t),  "z_stat": z_phi2, "p_value": p_phi2},
            {"param": "gamma1~", "coef": float(gamma1_t),"std_err": float(se_gamma1_t),"z_stat": z_g1,   "p_value": p_g1},
            {"param": "gamma2~", "coef": float(gamma2_t),"std_err": float(se_gamma2_t),"z_stat": z_g2,   "p_value": p_g2},
            {"param": "sigma2 (MLE)", "coef": float(sigma2_mle), "std_err": float(se_sigma2),
             "z_stat": float(z_sigma2) if np.isfinite(z_sigma2) else float("nan"),
             "p_value": float(p_sigma2) if np.isfinite(p_sigma2) else float("nan")},
        ]

        return {
            "ok": True,
            "params": {
                "phi1": float(phi1_t), "phi2": float(phi2_t),
                "gamma1": float(gamma1_t), "gamma2": float(gamma2_t),
                "q1": float(q1), "q2": float(q2), "n1": int(n1), "n2": int(n2), "n": int(n),
                "trim_leading": int(cut)
            },
            "coef_table_tilde": coef_table_tilde,
            "AIC": round(float(aic), 5),
            "BIC": round(float(bic), 5),
            "RMSE": round(float(rmse), 5),
            "MAE": round(float(mae), 5),
            "LLF": round(float(llf), 5),
            "nobs": int(n_eff),
            "SSR": round(float(ssr), 5),
            "sigma2": {
                "type": "MLE",
                "value": round(float(sigma2_mle), 5),
                "std_err": round(float(se_sigma2), 5),
                "z_stat": round(float(z_sigma2), 5) if np.isfinite(z_sigma2) else float("nan"),
                "p_value": round(float(p_sigma2), 5) if np.isfinite(p_sigma2) else float("nan"),
            },
            "resid" : resid_eval
        }

    except Exception as e:
        return {"ok": False, "reason": f"exception: {e}"}

def feasible_rho_range(Y_diff: pd.Series, W_diff: pd.Series, ell: int, lag: int = 1) -> Optional[Tuple[float,float]]:
    Y = pd.Series(Y_diff, dtype=float).dropna()
    W = pd.Series(W_diff, dtype=float).dropna()
    if Y.empty or W.empty:
        return None
    common_idx = Y.index.intersection(W.index)
    if common_idx.empty:
        return None
    Y, W = Y.loc[common_idx], W.loc[common_idx]
    rho = rolling_corr_rho(Y, W, window=int(ell)).shift(lag).dropna()
    if rho.empty:
        return None

    rmin = math.ceil(np.nanmin(rho.values) * 100) / 100
    rmax = math.floor(np.nanmax(rho.values) * 100) / 100

    rmin = max(-1.0, rmin)
    rmax = min( 1.0, rmax)
    if rmin > rmax:
        return None
    return (rmin, rmax)

def eval_one_combo(Y_diff: pd.Series, X_levels: pd.Series, W_diff: pd.Series,
                   ell: int, rho0: float, lag: int = 1) -> pd.DataFrame:

    tx, Wt_tx, X_aligned, Exo_aligned = tx_split(Y_diff = Y_diff, X_levels = X_levels, W_diff = W_diff, ell = ell, rho0 = rho0, lag = lag)

    mle = fit_MLE(X_aligned = X_aligned, Exo_aligned = Exo_aligned, verbose=False)
    ols = pre_fit_olse_delta(Y_diff = Y_diff, Exo_aligned = Exo_aligned)
    wls = pre_fit_wlse_delta(
                        Y_diff = Y_diff,
                        exog_W12 =  Exo_aligned,
                        I1 = tx["I1"],
                        I2 = tx["I2"]
                        )

    rows = []
    for est_name, res in (("MLE", mle), ("OLSE", ols), ("WLSE", wls)):

        rows.append({
            "Estimator": est_name,
            "ell": int(ell),
            "rho0": float(rho0),
            "n": int(res.get("nobs", 0.0)),
            "MAE": float(res.get("MAE", 0.0)),
            "MSE": round(float(res.get("RMSE", 0.0))**2, 4),
            "RMSE": float(res.get("RMSE", 0.0)),
            "LLF": float(res.get("LLF", 0.0)),
            "AIC": float(res.get("AIC", 0.0)),
            "BIC": float(res.get("BIC", 0.0)),
            "SSR": float(res.get("SSR", 0.0))
        })
    return pd.DataFrame(rows)

def grid_search_estimate(Y_diff: pd.Series, X_levels: pd.Series, W_diff: pd.Series,
                         ell_grid: Iterable[int],
                         rho0_grid: Optional[Iterable[float]] = None,
                         rho0_step: float = 0.01,
                         lag: int = 1,
                         save_each: bool = True,
                         save_merged: bool = True,
                         prefix: str = "grid_tx") -> pd.DataFrame:
    all_rows: List[pd.DataFrame] = []
    ell_grid_list = list(ell_grid)

    total_combos_est = len(ell_grid_list) * (len(list(rho0_grid)) if rho0_grid is not None else 1)
    print(f"Starting grid search (initial upper bound ~ {total_combos_est} combos)...")

    count = 0
    for ell in ell_grid_list:
        fr = feasible_rho_range(Y_diff, W_diff, ell=ell, lag=lag)
        if fr is None:
            print(f"[ell={ell}] feasible rho range not available -> skip this ell.")
            continue
        rmin, rmax = fr
        if rmin == rmax:
            rho_candidates = [rmin]
        else:
            if rho0_grid is None:
                n_steps = max(1, int(round((rmax - rmin) / max(rho0_step, 1e-6))))
                rho_candidates = [float(rmin + i * (rmax - rmin) / n_steps) for i in range(n_steps + 1)]
                rho_candidates = list(np.round(rho_candidates, 4))
            else:
                rho_candidates = [float(r) for r in rho0_grid if (r >= rmin and r <= rmax)]
                rho_candidates = sorted(set(rho_candidates))

        if not rho_candidates:
            print(f"[ell={ell}] no rho0 candidates inside feasible range [{rmin:.4f},{rmax:.4f}] -> skip.")
            continue

        for rho0 in rho_candidates:
            count += 1
            try:
                df_one = eval_one_combo(Y_diff = Y_diff,
                       X_levels = X_levels,
                       W_diff = W_diff,
                       ell = ell,
                       rho0 = rho0,
                       lag = lag)
                df_one = df_one.fillna(0.0)
                all_rows.append(df_one)
            except Exception as e:
                print(f"  -> FAILED ell={ell}, rho0={rho0}: {e} (filling zeros)")
                rows = []
                for est in ("MLE", "OLSE", "WLSE"):
                    rows.append({
                        "Estimator": est,
                        "ell": int(ell),
                        "rho0": float(rho0),
                        "n": 0,
                        "AIC": 0.0,
                        "BIC": 0.0,
                        "LLF": 0.0,
                        "MAE": 0.0,
                        "MSE": 0.0,
                        "RMSE": 0.0,
                        "SSR": 0.0
                    })
                all_rows.append(pd.DataFrame(rows))

    if not all_rows:
        print("Grid search produced no results.")
        return pd.DataFrame()

    big = pd.concat(all_rows, ignore_index=True)

    if save_each:
        print("\nSaving results for each estimator...")
        for k, g in big.groupby("Estimator"):
            out = f"{prefix}_{k}.csv"
            g.to_csv(out, index=False)
            print(f"  -> Saved {out}")
    if save_merged:
        out = f"{prefix}_ALL.csv"
        big.to_csv(out, index=False)
        print(f"  -> Saved {out}")

    print(f"\nGrid search complete. Total evaluated combos: {count}")
    return big

def plot_metric_all_estimators(
    df_or_path,
    *,
    metric: str = "aic",
    fixed_ell: Optional[int] = None,
    fixed_rho0: Optional[float] = None,
    x_range: Optional[Tuple[float, float]] = None,
    lag: Optional[int] = None,
    order: Optional[Tuple[int,int,int]] = None,
    how: str = "best",
    figsize: Tuple[int,int] = (11, 5),
    save_path: Optional[str] = None,
    title: Optional[str] = None,
    grid: bool = True,
    min_n: int = 1,
    ignore_zeros: bool = True
):
    if isinstance(df_or_path, (str, bytes, os.PathLike)):
        work = pd.read_csv(df_or_path)
    else:
        work = pd.DataFrame(df_or_path).copy()

    work.columns = [str(c).strip() for c in work.columns]
    lower = {c: c.lower() for c in work.columns}
    work = work.rename(columns=lower)

    for c in ("ell", "rho0", "aic", "bic", "rmse", "mae", "mse", "n", "estimator"):
        if c in work.columns:
            work[c] = pd.to_numeric(work[c], errors="ignore")

    if (fixed_ell is None) == (fixed_rho0 is None):
        raise ValueError("Specify exactly one of fixed_ell or fixed_rho0.")

    metric = metric.lower()
    allowed = {"aic","bic","rmse","mae","mse"}
    if metric not in allowed:
        raise ValueError(f"Metric must be one of {allowed}. (got '{metric}')")
    if metric not in work.columns:
        raise ValueError(f"DataFrame lacks column '{metric}'.")

    if "n" in work.columns and min_n is not None:
        work = work[work["n"] >= int(min_n)]

    if ignore_zeros:
        work.loc[work[metric] == 0, metric] = np.nan

    for c in ["rho0","ell"]:
        if c not in work.columns:
            raise ValueError(f"DataFrame needs '{c}' column.")

    if lag is not None:
        if "lag" not in work.columns:
            raise ValueError("To filter by lag, DataFrame must contain 'lag'.")
        work = work.loc[work["lag"] == lag]

    if order is not None:
        if "order" not in work.columns:
            raise ValueError("To filter by order, DataFrame must contain 'order'.")
        def _normalize_order(x):
            if isinstance(x, tuple):
                return x
            if isinstance(x, str):
                try:
                    vals = x.strip().strip("()").split(",")
                    vals = tuple(int(v.strip()) for v in vals)
                    return vals
                except Exception:
                    return x
            return x
        work = work.copy()
        work["order_norm"] = work["order"].apply(_normalize_order)
        work = work.loc[work["order_norm"] == tuple(order)]

    if fixed_ell is not None:
        x_col = "rho0"
        work = work.loc[work["ell"].astype("Int64") == int(fixed_ell)]
    else:
        x_col = "ell"
        work = work.loc[work["rho0"].round(10) == float(fixed_rho0)]

    if x_range is not None:
        lo, hi = x_range
        work = work.loc[(work[x_col] >= lo) & (work[x_col] <= hi)]

    def _agg(series):
        vals = series.values
        if how == "best":
            return np.nanmin(vals)
        elif how == "mean":
            return np.nanmean(vals)
        elif how == "median":
            return np.nanmedian(vals)
        else:
            raise ValueError("how must be 'best' | 'mean' | 'median'.")

    fig, ax = plt.subplots(figsize=figsize)
    colors = {"MLE":"green", "OLSE":"blue", "WLSE":"red"}
    markers = {"MLE":"o", "OLSE":"s", "WLSE":"^"}

    estimators = sorted(work["estimator"].dropna().unique())
    plotted = []
    for est in estimators:
        sub = work.loc[work["estimator"].str.upper() == est.upper()]
        if sub.empty:
            continue
        grouped = sub.groupby(x_col, as_index=False).agg({metric:_agg}).dropna(subset=[metric])
        grouped = grouped.sort_values(x_col)
        if grouped.empty:
            continue
        ax.plot(grouped[x_col], grouped[metric],
                color=colors.get(est.upper(),"black"),
                marker=markers.get(est.upper(),"x"),
                linestyle="-",
                label=est.upper())
        plotted.append(est.upper())

    if x_col == "ell":
        ax.set_xlabel(r'Window length ($\ell$)')
    else:
        ax.set_xlabel(r'Correlation-threshold ($\rho_{0}$)')

    ax.set_ylabel(metric.upper())
    if grid:
        ax.grid(True, which="both", linestyle=":", linewidth=0.6, alpha=0.8)

    if title is None:
        tfix = rf"$\ell={int(fixed_ell)}$" if fixed_ell is not None else rf"$\rho_0={float(fixed_rho0):.4f}$"
        title = f"Comparison of {metric.upper()} across estimators (fixed {tfix}, how={how})"
    ax.set_title(title)

    ax.legend(loc="best")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()

    return plotted

def plot_surface_multi(
    df_or_path,
    *,
    zcol: str = "AIC",
    estimators: Sequence[str] = ("MLE", "OLSE", "WLSE"),
    mode: str = "surface",
    cmap: Optional[str] = "viridis",
    robust: Optional[Tuple[float, float]] = None,
    min_n: int = 1,
    ignore_zeros: bool = True,
    downsample: Optional[int] = None,
    xlim: Optional[Tuple[float, float]] = None,
    ylim: Optional[Tuple[float, float]] = None,
    elev: float = 30,
    azim: float = -60,
    title: Optional[str] = None,
    figsize: Optional[Tuple[int, int]] = None,
    layout: str = "constrained",
    label_y_offset: float = -0.12,
    save_path: Optional[str] = None,
    save_dpi: int = 200,
    save_bbox: str = "tight",
    save_transparent: bool = False,
    save_pad_inches: float = 0.05
):

    df = (
        pd.read_csv(df_or_path)
        if isinstance(df_or_path, (str, bytes, os.PathLike))
        else pd.DataFrame(df_or_path).copy()
    )
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "estimator" not in df.columns:
        raise ValueError("DataFrame must contain 'estimator' column.")

    for c in ("ell", "rho0", zcol.lower(), "n"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    base = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["ell", "rho0", zcol.lower()])
    zcol = zcol.lower()

    def _apply_filters(frame: pd.DataFrame) -> pd.DataFrame:
        g = frame.copy()
        if "n" in g.columns and min_n is not None:
            g = g[g["n"] >= int(min_n)]
        if ignore_zeros:
            g = g[g[zcol].astype(float) != 0.0]
        if xlim is not None:
            lo, hi = (min(xlim), max(xlim))
            g = g[(g["ell"] >= lo) & (g["ell"] <= hi)]
        if ylim is not None:
            lo, hi = (min(ylim), max(ylim))
            g = g[(g["rho0"] >= lo) & (g["rho0"] <= hi)]
        return g

    filtered_by_est: Dict[str, pd.DataFrame] = {}
    Z_all: List[np.ndarray] = []
    for est in estimators:
        sub = base[base["estimator"].str.upper() == str(est).upper()]
        sub = _apply_filters(sub)
        if downsample and len(sub) > downsample:
            sub = sub.sample(n=downsample, random_state=42)
        filtered_by_est[est] = sub
        if not sub.empty:
            Z_all.append(sub[zcol].to_numpy(dtype=float))

    if not Z_all:
        raise ValueError("No valid data points for any estimator after filtering.")

    Z_concat = np.concatenate(Z_all)
    if robust is not None:
        lo_p, hi_p = robust
        vmin, vmax = np.nanpercentile(Z_concat, [lo_p, hi_p])
    else:
        vmin, vmax = np.nanmin(Z_concat), np.nanmax(Z_concat)

    norm = Normalize(vmin=float(vmin), vmax=float(vmax))
    cmap_obj = get_cmap(cmap) if cmap else None

    ncols = len(estimators)
    if figsize is None:
        figsize = (6*ncols, 5)
    fig = plt.figure(figsize=figsize, constrained_layout=(layout=="constrained"))
    axes = [fig.add_subplot(1, ncols, i + 1, projection="3d") for i in range(ncols)]
    for ax in axes:
        ax.view_init(elev=elev, azim=azim)

    last_mappable = None
    for ax, est in zip(axes, estimators):
        data = filtered_by_est.get(est, pd.DataFrame())
        ax.set_xlabel("ell")
        ax.set_ylabel("rho0")
        ax.set_zlabel(zcol.upper())
        ax.text2D(0.5, label_y_offset, str(est).upper(), transform=ax.transAxes,
                  ha="center", va="top", fontsize=11)

        if data.empty or (mode == "surface" and data.shape[0] < 3):
            ax.text2D(0.5, 0.5, "Not enough data", transform=ax.transAxes,
                      ha="center", va="center", color="gray")
            continue

        X = data["ell"].to_numpy(dtype=float)
        Y = data["rho0"].to_numpy(dtype=float)
        Z = data[zcol].to_numpy(dtype=float)

        if robust is not None:
            Z = np.clip(Z, vmin, vmax)

        if mode == "scatter":
            sc = ax.scatter(X, Y, Z, c=Z, s=6, alpha=0.8, cmap=cmap_obj, norm=norm)
            last_mappable = sc
        else:
            tri = Triangulation(X, Y)
            surf = ax.plot_trisurf(tri, Z, linewidth=0.2, antialiased=True,
                                   cmap=cmap_obj, norm=norm, alpha=0.95)
            last_mappable = surf

        if xlim is not None:
            ax.set_xlim(*xlim)
        if ylim is not None:
            ax.set_ylim(*ylim)

    cbar = None
    if last_mappable is not None:
        sm = ScalarMappable(norm=norm, cmap=cmap_obj)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=axes, shrink=0.75, pad=0.05)
        cbar.set_label(zcol.upper())

    if title:
        fig.suptitle(title, y=1.02, fontsize=13)

    if layout == "tight":
        plt.tight_layout()
    elif layout == "none":
        fig.subplots_adjust(wspace=0.15, left=0.06, right=0.94, top=0.88, bottom=0.10)

    if save_path is not None:
        folder = os.path.dirname(os.path.abspath(save_path))
        if folder and not os.path.exists(folder):
            os.makedirs(folder, exist_ok=True)
        fig.savefig(save_path, dpi=save_dpi, bbox_inches=save_bbox,
                    transparent=save_transparent, pad_inches=save_pad_inches)

    plt.show()
    return fig, axes, cbar

from typing import Dict, Optional, Iterable, Tuple, Union
import os, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def show_sorted(df_or_path, estimator: Optional[str] = None, by: str = "AIC",
                ascending: bool = True, head: int = 20) -> pd.DataFrame:
    df = pd.read_csv(df_or_path) if isinstance(df_or_path, (str, bytes, os.PathLike)) else pd.DataFrame(df_or_path).copy()
    if estimator:
        df = df[df["Estimator"].str.upper() == estimator.upper()].copy()

    cols_pref = ["Estimator","ell","rho0","n","AIC","BIC","RMSE","MAE","MSE","LLF","SSR"]
    cols = [c for c in cols_pref if c in df.columns]
    if by not in df.columns:
        raise ValueError(f"Column '{by}' not found. Available: {list(df.columns)}")
    df = df.dropna(subset=[by])
    out = df.sort_values(by=by, ascending=ascending)[cols].head(head)
    print(f"\nTop {head} by {by} ({'asc' if ascending else 'desc'})"
          f"{' for '+estimator if estimator else ''}:")
    print(out.to_string(index=False, float_format=lambda x: f"{x:,.6g}"))
    return out

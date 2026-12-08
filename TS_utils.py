from __future__ import annotations

from typing import Iterable, Tuple, Dict, Any, Optional, Union
import shutil
import unicodedata
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

__all__ = ['print_section', 'descriptive_stats', 'DIFF', 'plot_arima_figures_and_metrics', 'plot_tx_results', 'make_tx_exog', 'make_tx_exog_org', 'align_for_autoarima', 'rolling_corr_rho']

def _display_len(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "FW" else 1 for ch in str(s))

def print_section(
    title: str,
    width: Optional[int] = None,
    top_char: str = "=",
    mid_char: str = "-",
    bottom_char: str = "=",
) -> None:
    if width is None:
        try:
            width = shutil.get_terminal_size(fallback=(100, 20)).columns
        except Exception:
            width = 100

    width = max(width, _display_len(title) + 4)

    print(top_char * width)
    inner = f" {title} "
    inner_len = _display_len(inner)
    left = (width - inner_len) // 2
    right = width - inner_len - left
    print(mid_char * left + inner + mid_char * right)
    print(bottom_char * width)

def descriptive_stats(data_list) -> pd.Series:
    data_array = pd.Series(data_list, dtype="float64").dropna().to_numpy()

    stats = {
        "count": float(len(data_array)),
        "mean": float(np.mean(data_array)) if len(data_array) else float("nan"),
        "max": float(np.max(data_array)) if len(data_array) else float("nan"),
        "min": float(np.min(data_array)) if len(data_array) else float("nan"),
        "std": float(np.std(data_array, ddof=1)) if len(data_array) > 1 else float("nan"),
        "skewness": float(pd.Series(data_array).skew()) if len(data_array) else float("nan"),
        "kurtosis": float(pd.Series(data_array).kurt()) if len(data_array) else float("nan"),
        "25%": float(np.percentile(data_array, 25)) if len(data_array) else float("nan"),
        "median": float(np.median(data_array)) if len(data_array) else float("nan"),
        "75%": float(np.percentile(data_array, 75)) if len(data_array) else float("nan"),
    }
    return pd.Series(stats)

def DIFF(Data, d: int):
    if d < 1:
        raise ValueError("The differencing order d must be an integer of at least 1.")
    X = list(Data)
    for _ in range(d):
        if len(X) < 2:
            raise ValueError("The differenced series is too short; d is too large.")
        X = [X[t] - X[t - 1] for t in range(1, len(X))]
    return X

def _to_series(x, name: Optional[str] = None) -> pd.Series:
    s = pd.Series(x, dtype=float).dropna().reset_index(drop=True)
    if name:
        s.name = name
    return s

def plot_arima_figures_and_metrics(
    y: Union[pd.Series, Iterable[float]],
    result,
    order: Tuple[int, int, int],
    outdir: str = "Fig101",
    prefix: str = "arima",
    model_name: Optional[str] = None,
    show: bool = True,
    dpi: int = 300
) -> Dict[str, Any]:

    p, d, q = order
    drop_initial = p + d
    if model_name is None:
        model_name = f"ARIMA({p},{d},{q})"

    y = pd.Series(y, dtype=float).reset_index(drop=True)
    yhat = pd.Series(result.fittedvalues).reset_index(drop=True)

    n = min(len(y), len(yhat))
    y, yhat = y.iloc[:n], yhat.iloc[:n]

    eval_start = drop_initial + 1
    if eval_start >= n:
        raise ValueError(
            f"Empty evaluation interval. (Data length n={n}, p+d={drop_initial})"
        )

    y_eval = y.iloc[eval_start:]
    yhat_eval = yhat.iloc[eval_start:]
    resid_eval = y_eval - yhat_eval

    mae = float(np.mean(np.abs(resid_eval.values)))
    mse = float(np.mean(resid_eval.values ** 2))
    rmse = float(np.sqrt(mse))

    try:
        aic = float(result.aic)
    except Exception:
        aic = float("nan")
    try:
        bic = float(result.bic)
    except Exception:
        bic = float("nan")
    try:
        loglik = float(result.llf)
    except Exception:

        loglik = float(getattr(result, "loglikelihood", np.nan))

    print(f"MAE: {mae:.6f} | MSE: {mse:.6f} | RMSE: {rmse:.6f} | "
          f"AIC: {aic:.6f} | BIC: {bic:.6f} | LogLik: {loglik:.6f}")

    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "aic": aic,
        "bic": bic,
        "loglik": loglik,
        "residuals": resid_eval,
        "fitted": yhat_eval
    }

def plot_tx_results(
    Yt,
    Wt,
    ell: int,
    rho0: float = None,
    lag: int = 1,
    drop_zero: bool = False,
    save: bool = True,
    save_path: str = None,
    legend_loc: str = "inside",
    figsize: Optional[Tuple[int, int]] = (10, 5)
):
    if make_tx_exog is None:
        raise RuntimeError("make_tx_exog could not be found.")

    result = make_tx_exog(Yt, Wt, window=ell, rho0=rho0, lag=lag)
    I, W1, W2, rho = result["I"], result["W1"], result["W2"], result["rho"]

    if drop_zero:
        W1 = W1[W1 != 0]
        W2 = W2[W2 != 0]

    fig, ax1 = plt.subplots(figsize = figsize)

    ax1.plot(W1.index, W1, "rx", markersize=4, label=fr"$\rho_t \geq \rho_0$", alpha=0.6)
    ax1.plot(W2.index, W2, "b*", markersize=5, label=fr"$\rho_t < \rho_0$", alpha=0.6)
    ax1.set_ylabel(r"$W_{t}$ values")
    ax1.set_xlabel(r"Time ($t$)")

    ax2 = ax1.twinx()
    label_string = r"$\text{Indicator } \mathbb{I}_{ \{ \rho_t(\ell) \geq \rho_{0} \} }$"
    ax2.plot(I.index, I, "gx", markersize=4, label= label_string, alpha=1.0)
    ax2.set_ylabel("Indicator")

    ax3 = ax1.twinx()
    ax2.spines["right"].set_position(("outward", 60))
    ax3.plot(rho.index, rho, color="purple", linewidth=1.5, label=fr"$\rho_t (\ell)$")
    if rho0 is not None:
        ax3.axhline(y=rho0, color="green", linestyle="--", linewidth=1, label=fr"$\rho_0={rho0}$")
    ax3.set_ylabel("Rolling correlation")

    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    lines3, labels3 = ax3.get_legend_handles_labels()
    handles = lines + lines2 + lines3
    labels_all = labels + labels2 + labels3

    if legend_loc == "inside":
        ax1.legend(handles, labels_all, loc="upper right")
    elif legend_loc == "outside_right":
        ax1.legend(handles, labels_all,
                   loc="center left", bbox_to_anchor=(1.05, 0.5),
                   borderaxespad=0.0)
        fig.subplots_adjust(right=0.8)
    elif legend_loc == "outside_top":
        ax1.legend(handles, labels_all,
                   loc="lower center", bbox_to_anchor=(0.5, 1.02),
                   ncol=3)
        fig.subplots_adjust(top=0.85)
    elif legend_loc == "inside_bottom":
        ax1.legend(handles, labels_all, loc="lower right")
    elif legend_loc == "outside_bottom":
        ax1.legend(handles, labels_all,
                   loc="upper center", bbox_to_anchor=(0.5, -0.15),
                   ncol=5)
        fig.subplots_adjust(bottom=0.2)
    else:
        raise ValueError("legend_loc must be one of 'inside', 'outside_right', 'outside_top', 'inside_bottom', 'outside_bottom'")

    title = fr"TX decomposition with $\rho_t({ell})$ and threshold $\rho_0 = {{{rho0}}}$"
    plt.title(title)
    plt.tight_layout()

    if save:
        if save_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = f"tx_results_ell{ell}_rho{rho0}_{timestamp}.png"
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"[INFO] Plot saved to {save_path}")

    plt.show()

def rolling_corr_rho(
    x: ArrayLike, u: ArrayLike, window: int,
    *, min_periods: Optional[int] = None, center: bool = False
) -> pd.Series:
    s1 = _to_series(x, "X")
    s2 = _to_series(u, "U")
    n = min(len(s1), len(s2))
    s1, s2 = s1.iloc[:n], s2.iloc[:n]
    if min_periods is None:
        min_periods = window
    rho = s1.rolling(window=window, min_periods=min_periods, center=center).corr(s2)
    rho.name = rf"rho_t({window})"
    return rho

def make_tx_exog(
    x: ArrayLike,
    u: ArrayLike,
    *,
    window: int,
    rho0: float,
    lag: int = 1,
    min_periods: Optional[int] = None,
    center: bool = False,
    names: Tuple[str, str] = ("W1", "W2")
) -> Dict[str, pd.Series]:
    x_s = _to_series(x, "X")
    u_s = _to_series(u, "U")
    n = min(len(x_s), len(u_s))
    x_s, u_s = x_s.iloc[:n], u_s.iloc[:n]

    rho = rolling_corr_rho(x_s, u_s, window, min_periods=window, center=center)
    I = (rho.shift(lag) >= float(rho0)).fillna(0.0).astype(float)

    W1 = (u_s * I).rename(names[0])
    W2 = (u_s * (1.0 - I)).rename(names[1])

    exog = pd.concat([W1, W2], axis=1)

    return {
        "rho": rho,
        "I": I.rename("I"),
        "W1": W1,
        "W2": W2,
        "exog": exog
    }

def make_tx_exog_org(
    x: ArrayLike,
    u: ArrayLike,
    *,
    window: int,
    rho0: float,
    lag: int = 1,
    min_periods: Optional[int] = None,
    center: bool = False,
    names: Tuple[str, str] = ("W1", "W2")
) -> Dict[str, pd.Series]:
    x_s = _to_series(x, "X")
    u_s = _to_series(u, "U")
    n = min(len(x_s), len(u_s))
    x_s, u_s = x_s.iloc[:n], u_s.iloc[:n]

    rho = rolling_corr_rho(x_s, u_s, window, min_periods=window, center=center)
    I = (rho.shift(lag) >= float(rho0)).fillna(0.0).astype(float)

    W1 = (u_s * I).rename(names[0])
    W2 = (u_s * (1.0 - I)).rename(names[1])

    exog = pd.concat([W1, W2], axis=1)

    return {
        "rho": rho,
        "I": I.rename("I"),
        "W1": W1,
        "W2": W2,
        "exog": exog
    }

def align_for_autoarima(
    Xt_level: Union[pd.Series, Iterable[float]],
    exog: Union[pd.Series, pd.DataFrame]
) -> Tuple[pd.Series, pd.DataFrame]:
    y = pd.Series(Xt_level, dtype=float).reset_index(drop=True)

    if isinstance(exog, pd.Series):
        E = exog.astype(float).reset_index(drop=True).to_frame("exog")
    else:
        E = pd.DataFrame(exog).astype(float).reset_index(drop=True)

    E = E.reindex(range(len(y)))

    return y, E

from __future__ import annotations
from typing import Optional, Dict, Union
import numpy as np
import pandas as pd

from pmdarima.arima import AutoARIMA

ArrayLike = Union[pd.Series, pd.DataFrame, np.ndarray, list]

__all__ = ['AutoARIMAGARCHPipeline']

class AutoARIMAGARCHPipeline:

    def __init__(self, y: ArrayLike, index_reset: bool = True):
        self.y = pd.Series(y).dropna()
        if index_reset:
            self.y.index = pd.RangeIndex(start=0, stop=len(self.y))
        self.model_arima = None
        self.y_hat_in: Optional[pd.Series] = None
        self.resid: Optional[pd.Series] = None
        self.model_garch = None
        self._arima_order = None
        self._aic: Optional[float] = None

    def _infer_arima_order(self):
        ord_ = None
        m = self.model_arima
        try:
            if hasattr(m, "order"):
                ord_ = m.order() if callable(m.order) else m.order
        except Exception:
            ord_ = None
        if ord_ is None:
            try:
                if hasattr(m, "model_") and hasattr(m.model_, "order"):
                    ord_ = m.model_.order
            except Exception:
                ord_ = None
        if ord_ is not None:
            try:
                ord_ = tuple(int(x) for x in ord_)
            except Exception:
                pass
        return ord_

    def fit_arima(self, include_intercept: Optional[bool] = None, **auto_arima_kwargs) -> None:
        defaults = dict(
            start_p=0, start_q=0, max_p=5, max_q=5, d=None,
            seasonal=False, stepwise=False, suppress_warnings=True,
            information_criterion='aic', n_jobs=1, with_intercept=True,
        )
        for k, v in defaults.items():
            auto_arima_kwargs.setdefault(k, v)
        if 'with_intercept' not in auto_arima_kwargs and include_intercept is not None:
            auto_arima_kwargs['with_intercept'] = bool(include_intercept)

        self.model_arima = AutoARIMA(**auto_arima_kwargs).fit(self.y)
        self.y_hat_in = pd.Series(self.model_arima.predict_in_sample(), index=self.y.index)

        try:
            self._aic = self.model_arima.aic()
        except Exception:
            try:
                self._aic = self.model_arima.aic
            except Exception:
                self._aic = None

        self._arima_order = self._infer_arima_order()
        self.resid = (self.y - self.y_hat_in)

    def arima_summary(self, print_out: bool = True, save_path: Optional[str] = None) -> Optional[str]:
        if self.model_arima is None:
            raise RuntimeError("Run fit_arima() first")
        try:
            summ = str(self.model_arima.summary())
        except Exception:
            summ = f"ARIMA order: {self._arima_order}, AIC: {self._aic}"
        if save_path:
            with open(save_path, "w", encoding="utf-8") as f:
                f.write(summ)
        if print_out:
            print(summ)
            return None
        return summ

    def in_sample_metrics(self) -> Dict[str, float]:
        if self.y_hat_in is None:
            raise RuntimeError("Run fit_arima() first")
        err = (self.y - self.y_hat_in).to_numpy(dtype=float)
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        return {"MAE": mae, "RMSE": rmse, "AIC": (self._aic if self._aic is not None else float("nan"))}

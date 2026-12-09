"""Forecast model adapters implementing a common panel interface:

    forecast(panel, origin, horizons) -> DataFrame[product, horizon, p10, p50, p90]

`panel` maps product -> weekly series (date, mean, min, max) already truncated
at `origin` (the last week a model may see). Prices are COP/kg.
"""
from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd

from preciocentral.application.features import build_design, regularize_weekly

log = logging.getLogger(__name__)
Q = (0.1, 0.5, 0.9)


def truncate_panel(panel: dict, origin) -> dict:
    origin = pd.Timestamp(origin)
    out = {}
    for p, df in panel.items():
        d = df[df["date"] <= origin]
        if len(d) and d["date"].max() == origin:
            out[p] = d
    return out


def _rows(product, horizons, p10, p50, p90):
    return [dict(product=product, horizon=h, p10=a, p50=b, p90=c)
            for h, a, b, c in zip(horizons, p10, p50, p90)]


def _empirical_band(lm: pd.Series, h: int, lookback: int = 156):
    r = (lm - lm.shift(h)).dropna().iloc[-lookback:]
    if len(r) < 20:
        return -0.1 * np.sqrt(h), 0.0, 0.1 * np.sqrt(h)
    return tuple(np.quantile(r, Q))


class Naive:
    """Last week's price; band from empirical h-step log returns (past only)."""
    name = "naive"

    def forecast(self, panel, origin, horizons):
        rows = []
        for p, df in panel.items():
            reg = regularize_weekly(df)
            lm = np.log(reg["mean"])
            last = reg["mean"].iloc[-1]
            if np.isnan(last):
                continue
            q = [_empirical_band(lm, h) for h in horizons]
            rows += _rows(p, horizons, [last * np.exp(a[0]) for a in q], [last] * len(horizons),
                          [last * np.exp(a[2]) for a in q])
        return pd.DataFrame(rows)


class SeasonalNaive:
    """Same week last year; band from empirical 52-week log changes."""
    name = "seasonal_naive"

    def forecast(self, panel, origin, horizons):
        rows = []
        for p, df in panel.items():
            s = regularize_weekly(df).set_index("date")["mean"]
            lm = np.log(s)
            r = (lm - lm.shift(52)).dropna().iloc[-156:]
            lo, hi = (np.quantile(r, [0.1, 0.9]) - np.median(r)) if len(r) > 20 else (-0.2, 0.2)
            for h in horizons:
                t = pd.Timestamp(origin) + pd.Timedelta(weeks=h - 52)
                base = s.get(t, np.nan)
                if np.isnan(base):
                    near = s[(s.index >= t - pd.Timedelta(weeks=1)) & (s.index <= t + pd.Timedelta(weeks=1))].dropna()
                    base = near.mean() if len(near) else s.dropna().iloc[-1]
                rows += _rows(p, [h], [base * np.exp(lo)], [base], [base * np.exp(hi)])
        return pd.DataFrame(rows)


def _fourier(dates: pd.DatetimeIndex, k: int = 2) -> pd.DataFrame:
    t = dates.dayofyear.values / 365.25
    return pd.DataFrame({f"{f}{i}": fn(2 * np.pi * i * t) for i in range(1, k + 1)
                         for f, fn in (("s", np.sin), ("c", np.cos))}, index=dates)


class Sarimax:
    """SARIMAX(1,1,1) on log price with annual Fourier terms (deterministic exog)."""
    name = "sarimax"

    def __init__(self, window: int = 260):
        self.window = window

    def forecast(self, panel, origin, horizons):
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        rows = []
        H = max(horizons)
        for p, df in panel.items():
            reg = regularize_weekly(df).iloc[-self.window:]
            y = np.log(reg["mean"].values)
            idx = pd.DatetimeIndex(reg["date"])
            fut = pd.date_range(idx[-1] + pd.Timedelta(weeks=1), periods=H, freq="7D")
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = SARIMAX(y, exog=_fourier(idx).values, order=(1, 1, 1), trend="n").fit(disp=False, maxiter=60)
                    fc = res.get_forecast(H, exog=_fourier(fut).values)
                    mu = fc.predicted_mean
                    ci = fc.conf_int(alpha=0.2)
            except Exception as exc:  # fall back to a naive point, flagged in logs
                log.warning("SARIMAX failed for %s at %s: %s", p, origin, exc)
                continue
            for h in horizons:
                rows += _rows(p, [h], [np.exp(ci[h - 1, 0])], [np.exp(mu[h - 1])], [np.exp(ci[h - 1, 1])])
        return pd.DataFrame(rows)


class LightGBMQuantile:
    """Global LightGBM across products; one model per horizon and quantile.
    Target: log return origin -> origin+h. Training rows only where the target
    week is <= origin (no peeking at actuals after the origin)."""
    name = "lightgbm"

    def __init__(self, exog: pd.DataFrame | None = None, calendar: pd.DataFrame | None = None,
                 n_estimators: int = 250, learning_rate: float = 0.04, supply: dict | None = None,
                 name: str = "lightgbm"):
        self.exog, self.calendar, self.supply, self.name = exog, calendar, supply, name
        self.params = dict(n_estimators=n_estimators, learning_rate=learning_rate, num_leaves=15,
                           min_child_samples=30, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, verbose=-1)
        self.last_shap = None
        self.last_features = None

    def _design(self, panel, h):
        Xs, ys, metas = [], [], []
        for k, (p, df) in enumerate(sorted(panel.items())):
            sup = None
            if self.supply is not None:
                sup = self.supply.get(p)
                if sup is None:  # keep a consistent column set across products
                    cols = next(iter(self.supply.values())).columns
                    sup = pd.DataFrame(np.nan, index=pd.DatetimeIndex(df["date"]), columns=cols)
            X, y, meta = build_design(df, h, exog=self.exog, calendar=self.calendar, supply=sup)
            X = X.assign(product_code=k)
            Xs.append(X); ys.append(y); metas.append(meta.assign(product=p))
        return pd.concat(Xs, ignore_index=True), pd.concat(ys, ignore_index=True), pd.concat(metas, ignore_index=True)

    def forecast(self, panel, origin, horizons):
        import lightgbm as lgb

        origin = pd.Timestamp(origin)
        rows, shap_rows = [], []
        for h in horizons:
            X, y, meta = self._design(panel, h)
            X["product_code"] = X["product_code"].astype("category")
            train = (meta["target_date"] <= origin) & y.notna()
            pred_mask = meta["date"] == origin
            if train.sum() < 100 or pred_mask.sum() == 0:
                continue
            preds = {}
            for q in Q:
                m = lgb.LGBMRegressor(objective="quantile", alpha=q, **self.params)
                m.fit(X[train], y[train])
                preds[q] = m.predict(X[pred_mask])
                if q == 0.5:
                    contrib = m.predict(X[pred_mask], pred_contrib=True)  # TreeSHAP values
                    for i, (_, r) in enumerate(meta[pred_mask].iterrows()):
                        for f, v in zip(list(X.columns) + ["__bias__"], contrib[i]):
                            shap_rows.append(dict(product=r["product"], horizon=h, feature=f,
                                                  shap=float(v),
                                                  value=float(X[pred_mask].iloc[i][f]) if f in X.columns and f != "product_code" else np.nan))
            stacked = np.sort(np.vstack([preds[q] for q in Q]), axis=0)  # no quantile crossing
            base = meta.loc[pred_mask, "mean"].values
            for i, p in enumerate(meta.loc[pred_mask, "product"]):
                rows += _rows(p, [h], [base[i] * np.exp(stacked[0, i])], [base[i] * np.exp(stacked[1, i])],
                              [base[i] * np.exp(stacked[2, i])])
        self.last_shap = pd.DataFrame(shap_rows) if shap_rows else None
        return pd.DataFrame(rows)


class ChronosBolt:
    """Zero-shot amazon/chronos-bolt-small on CPU (chronos-forecasting package)."""
    name = "chronos_bolt_small"

    def __init__(self, model_id: str = "amazon/chronos-bolt-small", context: int = 512):
        import torch  # noqa: F401  (fail fast if torch is missing)
        from chronos import BaseChronosPipeline

        self.pipe = BaseChronosPipeline.from_pretrained(model_id, device_map="cpu")
        self.context = context

    def forecast(self, panel, origin, horizons):
        import torch

        prods, ctx = [], []
        for p, df in sorted(panel.items()):
            s = regularize_weekly(df)["mean"].iloc[-self.context:]
            ctx.append(torch.tensor(s.values, dtype=torch.float32))  # NaN = missing, handled by Bolt
            prods.append(p)
        H = max(horizons)
        q, _ = self.pipe.predict_quantiles(ctx, prediction_length=H, quantile_levels=list(Q))
        rows = []
        for i, p in enumerate(prods):
            for h in horizons:
                rows += _rows(p, [h], [float(q[i, h - 1, 0])], [float(q[i, h - 1, 1])], [float(q[i, h - 1, 2])])
        return pd.DataFrame(rows)

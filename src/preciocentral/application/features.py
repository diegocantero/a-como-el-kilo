"""Feature builders for direct multi-horizon forecasting.

Convention: a row is a forecast *origin* t (the last observed week). Every
feature uses data at or before t only. The target is the log return between
t and t + horizon. Calendar features describe the *target* week, which is
known in advance and therefore not leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PRICE_LAGS = (1, 2, 4, 8, 52)
EXOG_LAGS = (1, 2, 4, 8)


def regularize_weekly(s: pd.DataFrame) -> pd.DataFrame:
    """Put a single-product series on a complete 7-day grid. Gaps stay NaN."""
    s = s.sort_values("date").drop_duplicates("date", keep="last")
    grid = pd.date_range(s["date"].min(), s["date"].max(), freq="7D")
    return s.set_index("date").reindex(grid).rename_axis("date").reset_index()


def price_features(reg: pd.DataFrame) -> pd.DataFrame:
    lm = np.log(reg["mean"])
    f = pd.DataFrame(index=reg.index)
    for k in PRICE_LAGS:
        f[f"ret_{k}"] = lm - lm.shift(k)
    for w in (4, 12, 52):
        f[f"dev_ma{w}"] = lm - lm.rolling(w, min_periods=max(2, w // 2)).mean()
    f["vol_8"] = (lm - lm.shift(1)).rolling(8, min_periods=4).std()
    f["spread"] = (reg["max"] - reg["min"]) / reg["mean"]
    f["spread_chg_4"] = f["spread"] - f["spread"].shift(4)
    return f


def build_design(
    s: pd.DataFrame,
    horizon: int,
    exog: pd.DataFrame | None = None,
    exog_lags=EXOG_LAGS,
    calendar: pd.DataFrame | None = None,
    supply: pd.DataFrame | None = None,
):
    """Return (X, y, meta) for one product.

    meta has date (origin), mean (price at origin) and target_date.
    y is NaN where the target week is not observed (e.g. the latest origins).
    """
    reg = regularize_weekly(s)
    lm = np.log(reg["mean"])
    X = price_features(reg)
    if exog is not None:
        ex = exog.reindex(reg["date"]).reset_index(drop=True)
        for col in ex.columns:
            for k in exog_lags:
                X[f"{col}_lag{k}"] = ex[col].shift(k)
    if supply is not None:
        # already aligned to publication dates (see application.supply): no extra shift
        sup = supply.reindex(reg["date"]).reset_index(drop=True)
        X = pd.concat([X, sup], axis=1)
    target_date = reg["date"] + pd.Timedelta(weeks=horizon)
    if calendar is not None:
        cal = calendar.reindex(target_date).reset_index(drop=True)
        cal.columns = [f"tgt_{c}" for c in cal.columns]
        X = pd.concat([X, cal], axis=1)
    y = lm.shift(-horizon) - lm
    meta = pd.DataFrame({"date": reg["date"], "mean": reg["mean"], "target_date": target_date})
    keep = lm.notna()
    return X[keep], y[keep], meta[keep]

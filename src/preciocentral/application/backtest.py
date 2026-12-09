"""Rolling-origin backtest helpers and metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd


def rolling_origins(dates, n_origins: int, step: int, max_horizon: int, min_train: int) -> list:
    """Return the last `n_origins` forecast origins, `step` weeks apart.

    An origin is the last week of data a model may see. The final origin leaves
    `max_horizon` weeks of actuals after it; the first one has at least
    `min_train` weeks of history up to and including it.
    """
    dates = pd.DatetimeIndex(sorted(dates))
    last = len(dates) - 1 - max_horizon
    idx = [last - k * step for k in range(n_origins)][::-1]
    if idx[0] < min_train - 1:
        raise ValueError("series too short for the requested backtest")
    return [dates[i] for i in idx]


def mae(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean(np.abs(y - p)))


def mape(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean(np.abs(y - p) / np.abs(y)) * 100)


def coverage(y, lo, hi) -> float:
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    return float(np.mean((y >= lo) & (y <= hi)))


BASELINES = ("naive", "seasonal_naive")


def run_backtest(panel: dict, models: list, origins, horizons, log=print) -> pd.DataFrame:
    """Rolling-origin evaluation: at each origin every model sees only data <= origin."""
    from preciocentral.adapters.models import truncate_panel

    actual = {p: df.set_index("date")["mean"] for p, df in panel.items()}
    out = []
    for i, origin in enumerate(origins):
        sub = truncate_panel(panel, origin)
        for m in models:
            fc = m.forecast(sub, origin, list(horizons))
            if fc is None or fc.empty:
                continue
            fc["model"] = m.name
            fc["origin"] = pd.Timestamp(origin)
            fc["target_date"] = fc["origin"] + pd.to_timedelta(fc["horizon"] * 7, unit="D")
            fc["actual"] = [actual[p].get(t, np.nan) for p, t in zip(fc["product"], fc["target_date"])]
            out.append(fc)
        log(f"origin {i + 1}/{len(origins)} {pd.Timestamp(origin).date()} done")
    bt = pd.concat(out, ignore_index=True)
    return bt.dropna(subset=["actual"])


def summarize(bt: pd.DataFrame) -> pd.DataFrame:
    """Per model/product/horizon metrics on the sample common to all models."""
    keys = ["product", "origin", "horizon"]
    n_models = bt["model"].nunique()
    common = bt.groupby(keys)["model"].transform("nunique") == n_models
    b = bt[common]
    rows = []
    for (model, product, h), g in b.groupby(["model", "product", "horizon"]):
        rows.append(dict(model=model, product=product, horizon=h, n=len(g),
                         mae=mae(g["actual"], g["p50"]), mape=mape(g["actual"], g["p50"]),
                         coverage_p10_p90=coverage(g["actual"], g["p10"], g["p90"])))
    return pd.DataFrame(rows)


def select_models(summary: pd.DataFrame) -> pd.DataFrame:
    """Best model per product by mean MAE over horizons; compared to the best baseline."""
    avg = summary.groupby(["product", "model"]).agg(mae=("mae", "mean"), mape=("mape", "mean"),
                                                    coverage=("coverage_p10_p90", "mean")).reset_index()
    rows = []
    for p, g in avg.groupby("product"):
        best = g.loc[g["mae"].idxmin()]
        base = g[g["model"].isin(BASELINES)]
        bbest = base.loc[base["mae"].idxmin()] if len(base) else best
        rows.append(dict(product=p, model=best["model"], mae=best["mae"], mape=best["mape"],
                         coverage=best["coverage"], baseline=bbest["model"], baseline_mae=bbest["mae"],
                         improvement_pct=100 * (1 - best["mae"] / bbest["mae"])))
    return pd.DataFrame(rows).set_index("product")


def split_origins(origins, n_test: int):
    """Earlier origins select the model; the last `n_test` origins are held out for reporting."""
    origins = sorted(origins)
    if not 0 < n_test < len(origins):
        raise ValueError("n_test must leave at least one selection origin")
    return origins[:-n_test], origins[-n_test:]


def heldout_selection(bt: pd.DataFrame, selection_origins, test_origins) -> pd.DataFrame:
    """Pick the best model per product on the selection window, report it on the test window.

    Columns: model, selection_mae, mae, mape, coverage (held-out, mean over horizons),
    baseline (best baseline on the selection window), baseline_mae (held-out), improvement_pct.
    """
    sel_sum = summarize(bt[bt["origin"].isin(list(selection_origins))])
    test_sum = summarize(bt[bt["origin"].isin(list(test_origins))])
    chosen = select_models(sel_sum)
    tavg = test_sum.groupby(["product", "model"]).agg(mae=("mae", "mean"), mape=("mape", "mean"),
                                                      coverage=("coverage_p10_p90", "mean"))
    rows = []
    for p, r in chosen.iterrows():
        if (p, r["model"]) not in tavg.index:
            continue
        t = tavg.loc[(p, r["model"])]
        b = tavg.loc[(p, r["baseline"])] if (p, r["baseline"]) in tavg.index else t
        rows.append(dict(product=p, model=r["model"], selection_mae=r["mae"], mae=t["mae"],
                         mape=t["mape"], coverage=t["coverage"], baseline=r["baseline"],
                         baseline_mae=b["mae"], improvement_pct=100 * (1 - t["mae"] / b["mae"])))
    return pd.DataFrame(rows).set_index("product")

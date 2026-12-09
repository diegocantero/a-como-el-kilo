"""Supply (tonnes entering the Central Mayorista) aligned to the weekly grain.

DANE publishes supply by product and market in fortnightly bulletins (1-15 and
16-end of month), a few weeks after the fortnight closes. We aggregate the
microdata to those fortnights and make a fortnight usable only `lag_days`
after it ends (default 28: conservative vs the observed ~3 week delay).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAG_DAYS = 28
YOY_PERIODS = 24  # fortnights per year
FEATURES = ("sup_tonnes_log", "sup_chg_prev", "sup_chg_yoy", "sup_total_chg_prev", "sup_total_chg_yoy")


def fortnight_totals(daily: pd.DataFrame) -> pd.DataFrame:
    """daily: date, product, group, kg -> period_start, period_end, product, tonnes.
    Adds 'GROUP:<group>' and 'TOTAL' series."""
    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"])
    first = d["date"].dt.day <= 15
    month = d["date"].dt.to_period("M").dt.start_time
    d["period_start"] = month.where(first, month + pd.Timedelta(days=15))
    parts = [d, d.assign(product="GROUP:" + d["group"]), d.assign(product="TOTAL")]
    f = pd.concat(parts).groupby(["period_start", "product"], as_index=False)["kg"].sum()
    ps = f["period_start"]
    f["period_end"] = np.where(ps.dt.day == 1, ps + pd.Timedelta(days=14),
                               ps.dt.to_period("M").dt.end_time.dt.normalize())
    f["period_end"] = pd.to_datetime(f["period_end"])
    f["tonnes"] = f.pop("kg") / 1000.0
    return f[["period_start", "period_end", "product", "tonnes"]]


def _period_features(f: pd.DataFrame, key: str) -> pd.DataFrame:
    s = f[f["product"] == key].set_index("period_start").sort_index()
    if s.empty:
        return s
    grid = pd.DatetimeIndex(sorted(set(f["period_start"])))
    s = s.reindex(grid)
    lt = np.log(s["tonnes"].where(s["tonnes"] > 0))
    out = pd.DataFrame({"sup_tonnes_log": lt, "sup_chg_prev": lt - lt.shift(1),
                        "sup_chg_yoy": lt - lt.shift(YOY_PERIODS)}, index=grid)
    out["period_end"] = [p + pd.Timedelta(days=14) if p.day == 1 else (p + pd.offsets.MonthEnd(0))
                         for p in grid]
    return out


def supply_features_weekly(f: pd.DataFrame, key: str, weeks, lag_days: int = LAG_DAYS) -> pd.DataFrame:
    """Latest published fortnight features for `key` at each week start."""
    pf = _period_features(f, key)
    w = pd.DataFrame({"week": pd.DatetimeIndex(weeks)}).sort_values("week")
    if pf.empty:
        return w.set_index("week")
    pf = pf.reset_index(drop=True)
    pf["usable_from"] = pf["period_end"] + pd.Timedelta(days=1 + lag_days)
    m = pd.merge_asof(w, pf.sort_values("usable_from"), left_on="week", right_on="usable_from")
    m = m.rename(columns={"period_end": "sup_period_end"}).set_index("week")
    return m[["sup_tonnes_log", "sup_chg_prev", "sup_chg_yoy", "sup_period_end"]]


def supply_panel(f: pd.DataFrame, aliases: dict, weeks, lag_days: int = LAG_DAYS) -> dict:
    """product (price name) -> weekly supply features (product/group + market total)."""
    total = supply_features_weekly(f, "TOTAL", weeks, lag_days)
    total = total[["sup_chg_prev", "sup_chg_yoy"]].add_prefix("sup_total_").rename(
        columns=lambda c: c.replace("sup_total_sup_", "sup_total_"))
    known = set(f["product"])
    out = {}
    for product, key in aliases.items():
        if key not in known:
            continue
        w = supply_features_weekly(f, key, weeks, lag_days).drop(columns="sup_period_end")
        out[product] = pd.concat([w, total], axis=1)
    return out

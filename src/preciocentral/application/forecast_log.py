"""Forecast log: keep every published forecast so it can be checked against the real price later.

One row per (origin, product, horizon) for the selected model only. The first forecast written
for a key is kept: re-running the pipeline for the same week never rewrites history.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

KEY = ["origin", "product", "horizon"]
COLS = ["run_date", "origin", "product", "horizon", "target_date", "model",
        "latest_price", "p10", "p50", "p90"]


def _read(path: Path) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame(columns=COLS)
    return pd.read_csv(path, parse_dates=["origin", "target_date"])


def append_forecasts(path: Path, fc: pd.DataFrame, run_date: str | None = None) -> pd.DataFrame:
    run_date = run_date or pd.Timestamp.today().date().isoformat()
    new = fc[fc["selected"]].copy()
    new["run_date"] = run_date
    new = new[COLS]
    old = _read(path)
    log = pd.concat([old, new], ignore_index=True) if len(old) else new
    log = log.drop_duplicates(KEY, keep="first").sort_values(KEY).reset_index(drop=True)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(path, index=False, date_format="%Y-%m-%d")
    return log


def score(log: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Add the real weekly mean price for each target week, the % error and whether it fell in range."""
    actual = prices[["date", "product", "mean"]].rename(columns={"date": "target_date", "mean": "actual"})
    s = log.merge(actual, on=["target_date", "product"], how="left")
    s["error_pct"] = ((s["p50"] / s["actual"] - 1) * 100).round(1)
    inside = (s["actual"] >= s["p10"]) & (s["actual"] <= s["p90"])
    s["in_range"] = inside.astype("boolean").mask(s["actual"].isna())
    return s

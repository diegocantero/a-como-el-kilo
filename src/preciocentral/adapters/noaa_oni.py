"""NOAA CPC Oceanic Nino Index (ONI): 3-month running SST anomaly in Nino 3.4."""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import requests

URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
SEASON_END = {"DJF": 2, "JFM": 3, "FMA": 4, "MAM": 5, "AMJ": 6, "MJJ": 7, "JJA": 8,
              "JAS": 9, "ASO": 10, "SON": 11, "OND": 12, "NDJ": 1}


def fetch(cache: Path) -> str:
    if cache.exists():
        return cache.read_text(encoding="utf8")
    txt = requests.get(URL, timeout=60).text
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(txt, encoding="utf8")
    return txt


def parse_oni_ascii(txt: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(txt), sep=r"\s+")
    df.columns = [c.upper() for c in df.columns]
    end = df["SEAS"].map(SEASON_END)
    # NDJ of year Y ends in January of Y+1
    year = df["YR"] + (df["SEAS"] == "NDJ").astype(int)
    return pd.DataFrame({"year": year.astype(int), "end_month": end.astype(int),
                         "oni": df["ANOM"].astype(float)})


def oni_available_weekly(oni: pd.DataFrame, weeks: pd.DatetimeIndex,
                         publication_lag_months: int = 1) -> pd.DataFrame:
    """Value of the latest ONI season already published at each week.

    A season ending in month M is published during month M+1, so with a
    conservative lag it is usable from month M+1+lag... we use it from M+2.
    """
    o = oni.copy()
    o["usable_from"] = pd.to_datetime(dict(year=o["year"], month=o["end_month"], day=1)) \
        + pd.DateOffset(months=1 + publication_lag_months)
    o = o.sort_values("usable_from")
    w = pd.DataFrame({"week": pd.DatetimeIndex(weeks)}).sort_values("week")
    m = pd.merge_asof(w, o[["usable_from", "oni"]], left_on="week", right_on="usable_from")
    return m.set_index("week")[["oni"]]

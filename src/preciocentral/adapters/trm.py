"""TRM (COP/USD representative market rate), official series certified by the
Superintendencia Financiera and published on datos.gov.co (the same series
Banco de la Republica republishes)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

URL = "https://www.datos.gov.co/resource/32sa-8pi3.json"


def fetch(cache: Path) -> pd.DataFrame:
    if cache.exists():
        return pd.read_csv(cache, parse_dates=["date"])
    rows = requests.get(URL, params={"$limit": 50000, "$order": "vigenciadesde ASC",
                                     "$where": "vigenciadesde >= '2011-01-01'"}, timeout=120).json()
    df = pd.DataFrame(rows)
    df = pd.DataFrame({"date": pd.to_datetime(df["vigenciadesde"]), "trm": df["valor"].astype(float)})
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def weekly_trm(df: pd.DataFrame) -> pd.DataFrame:
    s = df.set_index("date")["trm"].resample("D").ffill()
    w = s.resample("W-FRI", label="right", closed="right").mean()
    w.index = w.index - pd.Timedelta(days=6)
    return pd.DataFrame({"trm_chg4": w.pct_change(4, fill_method=None)})

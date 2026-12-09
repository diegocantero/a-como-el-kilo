"""Open-Meteo historical weather (ERA5-based archive API), aggregated to SIPSA weeks.

Producing zones (see docs/eda.md for the rationale):
- Oriente antioqueno: Rionegro and Marinilla (potato, vegetables, beans, avocado).
- Norte antioqueno: Santa Rosa de Osos (potato, dairy, tree tomato).
- Suroeste antioqueno: Jerico (fruits, plantain, coffee-belt crops).
- Uraba: Apartado (banana, plantain).
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

URL = "https://archive-api.open-meteo.com/v1/archive"
ZONES = {
    "oriente": [(6.155, -75.374), (6.174, -75.336)],
    "norte": [(6.647, -75.460)],
    "suroeste": [(5.790, -75.785)],
    "uraba": [(7.883, -76.626)],
}
DAILY = "precipitation_sum,temperature_2m_mean"


def fetch_point(lat: float, lon: float, start: str, end: str, cache: Path) -> pd.DataFrame:
    if cache.exists():
        return pd.read_csv(cache, parse_dates=["date"])
    r = requests.get(URL, params=dict(latitude=lat, longitude=lon, start_date=start,
                                      end_date=end, daily=DAILY, timezone="America/Bogota"),
                     timeout=120)
    r.raise_for_status()
    d = r.json()["daily"]
    df = pd.DataFrame({"date": pd.to_datetime(d["time"]),
                       "precipitation_sum": d["precipitation_sum"],
                       "temperature_2m_mean": d["temperature_2m_mean"]})
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    time.sleep(1.0)
    return df


def daily_to_weekly(daily: pd.DataFrame) -> pd.DataFrame:
    """Aggregate to Saturday-starting weeks: rain = sum, temp = mean."""
    d = daily.set_index("date")
    g = d.resample("W-FRI", label="right", closed="right")  # bins end on Friday
    out = pd.DataFrame({"rain": g["precipitation_sum"].sum(min_count=4),
                        "temp": g["temperature_2m_mean"].mean()})
    out.index = out.index - pd.Timedelta(days=6)  # label by the Saturday start
    return out


def weekly_weather(start: str, end: str, cache_dir: Path) -> pd.DataFrame:
    cols = {}
    for zone, points in ZONES.items():
        weekly = []
        for lat, lon in points:
            daily = fetch_point(lat, lon, start, end, cache_dir / f"openmeteo_{lat}_{lon}_{start}_{end}.csv")
            weekly.append(daily_to_weekly(daily))
        w = sum(weekly) / len(weekly)
        cols[f"rain_{zone}"] = w["rain"]
        if zone in ("oriente", "norte"):
            cols[f"temp_{zone}"] = w["temp"]
    out = pd.DataFrame(cols)
    # anomaly vs the same week-of-year climatology helps trees separate season from shock
    woy = out.index.isocalendar().week.values
    for c in [c for c in out.columns if c.startswith("rain_")]:
        # expanding climatology from *previous* years only (no look-ahead)
        clim = out.groupby(woy)[c].transform(lambda s: s.shift(1).expanding().mean())
        out[f"{c}_anom"] = out[c] - clim
    return out

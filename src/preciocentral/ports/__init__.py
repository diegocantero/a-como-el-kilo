"""Ports: abstract interfaces the application layer depends on."""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

import pandas as pd


class PriceSource(Protocol):
    def read(self, path: Path) -> pd.DataFrame:
        """Return columns: date, product, category, market, min, max, mean."""


class WeatherSource(Protocol):
    def weekly(self, start: str, end: str) -> pd.DataFrame:
        """Return weekly weather indexed by week_start (Saturday-aligned)."""


class ClimateIndexSource(Protocol):
    def monthly(self) -> pd.DataFrame:
        """Return columns: year, month, value."""


class SupplySource(Protocol):
    def read(self, path: Path) -> pd.DataFrame:
        """Return daily supply for one market: date, product, group, kg."""


class CalendarSource(Protocol):
    def weekly(self, weeks: pd.DatetimeIndex) -> pd.DataFrame:
        """Return calendar features indexed by week start."""


class ForecastModel(Protocol):
    name: str

    def fit_predict(self, history: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
        """Given a single product history (date, mean, + features) up to the origin,
        return rows: horizon, p10, p50, p90."""


class Explainer(Protocol):
    def explain(self, product: str, change_pct: float, drivers: list[tuple[str, float]]) -> str:
        """Turn numeric drivers into a short sentence. Never invents numbers."""

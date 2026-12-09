"""Pure domain objects. No I/O."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import date, timedelta

TARGET_MARKET = "Medellín, Central Mayorista de Antioquia"
HORIZONS = (1, 2, 3, 4)
QUANTILES = (0.1, 0.5, 0.9)


@dataclass(frozen=True)
class PriceObservation:
    week_start: date
    product: str
    category: str
    market: str
    min_price: float
    max_price: float
    mean_price: float


@dataclass(frozen=True)
class Forecast:
    product: str
    origin: date  # last observed week
    horizon: int  # weeks ahead
    target_week: date
    p10: float
    p50: float
    p90: float
    model: str


def normalize_text(s: str) -> str:
    """Lowercase, strip accents and collapse whitespace (for matching only)."""
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", s).strip().lower()


def clean_label(s: str) -> str:
    """Display form: collapse whitespace, strip trailing asterisks/notes."""
    s = re.sub(r"\s+", " ", str(s)).strip()
    return re.sub(r"\s*\*+$", "", s)


def is_target_market(market: str) -> bool:
    n = normalize_text(market)
    return "medellin" in n and "central mayorista" in n


def week_start_of(d) -> date:
    """SIPSA weeks run Saturday to Friday; return the Saturday starting d's week."""
    if hasattr(d, "date") and callable(d.date):
        d = d.date()
    return d - timedelta(days=(d.weekday() - 5) % 7)

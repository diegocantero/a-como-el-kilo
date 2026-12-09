"""Explainer adapters. The model produces the numbers; the explainer only words them."""
from __future__ import annotations

import re

import pandas as pd

ZONE = {"oriente": "Oriente antioqueño", "norte": "Norte antioqueño",
        "suroeste": "Suroeste antioqueño", "uraba": "Urabá"}
SIMPLE = {
    "ret_1": "last week's price change ({v:+.0%})",
    "ret_2": "the 2-week price change ({v:+.0%})",
    "ret_4": "the 4-week price change ({v:+.0%})",
    "ret_8": "the 8-week price change ({v:+.0%})",
    "ret_52": "the price vs the same week last year ({v:+.0%})",
    "dev_ma4": "the price vs its 4-week average ({v:+.0%})",
    "dev_ma12": "the price vs its 12-week average ({v:+.0%})",
    "dev_ma52": "the price vs its 1-year average ({v:+.0%})",
    "vol_8": "recent volatility",
    "spread": "the min-max spread within the week ({v:.0%})",
    "spread_chg_4": "the change in the min-max spread",
    "tgt_december": "the December season",
    "tgt_semana_santa": "Semana Santa",
    "tgt_feria_flores": "Feria de las Flores",
    "tgt_holidays": "public holidays in the target week",
    "tgt_long_weekend": "a long weekend (puente) in the target week",
    "tgt_paydays": "paydays (15th/30th) in the target week",
    "tgt_week_of_year": "the time of year (week {v:.0f})",
    "tgt_month": "the time of year",
    "tgt_rainy_season": "the rainy season calendar",
}


def describe_feature(name: str, value) -> str:
    def fmt(t):
        try:
            return t.format(v=value)
        except (ValueError, TypeError):
            return re.sub(r"\s*\(\{v[^}]*\}\)", "", t)

    if name in SIMPLE:
        return fmt(SIMPLE[name])
    m = re.match(r"(rain|temp)_(\w+?)(_anom)?_lag(\d+)$", name)
    if m:
        kind, zone, anom, lag = m.groups()
        what = "rainfall" if kind == "rain" else "temperature"
        unit = "mm" if kind == "rain" else "°C"
        extra = " anomaly" if anom else ""
        try:
            val = f" ({value:+.0f} {unit})" if anom else f" ({value:.0f} {unit})"
        except (TypeError, ValueError):
            val = ""
        return f"{what}{extra} in {ZONE.get(zone, zone)} {lag} weeks before{val}"
    m = re.match(r"oni_lag(\d+)$", name)
    if m:
        return f"the El Niño/La Niña index (ONI {value:+.1f})" if value == value else "the ONI index"
    m = re.match(r"trm_chg4_lag(\d+)$", name)
    if m:
        return f"the exchange rate trend (TRM {value:+.1%} in 4 weeks)" if value == value else "the exchange rate"
    return name


def _chg(v, what: str) -> str:
    """'el precio subió 2% <what>' / 'bajó'."""
    try:
        return f"el precio {'subió' if v >= 0 else 'bajó'} {abs(v):.0%} {what}"
    except (TypeError, ValueError):
        return f"el cambio de precio {what}"


def _dev(v, ref: str) -> str:
    try:
        return f"el precio está {abs(v):.0%} {'por encima' if v >= 0 else 'por debajo'} de {ref}"
    except (TypeError, ValueError):
        return f"el precio frente a {ref}"


SIMPLE_ES = {
    "ret_1": lambda v: _chg(v, "la semana pasada"),
    "ret_2": lambda v: _chg(v, "en las últimas 2 semanas"),
    "ret_4": lambda v: _chg(v, "en el último mes"),
    "ret_8": lambda v: _chg(v, "en los últimos 2 meses"),
    "ret_52": lambda v: _dev(v, "la misma semana del año pasado"),
    "dev_ma4": lambda v: _dev(v, "su promedio del último mes"),
    "dev_ma12": lambda v: _dev(v, "su promedio de los últimos 3 meses"),
    "dev_ma52": lambda v: _dev(v, "su promedio del último año"),
    "vol_8": lambda v: "el precio ha estado muy variable últimamente",
    "spread": lambda v: "la diferencia entre el precio más bajo y el más alto de la semana",
    "spread_chg_4": lambda v: "el cambio en esa diferencia entre precio bajo y alto",
    "tgt_december": lambda v: "la temporada de diciembre",
    "tgt_semana_santa": lambda v: "Semana Santa",
    "tgt_feria_flores": lambda v: "la Feria de las Flores",
    "tgt_holidays": lambda v: "festivos en la semana",
    "tgt_long_weekend": lambda v: "un puente festivo",
    "tgt_paydays": lambda v: "días de quincena",
    "tgt_week_of_year": lambda v: "la época del año",
    "tgt_month": lambda v: "la época del año",
    "tgt_rainy_season": lambda v: "la temporada de lluvias",
}


def describe_feature_es(name: str, value) -> str:
    """Plain-Spanish wording of one model input, for non-technical readers."""
    if name in SIMPLE_ES:
        return SIMPLE_ES[name](value)
    m = re.match(r"(rain|temp)_(\w+?)(_anom)?_lag(\d+)$", name)
    if m:
        kind, zone, anom, lag = m.groups()
        what = "la lluvia" if kind == "rain" else "la temperatura"
        if anom:
            what += " (más o menos de lo normal)"
        return f"{what} en {ZONE.get(zone, zone)} hace {lag} semanas"
    if re.match(r"oni_lag\d+$", name):
        return "el fenómeno de El Niño / La Niña"
    if re.match(r"trm_chg4_lag\d+$", name):
        return "el precio del dólar"
    return name


def drivers_text_es(drivers) -> str:
    parts = [f"{describe_feature_es(f, v)} (empuja el precio hacia {'arriba' if s > 0 else 'abajo'})"
             for f, s, v in drivers]
    return "; ".join(parts)


def top_drivers(shap: pd.DataFrame, k: int = 3):
    s = shap[~shap["feature"].isin(["__bias__", "product_code"])].copy()
    s = s.reindex(s["shap"].abs().sort_values(ascending=False).index).head(k)
    return [(r.feature, float(r.shap), r.value) for r in s.itertuples()]


class TemplateExplainer:
    """Deterministic text built from SHAP drivers. No external calls."""

    def explain(self, product: str, change: float, band: tuple[float, float], drivers) -> str:
        head = (f"{product}: expected {change:+.1%} next week "
                f"(range {band[0]:+.1%} to {band[1]:+.1%}).")
        if not drivers:
            return head
        parts = [f"{describe_feature(f, v)} ({'pushes up' if s > 0 else 'pushes down'})"
                 for f, s, v in drivers]
        return head + " Main drivers: " + "; ".join(parts) + "."


class LLMExplainer:
    """Stub adapter for a local Ollama or an OpenRouter model.

    It must receive the numbers and the drivers already computed and is only
    allowed to rephrase them. Not wired in: no API keys are available, and the
    template explainer is used by default.
    """

    def __init__(self, endpoint: str = "http://localhost:11434/api/generate", model: str = "qwen2.5:7b"):
        self.endpoint, self.model = endpoint, model

    def explain(self, product, change, band, drivers) -> str:  # pragma: no cover
        raise NotImplementedError(
            "Configure Ollama/OpenRouter, send TemplateExplainer output as the prompt, and "
            "validate that every number in the reply appears in the prompt.")

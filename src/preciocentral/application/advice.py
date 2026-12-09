"""Turn a 4-week forecast into a practical, plain-language suggestion.

Rule (heuristic, based on held-out error of ~6% at 1 week, ~14% at 4 weeks):
  change >= +5%  -> buy early
  change <= -5%  -> wait / buy small
  otherwise      -> buy as usual
The P10-P90 range wider than 50% of P50 marks the suggestion as low confidence.
User-facing strings are in Spanish because the dashboard audience is local.
"""
from __future__ import annotations

from dataclasses import dataclass

THRESHOLD_PCT = 5.0
WIDE_RANGE = 0.5

LABELS = {
    "buy": "Comprar antes",
    "wait": "Esperar / comprar poco",
    "steady": "Comprar normal",
}


@dataclass(frozen=True)
class Advice:
    action: str
    label: str
    change_pct: float
    uncertain: bool
    summary: str
    buyer: str
    seller: str


def _cop(v: float) -> str:
    return "$" + f"{v:,.0f}".replace(",", ".")


def advise(latest: float, p10: float, p50: float, p90: float) -> Advice:
    change = round((p50 / latest - 1) * 100, 1)
    rng = f"{_cop(p10)} a {_cop(p90)} por kg"
    if change >= THRESHOLD_PCT:
        action = "buy"
        summary = f"Se espera que suba cerca de {abs(change):.0f}% en 4 semanas (rango probable {rng})."
        buyer = ("Si comprás: abastecete ahora para las próximas semanas si el producto aguanta, "
                 "o pactá un precio fijo con tu proveedor. Si se daña rápido, asegurá el precio en vez de almacenar.")
        seller = "Si vendés: no hace falta rebajar; podés sostener o subir de a poco tu precio."
    elif change <= -THRESHOLD_PCT:
        action = "wait"
        summary = f"Se espera que baje cerca de {abs(change):.0f}% en 4 semanas (rango probable {rng})."
        buyer = "Si comprás: comprá solo lo de esta semana, en poca cantidad, y negociá. El precio debería mejorar."
        seller = "Si vendés: rotá el inventario rápido; no lo guardes esperando mejor precio."
    else:
        action = "steady"
        summary = f"Se espera estable ({change:+.1f}% en 4 semanas, rango probable {rng})."
        buyer = "Si comprás: seguí tu rutina normal; no hay razón para adelantar ni esperar."
        seller = "Si vendés: mantené tus precios habituales."
    uncertain = (p90 - p10) / p50 > WIDE_RANGE
    return Advice(action, LABELS[action], change, uncertain, summary, buyer, seller)

"""DANE SIPSA_A supply (abastecimiento) microdata adapter.

Source: https://www.dane.gov.co/index.php/estadisticas-por-tema/agropecuario/
sistema-de-informacion-de-precios-sipsa/componente-abastecimientos-1
One workbook per year ("anex-Microdato-abastecimiento-YYYY.xlsx" /
"microdato-abastecimiento-YYYY.xlsx") with one sheet per four-month block.
Each data row is one truck/entry: market, date, origin, group, food, kg.
"""
from __future__ import annotations

import unicodedata
from pathlib import Path

import openpyxl
import pandas as pd

MARKET = "Medellín, Central Mayorista de Antioquia"
URL_PAGE = ("https://www.dane.gov.co/index.php/estadisticas-por-tema/agropecuario/"
            "sistema-de-informacion-de-precios-sipsa/componente-abastecimientos-1")


def _norm(x) -> str:
    return unicodedata.normalize("NFC", str(x)).strip() if x is not None else ""


def _key(x) -> str:
    s = unicodedata.normalize("NFKD", _norm(x)).encode("ascii", "ignore").decode().lower()
    return " ".join(s.split())


class SipsaSupplyMicrodata:
    """SupplySource: read one microdata workbook, keep one market, sum kg per day and food."""

    def __init__(self, market: str = MARKET):
        self.market_key = _key(market)

    def read(self, path: Path) -> pd.DataFrame:
        wb = openpyxl.load_workbook(path, read_only=True)
        recs = []
        for ws in wb.worksheets:
            cols = None
            for r in ws.iter_rows(values_only=True):
                if cols is None:
                    keys = [_key(c) for c in r]
                    if "cant kg" in keys:
                        cols = {k: keys.index(k) for k in keys if k}
                        i_m = 0
                        i_d = next(i for k, i in cols.items() if k.startswith("fecha"))
                        i_g = next(i for k, i in cols.items() if k.startswith("grupo"))
                        i_a = next(i for k, i in cols.items() if k.startswith("alimento"))
                        i_k = cols["cant kg"]
                    continue
                if len(r) <= i_k or r[i_m] is None or _key(r[i_m]) != self.market_key:
                    continue
                kg = r[i_k]
                if not isinstance(kg, (int, float)):
                    continue
                recs.append((r[i_d], _norm(r[i_a]), _norm(r[i_g]).upper(), float(kg)))
        wb.close()
        if not recs:
            return pd.DataFrame(columns=["date", "product", "group", "kg"])
        df = pd.DataFrame(recs, columns=["date", "product", "group", "kg"])
        df["date"] = pd.to_datetime(df["date"], errors="coerce", dayfirst=True).dt.normalize()
        df = df.dropna(subset=["date"])
        return df.groupby(["date", "product", "group"], as_index=False)["kg"].sum()

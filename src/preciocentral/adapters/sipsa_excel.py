"""Version-aware parser for DANE SIPSA weekly wholesale annexes.

Known layouts (see tests/fixtures):
- Format A (2012-2017, .xls): one sheet; "Cuadro N. ... de <category>" titles;
  a product header row followed by one row per market:
  ``market | min | max | mean | trend``.
- Format B (2018-2026, .xlsx): an index sheet plus one sheet per category
  ("1.1", "1.2", ...); every row is ``product | market | min | max | mean | trend``.
  The product cell may be blank on continuation rows.

Rather than hard-coding cell positions, each row is classified by its content
(text cells before the first three numbers), which handles both layouts and
small column shifts between years.
"""
from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import pandas as pd

from preciocentral.domain.models import clean_label, normalize_text, week_start_of

MONTHS = {
    "enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6, "julio": 7,
    "agosto": 8, "septiembre": 9, "setiembre": 9, "octubre": 10, "noviembre": 11, "diciembre": 12,
}
_M = "|".join(MONTHS)
_LABEL = re.compile(
    rf"(\d{{1,2}})\s*(?:de\s+)?({_M})?\s*(?:de(?:l)?\s+(\d{{4}}))?\s+(?:al|a|-)\s+"
    rf"(\d{{1,2}})\s*(?:de\s+)?({_M})\s*(?:de(?:l)?\s+(\d{{4}}))?"
)

CATEGORIES = [
    ("verdura", "Verduras y hortalizas"),
    ("fruta", "Frutas frescas"),
    ("tuberculo", "Tubérculos, raíces y plátanos"),
    ("grano", "Granos y cereales"),
    ("huevo", "Huevos y lácteos"),
    ("carne", "Carnes"),
    ("pescado", "Pescados"),
    ("procesado", "Procesados"),
]
_TITLE = re.compile(r"^\s*(cuadro\s*\d+\.?|\d+\.\d+\.?)\s", re.I)
_SKIP_HEADER = ("producto", "precio", "fuente", "boletin", "mercado", "pesos", "regresar",
                "tendencia", "nota", "cuadro", "sistema de informacion", "n.d")


def parse_week_label(text: str, year: int | None) -> date | None:
    """Parse '14 al 20 de diciembre de 2013' style ranges into the SIPSA week start."""
    m = _LABEL.search(normalize_text(text))
    if not m:
        return None
    sd, sm, sy, ed, em, ey = m.groups()
    end_year = int(ey) if ey else year
    if year is not None and end_year is not None and abs(end_year - year) > 1:
        end_year = year  # garbage digits picked up from surrounding markup
    if end_year is None:
        return None
    em_n = MONTHS[em]
    sm_n = MONTHS[sm] if sm else em_n
    if sy and year is not None and abs(int(sy) - year) > 1:
        sy = None
    start_year = int(sy) if sy else (end_year if sm_n <= em_n else end_year - 1)
    try:
        start = date(start_year, sm_n, int(sd))
    except ValueError:
        return None
    return week_start_of(start)


_ABBR = {"ene": 1, "feb": 2, "mar": 3, "abr": 4, "may": 5, "jun": 6, "jul": 7, "ago": 8,
         "sep": 9, "oct": 10, "nov": 11, "dic": 12}


def week_from_filename(name: str) -> date | None:
    """Fallback: first day+month in the file name, e.g. 'Sem_26dic_31dic_2015.xls',
    'Anexo_Bol_Semanal_nov9_2013.xls', 'Anexo_..._SIPSA_Noviembre_16_2012.xls'."""
    n = normalize_text(name)
    years = re.findall(r"(20\d\d)", n)
    if not years:
        return None
    year = int(years[-1])  # the end year: 'Sem_31dic_2016_6ene_2017' -> 2017
    abbr = "|".join(sorted(set(MONTHS) | set(_ABBR), key=len, reverse=True))
    matches = list(re.finditer(rf"(\d{{1,2}})_?({abbr})()()", n)) +         list(re.finditer(rf"()()({abbr})[a-z]*_?(\d{{1,2}})(?!\d)", n))
    for m in matches:
        day = m.group(1) or m.group(4)
        mon = (m.group(2) or m.group(3))[:3]
        try:
            d = date(year, _ABBR[mon], int(day))
        except ValueError:
            continue
        # a December start in a file named after the following year ("02ne" is a real typo)
        if d.month == 12 and re.search(r"(ene|\dne)", n[m.end():]):
            d = date(year - 1, 12, int(day))
        return week_start_of(d)
    return None


def _category(text: str) -> str | None:
    n = normalize_text(text)
    for key, name in CATEGORIES:
        if key in n:
            return name
    return None


def _num(v):
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return None if pd.isna(v) else float(v)
    s = str(v).strip().replace(".", "").replace(",", "")
    return float(s) if s.isdigit() else None


def _read_sheets(path: Path) -> dict[str, pd.DataFrame]:
    # Some ".xls" files are really xlsx (zip) files: sniff the magic bytes.
    with open(path, "rb") as fh:
        engine = "openpyxl" if fh.read(2) == b"PK" else "xlrd"
    return pd.read_excel(path, sheet_name=None, header=None, engine=engine, dtype=object)


def parse_annex(path: Path, fallback_week: date | None = None) -> pd.DataFrame:
    """Parse one annex into rows: date, product, category, market, min, max, mean."""
    path = Path(path)
    sheets = _read_sheets(path)
    week = None
    for df in sheets.values():
        for row in df.head(15).itertuples(index=False):
            for v in row:
                if isinstance(v, str) and " al " in v:
                    cand = parse_week_label(v, None)
                    if cand and 2010 <= cand.year <= date.today().year + 1:
                        week = week or cand
    date_source = "file" if week else "catalog"
    week = week or fallback_week
    if week is None:
        raise ValueError(f"cannot determine week for {path.name}")

    records = []
    for sheet_name, df in sheets.items():
        category = _category(sheet_name) if not re.match(r"^\d", sheet_name) else None
        product = None
        for row in df.itertuples(index=False):
            cells = list(row)
            nums = [(j, _num(v)) for j, v in enumerate(cells)]
            nums = [(j, x) for j, x in nums if x is not None]
            texts = [(j, clean_label(v)) for j, v in enumerate(cells)
                     if isinstance(v, str) and v.strip() and _num(v) is None]
            if texts and _TITLE.match(texts[0][1]):
                category = _category(texts[0][1]) or category
                continue
            if not texts:
                continue
            first_num = nums[0][0] if nums else None
            leading = [t for j, t in texts if first_num is None or j < first_num]
            if len(nums) < 3 or not leading:
                # Possible product header row (format A): single text in the first column
                if not nums and len(texts) == 1 and texts[0][0] == 0:
                    t = texts[0][1]
                    if not normalize_text(t).startswith(_SKIP_HEADER):
                        product = t
                continue
            vals = [x for j, x in nums if j > texts[0][0]][:3]
            if len(vals) < 3:
                continue
            if len(leading) >= 2:
                product, market = leading[0], leading[1]
            else:
                market = leading[0]
            if product is None:
                continue
            mn, mx, mean = vals
            if not (mn <= mean <= mx) or mn <= 0:
                continue  # malformed row; counted as dropped by row validity checks
            records.append((product, category, market, mn, mx, mean))

    out = pd.DataFrame(records, columns=["product", "category", "market", "min", "max", "mean"])
    out = out.drop_duplicates(["product", "market"], keep="first")
    out.insert(0, "date", pd.Timestamp(week))
    out["source_file"] = path.name
    out["date_source"] = date_source
    out["alt_date"] = pd.Timestamp(fallback_week) if fallback_week else pd.NaT
    return out.reset_index(drop=True)

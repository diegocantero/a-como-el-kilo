"""Discover and download DANE SIPSA weekly wholesale annexes.

Two catalogs exist on dane.gov.co:
- 2012-2023: one static page per year listing direct .xls/.xlsx links.
- 2023-2026: a JS-rendered "documentos historicos" module backed by a POST
  AJAX endpoint (com_ajax / documentos_historicos / filter) returning HTML.

Downloads are sequential with a small delay and stored immutably: an existing
file is never overwritten.
"""
from __future__ import annotations

import html as _html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

BASE = "https://www.dane.gov.co"
OLD_INDEX = (
    BASE + "/index.php/estadisticas-por-tema/agropecuario/"
    "sistema-de-informacion-de-precios-sipsa/mayoristas-boletin-semanal-1"
)
OLD_YEAR_SLUGS = {
    2012: "mayoristas-boletin-semanal-2012-1",
    2013: "boletin-mayorista-semanal-2013-1",
    2014: "boletin-mayorista-semanal-2014-1",
    **{y: f"boletin-mayorista-semanal-{y}" for y in range(2015, 2024)},
}
NEW_INDEX = (
    BASE + "/index.php/component/content/article/"
    "5961-sipsa-precios-mayoristas-resultado-semanal-historicos?Itemid=864&catid=203"
)
AJAX_URL = (
    BASE + "/index.php?option=com_ajax&module=documentos_historicos"
    "&method=filter&format=json&dhv=134"
)
UA = {"User-Agent": "Mozilla/5.0 (preciocentral research pipeline)"}


@dataclass(frozen=True)
class CatalogEntry:
    url: str
    file_name: str
    year: int
    period_code: str | None = None  # ISO week start when the catalog provides it


def _get(url: str, data: bytes | None = None, headers: dict | None = None) -> bytes:
    req = urllib.request.Request(url, data=data, headers={**UA, **(headers or {})})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def list_old_catalog(delay: float = 1.0) -> list[CatalogEntry]:
    out = []
    for year, slug in OLD_YEAR_SLUGS.items():
        html = _get(f"{OLD_INDEX}/{slug}").decode("utf8", "replace")
        out.extend(extract_old_entries(html, year))
        time.sleep(delay)
    return out


def extract_old_entries(html: str, year: int) -> list[CatalogEntry]:
    """Links plus the week label that precedes each link ('14 al 20 de diciembre')."""
    from preciocentral.adapters.sipsa_excel import parse_week_label

    out = []
    for m in re.finditer(r'href="([^"]+\.xlsx?)"', html):
        href = m.group(1)
        url = href if href.startswith("http") else BASE + href
        context = re.sub(r"<[^>]+>", " ", html[max(0, m.start() - 500): m.start()])
        context = _html.unescape(re.sub(r"\s+", " ", context))[-160:]
        week = parse_week_label(context, year)
        out.append(CatalogEntry(url, url.rsplit("/", 1)[-1], year,
                                week.isoformat() if week else None))
    return out


def list_new_catalog(years=(2023, 2024, 2025, 2026), delay: float = 0.5) -> list[CatalogEntry]:
    html = _get(NEW_INDEX).decode("utf8", "replace")
    ctx = re.search(r'data-ajax-context="([^"]*)"', html).group(1)
    out = []
    for year in years:
        page = 1
        while True:
            body = urllib.parse.urlencode(
                dict(module_id=358, source_id=2, context=ctx, year=year,
                     page=page, per_page=10, sort="old")
            ).encode()
            data = json.loads(_get(AJAX_URL, body, {"X-Requested-With": "XMLHttpRequest"}))["data"]
            for href, name, code in re.findall(
                r'href="([^"]+)"[^>]*data-file-name="(anex[^"]+)"[^>]*data-period-code="([^"]+)"',
                data["html"],
            ):
                out.append(CatalogEntry(BASE + href, name, year, code))
            if page >= data["pages"]:
                break
            page += 1
            time.sleep(delay)
    return out


_ABBR = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]


def candidate_names(week_start) -> list[str]:
    """File names DANE has used for recent annexes, e.g.
    anex-SIPSASemanal-28nov04dic-2026.xlsx, anex-SIPSASemanal-7nov13nov-2026.xlsx."""
    from datetime import timedelta

    end = week_start + timedelta(days=6)
    a, b = _ABBR[week_start.month - 1], _ABBR[end.month - 1]
    names = []
    for fmt in ("{:02d}", "{:d}"):
        for sep in ("", "-"):
            names.append(f"anex-SIPSASemanal-{fmt.format(week_start.day)}{a}{sep}"
                         f"{end.day:02d}{b}-{end.year}.xlsx")
    return list(dict.fromkeys(names))


def probe_recent(entries: list[CatalogEntry], today=None, delay: float = 2.0) -> list[CatalogEntry]:
    """The historical module lags the 'current' bulletin by a few weeks: probe
    the predictable URLs of weeks after the last catalogued one."""
    from datetime import date, timedelta

    today = today or date.today()
    codes = [date.fromisoformat(e.period_code) for e in entries if e.period_code]
    codes = [c for c in codes if c <= today]  # scraped labels can contain garbage years
    week = max(codes) + timedelta(days=7)
    found = []
    while week + timedelta(days=6) < today:
        for name in candidate_names(week):
            url = f"{BASE}/files/operaciones/SIPSA/{name}"
            try:
                req = urllib.request.Request(url, method="HEAD", headers=UA)
                with urllib.request.urlopen(req, timeout=60) as r:
                    if r.status == 200:
                        found.append(CatalogEntry(url, name, week.year, week.isoformat()))
                        break
            except urllib.error.HTTPError:
                pass
            time.sleep(delay)
        week += timedelta(days=7)
    return found


def build_catalog(path: Path) -> list[CatalogEntry]:
    entries = list_old_catalog() + list_new_catalog()
    entries += probe_recent(entries)
    seen, uniq = set(), []
    for e in entries:
        if e.file_name.lower() in seen:
            continue
        seen.add(e.file_name.lower())
        uniq.append(e)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(e) for e in uniq], indent=1), encoding="utf8")
    return uniq


def download_all(catalog: list[CatalogEntry], raw_dir: Path, delay: float = 2.0) -> dict:
    raw_dir.mkdir(parents=True, exist_ok=True)
    stats = {"downloaded": 0, "skipped": 0, "failed": []}
    for e in catalog:
        target = raw_dir / e.file_name
        if target.exists() and target.stat().st_size > 0:
            stats["skipped"] += 1
            continue
        try:
            content = _get_with_backoff(e.url)
            if content[:2] not in (b"PK", b"\xd0\xcf"):  # xlsx zip / legacy OLE xls
                raise ValueError("not a spreadsheet")
            target.write_bytes(content)
            stats["downloaded"] += 1
        except Exception as exc:  # keep going, report at the end
            stats["failed"].append((e.file_name, str(exc)))
        time.sleep(delay)
    return stats


def _get_with_backoff(url: str, tries: int = 6) -> bytes:
    """Retry politely on HTTP 429/5xx with exponential backoff."""
    wait = 15.0
    for attempt in range(tries):
        try:
            return _get(url)
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
            time.sleep(wait)
            wait *= 2
    raise RuntimeError("unreachable")


def load_catalog(path: Path) -> list[CatalogEntry]:
    return [CatalogEntry(**d) for d in json.loads(path.read_text(encoding="utf8"))]

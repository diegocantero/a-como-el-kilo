"""Use case: raw SIPSA annexes -> data/processed/prices.parquet (target market only)."""
from __future__ import annotations

import csv
import logging
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd

from preciocentral.adapters.sipsa_catalog import load_catalog
from preciocentral.adapters.sipsa_excel import parse_annex, week_from_filename
from preciocentral.domain.models import TARGET_MARKET, is_target_market, normalize_text

log = logging.getLogger(__name__)
COLUMNS = ["date", "product", "category", "market", "min", "max", "mean"]


def _parse_one(args):
    path, fallback = args
    try:
        df = parse_annex(Path(path), fallback_week=fallback)
        df = df[df["market"].map(is_target_market)].copy()
        df["market"] = TARGET_MARKET
        return df, None
    except Exception as exc:  # reported, never silently ignored
        return None, (Path(path).name, repr(exc))


def choose_fallback_week(from_name: date | None, from_catalog: date | None) -> date | None:
    """Catalog labels are scraped from loose HTML and can belong to a neighbouring
    link; file names are unambiguous for ranges but single dates may be the week
    end. Trust the catalog only when it agrees with the file name within a week."""
    if from_name and from_catalog:
        return from_catalog if abs((from_name - from_catalog).days) <= 7 else from_name
    return from_name or from_catalog


def resolve_week_collisions(frames: list[pd.DataFrame]):
    """Each week holds one file. In-file dates win; a catalog-dated file that
    collides is moved to an empty neighbouring week, or dropped if identical
    to the file already there. Returns (concatenated frame, log of moves)."""
    by_week: dict[pd.Timestamp, pd.DataFrame] = {}
    moves = []
    ordered = sorted(frames, key=lambda f: (f["date"].iloc[0], f["date_source"].iloc[0] != "file"))
    pending = []
    for f in ordered:
        w = f["date"].iloc[0]
        if w not in by_week:
            by_week[w] = f
        else:
            pending.append(f)
    for f in pending:
        w = f["date"].iloc[0]
        here = by_week[w]
        a = here.set_index(["product"])["mean"].sort_index()
        b = f.set_index(["product"])["mean"].sort_index()
        if a.equals(b):
            moves.append((f["source_file"].iloc[0], str(w.date()), "identical duplicate dropped"))
            continue
        # In-file titles are sometimes stale copies: use the file-name/catalog week if free.
        placed = False
        for g, other in ((f, None), (here, f)):
            alt = g["alt_date"].iloc[0] if "alt_date" in g else pd.NaT
            if pd.notna(alt) and alt != w and alt not in by_week:
                moved = g.copy()
                moved["date"] = alt
                by_week[alt] = moved
                if other is not None:
                    by_week[w] = other
                moves.append((g["source_file"].iloc[0], str(w.date()), f"moved to alt week {alt.date()}"))
                placed = True
                break
        if placed:
            continue
        for delta in (7, -7):
            nw = w + pd.Timedelta(days=delta)
            if nw not in by_week:
                g = f.copy()
                g["date"] = nw
                by_week[nw] = g
                moves.append((f["source_file"].iloc[0], str(w.date()), f"moved to {nw.date()}"))
                break
        else:
            moves.append((f["source_file"].iloc[0], str(w.date()), "dropped: no free slot"))
    out = pd.concat(by_week.values(), ignore_index=True) if by_week else pd.DataFrame()
    return out, moves


def load_aliases(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open(encoding="utf8") as fh:
        return {normalize_text(r["raw"]): r["canonical"] for r in csv.DictReader(fh)}


def canonical_products(df: pd.DataFrame, aliases: dict[str, str]) -> pd.DataFrame:
    """Merge spelling variants: manual alias table first, then accent/case-insensitive
    key, displayed with the most recent label."""
    df = df.copy()
    key = df["product"].map(normalize_text).map(lambda k: normalize_text(aliases.get(k, k)))
    latest = df.assign(_k=key).sort_values("date").groupby("_k")["product"].last()
    for k, v in aliases.items():
        latest[normalize_text(v)] = v
    df["product"] = key.map(latest)
    return df


def ingest(raw_dir: Path, catalog_path: Path, out_path: Path, aliases_path: Path,
           workers: int = 6) -> dict:
    catalog = {e.file_name.lower(): e for e in load_catalog(catalog_path)}
    jobs = []
    for p in sorted(raw_dir.iterdir()):
        if p.suffix.lower() not in (".xls", ".xlsx"):
            continue
        e = catalog.get(p.name.lower())
        fb = choose_fallback_week(week_from_filename(p.name),
                                  date.fromisoformat(e.period_code) if e and e.period_code else None)
        jobs.append((str(p), fb))
    frames, failures = [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for df, err in ex.map(_parse_one, jobs, chunksize=4):
            if err:
                failures.append(err)
            elif df is not None and len(df):
                frames.append(df)
            elif df is not None:
                failures.append(("<empty>", "no target-market rows"))
    prices, moves = resolve_week_collisions(frames)
    prices = canonical_products(prices, load_aliases(aliases_path))
    prices = (prices.sort_values(["product", "date"])
              .drop_duplicates(["date", "product"], keep="first"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prices[COLUMNS + ["source_file"]].to_parquet(out_path, index=False)
    return {"files": len(jobs), "parsed": len(frames), "failures": failures, "moves": moves,
            "rows": len(prices), "products": prices["product"].nunique(),
            "start": str(prices["date"].min().date()), "end": str(prices["date"].max().date())}

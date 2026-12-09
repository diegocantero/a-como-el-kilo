"""Command line entry point.

    python -m preciocentral.interfaces.cli <command>

Commands: download, ingest, eda, external, supply, backtest, forecast, log, site, all

`forecast` also appends the selected forecasts to data/forecast_log.csv (first forecast per week is kept).
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from preciocentral.application import pipeline as pl

ROOT = Path(__file__).resolve().parents[3]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="preciocentral")
    ap.add_argument("command", choices=["download", "ingest", "eda", "external", "supply", "backtest", "forecast", "log", "site", "all"])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--no-chronos", action="store_true", help="skip the Chronos-Bolt model")
    ap.add_argument("--refresh-catalog", action="store_true")
    ap.add_argument("--origins", type=int, default=40)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    paths = pl.Paths(a.root)
    cmds = ["download", "ingest", "eda", "external", "supply", "backtest", "forecast", "site"] if a.command == "all" else [a.command]
    for c in cmds:
        logging.info("== %s", c)
        if c == "download":
            from preciocentral.adapters import sipsa_catalog as sc
            cat_path = paths.raw / "sipsa_catalog.json"
            cat = sc.build_catalog(cat_path) if a.refresh_catalog or not cat_path.exists() else sc.load_catalog(cat_path)
            res = sc.download_all(cat, paths.raw / "sipsa")
        elif c == "ingest":
            from preciocentral.application.ingest import ingest
            res = ingest(paths.raw / "sipsa", paths.raw / "sipsa_catalog.json", paths.prices,
                         a.root / "data" / "product_aliases.csv")
            (paths.reports).mkdir(exist_ok=True)
            (paths.reports / "ingest_log.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf8")
            res = {k: (v if not isinstance(v, list) else f"{len(v)} items") for k, v in res.items()}
        elif c == "eda":
            res = pl.run_eda(paths)
            (paths.reports / "eda_summary.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf8")
            res = {k: (v if not isinstance(v, list) or k == "mvp" else f"{len(v)} items") for k, v in res.items()}
        elif c == "external":
            ex = pl.build_external(paths)
            res = {"weeks": len(ex), "columns": list(ex.columns)}
        elif c == "supply":
            res = pl.build_supply(paths)
        elif c == "backtest":
            res = pl.run_backtest_use_case(paths, n_origins=a.origins, with_chronos=not a.no_chronos)
        elif c == "forecast":
            fc = pl.run_forecast_use_case(paths, with_chronos=not a.no_chronos)
            from preciocentral.application.forecast_log import append_forecasts
            log = append_forecasts(a.root / "data" / "forecast_log.csv", fc)
            res = {"rows": len(fc), "origin": str(fc["origin"].max().date()), "log_rows": len(log)}
        elif c == "log":
            import pandas as pd
            from preciocentral.application.forecast_log import append_forecasts
            log = append_forecasts(a.root / "data" / "forecast_log.csv", pd.read_parquet(paths.processed / "forecasts.parquet"))
            res = {"log_rows": len(log), "origins": log["origin"].nunique()}
        elif c == "site":
            import pandas as pd
            from preciocentral.interfaces.static_site import build_site
            drv_f = paths.processed / "drivers.parquet"
            out = build_site(a.root / "site", pd.read_parquet(paths.processed / "forecasts.parquet"),
                             pd.read_parquet(paths.prices),
                             pd.read_parquet(drv_f) if drv_f.exists() else pd.DataFrame(),
                             a.root / "data" / "forecast_log.csv")
            res = {"site": str(out)}
        logging.info("%s -> %s", c, json.dumps(res, default=str, ensure_ascii=False)[:2000])


if __name__ == "__main__":
    main()

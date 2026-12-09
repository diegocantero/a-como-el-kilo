"""Static site for GitHub Pages: one HTML page plus CSV files, no server needed.

All wording and advice is computed here in Python (same rules as the Gradio dashboard),
so the page only renders it.

Run:  python -m preciocentral.interfaces.cli site   -> writes site/
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from preciocentral.adapters.explainers import drivers_text_es
from preciocentral.application.advice import advise
from preciocentral.application.forecast_log import score

TEMPLATE = Path(__file__).with_name("site_template.html")


def _why(drv: pd.DataFrame, product: str) -> str:
    d = drv[drv["product"] == product] if len(drv) else drv
    if not len(d):
        return ""
    d = d.reindex(d["shap"].abs().sort_values(ascending=False).index).head(3)
    return drivers_text_es([(r.feature, r.shap, r.value) for r in d.itertuples()])


def forecasts_table(fc: pd.DataFrame, drv: pd.DataFrame) -> pd.DataFrame:
    f = fc[fc["selected"]].copy()
    rows = []
    for product, g in f.groupby("product"):
        h4 = g[g["horizon"] == 4].iloc[0]
        a = advise(h4["latest_price"], h4["p10"], h4["p50"], h4["p90"])
        why = _why(drv, product)
        for r in g.sort_values("horizon").itertuples():
            rows.append({
                "product": product, "horizon": r.horizon, "target_date": r.target_date.date().isoformat(),
                "latest_price": round(r.latest_price), "p10": round(r.p10), "p50": round(r.p50),
                "p90": round(r.p90), "model": r.model, "action": a.action, "label": a.label,
                "change4": a.change_pct, "uncertain": a.uncertain, "summary": a.summary,
                "buyer": a.buyer, "seller": a.seller, "why": why,
            })
    return pd.DataFrame(rows)


def build_site(out: Path, fc: pd.DataFrame, prices: pd.DataFrame, drv: pd.DataFrame,
               log_path: Path) -> Path:
    out = Path(out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    products = fc.loc[fc["selected"], "product"].unique()

    forecasts_table(fc, drv).to_csv(out / "data" / "forecasts.csv", index=False)

    h = prices[prices["product"].isin(products)].sort_values("date")
    h = h.groupby("product", group_keys=False).tail(104)
    h[["product", "date", "min", "max", "mean"]].round(0).to_csv(
        out / "data" / "history.csv", index=False, date_format="%Y-%m-%d")

    if Path(log_path).exists():
        log = score(pd.read_csv(log_path, parse_dates=["origin", "target_date"]), prices)
        log = log[["origin", "target_date", "product", "horizon", "p10", "p50", "p90", "actual",
                   "error_pct", "in_range"]].round({"p10": 0, "p50": 0, "p90": 0})
    else:
        log = pd.DataFrame(columns=["origin", "target_date", "product", "horizon", "p10", "p50", "p90",
                                    "actual", "error_pct", "in_range"])
    log.to_csv(out / "data" / "log.csv", index=False, date_format="%Y-%m-%d")

    shutil.copyfile(TEMPLATE, out / "index.html")
    (out / ".nojekyll").write_text("", encoding="utf8")
    return out

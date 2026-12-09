"""Use cases wiring adapters together. File paths are the only shared state."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from preciocentral.application.backtest import (heldout_selection, rolling_origins, run_backtest,
                                                select_models, split_origins, summarize)
from preciocentral.domain.models import HORIZONS

log = logging.getLogger("preciocentral")


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def raw(self): return self.root / "data" / "raw"
    @property
    def processed(self): return self.root / "data" / "processed"
    @property
    def reports(self): return self.root / "reports"
    @property
    def docs(self): return self.root / "docs"
    @property
    def prices(self): return self.processed / "prices.parquet"
    @property
    def exog(self): return self.processed / "exog_weekly.parquet"
    @property
    def mvp(self): return self.processed / "mvp_products.json"
    @property
    def forecasts(self): return self.processed / "forecasts.parquet"
    @property
    def drivers(self): return self.processed / "drivers.parquet"
    @property
    def supply(self): return self.processed / "supply_daily.parquet"
    @property
    def supply_aliases(self): return self.root / "data" / "supply_aliases.csv"


# ---------- EDA / product selection ----------

def coverage_table(prices: pd.DataFrame) -> pd.DataFrame:
    end = prices["date"].max()
    rows = []
    for (p, cat), g in prices.groupby(["product", "category"]):
        d = g["date"].sort_values()
        span = int((d.iloc[-1] - d.iloc[0]).days / 7) + 1
        gaps = d.diff().dt.days.div(7).fillna(1) - 1
        recent = d[d >= end - pd.Timedelta(weeks=260)]
        r_gaps = recent.diff().dt.days.div(7).fillna(1) - 1
        lr = np.log(g.sort_values("date")["mean"]).diff()
        rows.append(dict(product=p, category=cat, first=d.iloc[0].date(), last=d.iloc[-1].date(),
                         weeks=len(d), span_weeks=span, coverage=len(d) / span,
                         max_gap_weeks=int(gaps.max()), weeks_last5y=len(recent),
                         max_gap_last5y=int(r_gaps.max()) if len(recent) else None,
                         weekly_vol=float(lr.std())))
    return pd.DataFrame(rows).sort_values("weeks", ascending=False)


def choose_mvp(cov: pd.DataFrame, prices: pd.DataFrame, n: int = 20) -> list[str]:
    end = prices["date"].max()
    ok = cov[(pd.to_datetime(cov["last"]) >= end - pd.Timedelta(weeks=4))
             & (cov["weeks_last5y"] >= 240) & (cov["max_gap_last5y"] <= 4)
             & (cov["weekly_vol"] < cov["weekly_vol"].quantile(0.9))]
    return ok.sort_values(["weeks", "coverage"], ascending=False)["product"].head(n).tolist()


def run_eda(paths: Paths) -> dict:
    prices = pd.read_parquet(paths.prices)
    cov = coverage_table(prices)
    paths.reports.mkdir(exist_ok=True)
    cov.to_csv(paths.reports / "coverage.csv", index=False)
    mvp = choose_mvp(cov, prices)
    paths.mvp.write_text(json.dumps(mvp, ensure_ascii=False, indent=1), encoding="utf8")
    weeks = pd.DatetimeIndex(sorted(prices["date"].unique()))
    full = pd.date_range(weeks.min(), weeks.max(), freq="7D")
    missing = full.difference(weeks)
    return dict(rows=len(prices), products=prices["product"].nunique(), start=str(weeks.min().date()),
                end=str(weeks.max().date()), weeks=len(weeks), expected_weeks=len(full),
                missing_weeks=[str(d.date()) for d in missing], mvp=mvp,
                non_saturday=int((weeks.weekday != 5).sum()))


# ---------- external features ----------

def build_external(paths: Paths) -> pd.DataFrame:
    from preciocentral.adapters import noaa_oni, open_meteo, trm

    prices = pd.read_parquet(paths.prices)
    start = (prices["date"].min() - pd.Timedelta(weeks=12)).strftime("%Y-%m-%d")
    end = (pd.Timestamp.today() - pd.Timedelta(days=6)).strftime("%Y-%m-%d")
    ext = paths.raw / "external"
    parts = []
    try:
        parts.append(open_meteo.weekly_weather(start, end, ext))
    except Exception as exc:
        log.warning("weather unavailable: %s", exc)
    weeks = pd.date_range(pd.Timestamp(start) - pd.Timedelta(days=(pd.Timestamp(start).weekday() - 5) % 7),
                          end, freq="7D")
    try:
        oni = noaa_oni.parse_oni_ascii(noaa_oni.fetch(ext / "oni.ascii.txt"))
        parts.append(noaa_oni.oni_available_weekly(oni, weeks))
    except Exception as exc:
        log.warning("ONI unavailable: %s", exc)
    try:
        parts.append(trm.weekly_trm(trm.fetch(ext / "trm.csv")))
    except Exception as exc:
        log.warning("TRM unavailable: %s", exc)
    exog = pd.concat([p.reindex(weeks) for p in parts], axis=1)
    exog.index.name = "week"
    exog.to_parquet(paths.exog)
    return exog


# ---------- supply (SIPSA_A microdata) ----------

def _read_supply_file(path: str) -> pd.DataFrame:
    from preciocentral.adapters.sipsa_supply import SipsaSupplyMicrodata
    return SipsaSupplyMicrodata().read(Path(path)).assign(source=Path(path).name)


def build_supply(paths: Paths, workers: int = 4) -> dict:
    """Parse every microdata workbook in data/raw/supply (read-only) into one daily parquet."""
    from concurrent.futures import ProcessPoolExecutor

    files = sorted(str(f) for f in (paths.raw / "supply").glob("*icrodato*abastecimiento-*.xlsx"))
    if not files:
        raise FileNotFoundError("no SIPSA supply microdata in data/raw/supply")
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(_read_supply_file, files))
    daily = pd.concat(parts, ignore_index=True)
    daily = daily.groupby(["date", "product", "group"], as_index=False)["kg"].sum()
    daily.to_parquet(paths.supply, index=False)
    return dict(files=len(files), rows=len(daily), products=daily["product"].nunique(),
                start=str(daily["date"].min().date()), end=str(daily["date"].max().date()))


def load_supply_panel(paths: Paths, weeks) -> dict | None:
    from preciocentral.application.supply import fortnight_totals, supply_panel

    if not paths.supply.exists():
        return None
    al = pd.read_csv(paths.supply_aliases, encoding="utf8")
    f = fortnight_totals(pd.read_parquet(paths.supply))
    return supply_panel(f, dict(zip(al["product"], al["supply_product"])), weeks)


# ---------- modelling ----------

def load_panel(paths: Paths, products: list[str] | None = None) -> dict:
    prices = pd.read_parquet(paths.prices)
    products = products or json.loads(paths.mvp.read_text(encoding="utf8"))
    return {p: prices.loc[prices["product"] == p, ["date", "mean", "min", "max"]].sort_values("date")
            .reset_index(drop=True) for p in products}


def _models(paths: Paths, panel: dict, with_chronos: bool = True):
    from preciocentral.adapters.calendar_co import ColombianCalendar
    from preciocentral.adapters.models import LightGBMQuantile, Naive, Sarimax, SeasonalNaive

    exog = pd.read_parquet(paths.exog) if paths.exog.exists() else None
    dates = pd.concat([d["date"] for d in panel.values()])
    weeks = pd.date_range(dates.min(), dates.max() + pd.Timedelta(weeks=60), freq="7D")
    calendar = ColombianCalendar().weekly(weeks)
    models = [Naive(), SeasonalNaive(), Sarimax(), LightGBMQuantile(exog=exog, calendar=calendar)]
    notes = []
    supply = load_supply_panel(paths, weeks)
    if supply:
        models.append(LightGBMQuantile(exog=exog, calendar=calendar, supply=supply, name="lightgbm_supply"))
    else:
        notes.append("Supply features skipped: data/processed/supply_daily.parquet missing")
    if with_chronos:
        try:
            from preciocentral.adapters.models import ChronosBolt
            models.append(ChronosBolt())
        except Exception as exc:
            notes.append(f"Chronos skipped: {exc!r}")
            log.warning(notes[-1])
    return models, notes


def run_backtest_use_case(paths: Paths, n_origins: int = 40, step: int = 4, with_chronos: bool = True,
                          n_test: int | None = None) -> dict:
    panel = load_panel(paths)
    models, notes = _models(paths, panel, with_chronos)
    dates = sorted(set().union(*[set(d["date"]) for d in panel.values()]))
    origins = rolling_origins(dates, n_origins=n_origins, step=step, max_horizon=max(HORIZONS), min_train=156)
    bt = run_backtest(panel, models, origins, HORIZONS, log=log.info)
    paths.reports.mkdir(exist_ok=True)
    bt.to_parquet(paths.reports / "backtest_raw.parquet", index=False)
    sel_o, test_o = split_origins(origins, n_test or len(origins) // 2)
    summ_all = summarize(bt)
    summ_all.to_csv(paths.reports / "backtest_results_all_origins.csv", index=False)
    summ = summarize(bt[bt["origin"].isin(test_o)])
    summ.to_csv(paths.reports / "backtest_results.csv", index=False)  # held-out window only
    sel = heldout_selection(bt, sel_o, test_o)
    sel.to_csv(paths.reports / "model_selection.csv")
    sup = supply_comparison(summ)
    if sup is not None:
        sup.to_csv(paths.reports / "supply_ablation.csv", index=False)
    write_results_md(paths, summ, sel, sel_o, test_o, notes, sup)
    return dict(selection=[str(sel_o[0].date()), str(sel_o[-1].date())],
                test=[str(test_o[0].date()), str(test_o[-1].date())], n_origins=len(origins),
                models=[m.name for m in models], notes=notes)


def supply_comparison(summ: pd.DataFrame) -> pd.DataFrame | None:
    """Held-out LightGBM with vs without supply: per product MAPE at h=1, h=4 and coverage."""
    m = summ[summ["model"].isin(["lightgbm", "lightgbm_supply"]) & summ["horizon"].isin([1, 4])]
    if m["model"].nunique() < 2:
        return None
    w = m.pivot_table(index="product", columns=["model", "horizon"], values=["mape", "coverage_p10_p90"])
    out = pd.DataFrame({
        "mape_h1_without": w[("mape", "lightgbm", 1)], "mape_h1_with": w[("mape", "lightgbm_supply", 1)],
        "mape_h4_without": w[("mape", "lightgbm", 4)], "mape_h4_with": w[("mape", "lightgbm_supply", 4)],
        "coverage_h1_without": w[("coverage_p10_p90", "lightgbm", 1)],
        "coverage_h1_with": w[("coverage_p10_p90", "lightgbm_supply", 1)],
        "coverage_h4_without": w[("coverage_p10_p90", "lightgbm", 4)],
        "coverage_h4_with": w[("coverage_p10_p90", "lightgbm_supply", 4)],
    }).reset_index()
    mean = out.drop(columns="product").mean().to_frame().T.assign(product="MEAN")
    return pd.concat([out, mean], ignore_index=True)


def write_results_md(paths: Paths, summ: pd.DataFrame, sel: pd.DataFrame, sel_o, test_o, notes,
                     sup: pd.DataFrame | None = None) -> None:
    by_model = (summ.groupby(["model", "horizon"])
                .agg(mae=("mae", "mean"), mape=("mape", "mean"), coverage=("coverage_p10_p90", "mean"))
                .reset_index())
    piv = by_model.pivot(index="model", columns="horizon", values="mape").round(1)
    cov = by_model.pivot(index="model", columns="horizon", values="coverage").round(2)
    wins = sel["model"].value_counts()
    beats = int((sel["improvement_pct"] > 0).sum())
    lines = [
        "# Backtest results", "",
        f"Rolling-origin backtest, origins every 4 weeks, horizons 1-4 weeks. Origins are split in two:",
        f"- **Selection window**: {len(sel_o)} origins, {sel_o[0].date()} to {sel_o[-1].date()}. "
        "Used only to choose the model per product.",
        f"- **Held-out test window**: {len(test_o)} origins, {test_o[0].date()} to {test_o[-1].date()}. "
        "Every number below is from this window, which played no part in model selection.", "",
        "Metrics are on the sample common to all models. Generated by "
        "`python -m preciocentral.interfaces.cli backtest`. Raw numbers: `reports/backtest_results.csv` "
        "(held-out), `reports/backtest_results_all_origins.csv`, `reports/model_selection.csv`, "
        "`reports/supply_ablation.csv`.", "",
        "## Held-out mean MAPE (%) across MVP products, by model and horizon", "",
        piv.to_markdown(), "",
        "## Held-out P10-P90 interval coverage (target 0.80)", "",
        cov.to_markdown(), "",
    ]
    if sup is not None:
        lines += [
            "## Does supply help? LightGBM with vs without SIPSA supply (held-out)", "",
            "`lightgbm_supply` = the same LightGBM plus supply features (tonnes entering the Central "
            "Mayorista for the product, its change vs the previous fortnight and vs the same fortnight a "
            "year earlier, and the market total changes), each usable only 28 days after its fortnight ends.",
            "",
            sup.round(2).to_markdown(index=False), "",
        ]
    lines += [
        "## Model chosen per product on the selection window, scored on the held-out window", "",
        f"Models chosen: {', '.join(f'{k} ({v})' for k, v in wins.items())}. "
        f"On the held-out window the chosen model beats the baseline chosen the same way on {beats} of "
        f"{len(sel)} products; mean held-out MAPE of the chosen models: {sel['mape'].mean():.2f}%.", "",
        sel.round(2).reset_index().to_markdown(index=False), "",
        "MAE is in COP/kg, mean over horizons 1-4. `selection_mae` is the MAE on the selection window "
        "(what the choice was based on); `mae`, `mape`, `coverage` and `baseline_mae` are held-out. "
        "`improvement_pct` is the held-out MAE reduction vs the baseline (negative = worse).", "",
        "## Caveats", "",
        "- Each window is about 18 months; gains of a few percent over naive are within noise.",
        "- Seasonal naive is far worse than naive at 1-4 weeks: weekly prices are dominated by recent level.",
        "- Intervals are uncalibrated model outputs; coverage per product ranges widely around 0.80.", "",
    ]
    if notes:
        lines += ["## Notes", ""] + [f"- {n}" for n in notes] + [""]
    (paths.docs / "results.md").write_text("\n".join(lines), encoding="utf8")


def run_forecast_use_case(paths: Paths, with_chronos: bool = True) -> pd.DataFrame:
    from preciocentral.adapters.explainers import TemplateExplainer, top_drivers

    panel = load_panel(paths)
    models, _ = _models(paths, panel, with_chronos)
    sel_path = paths.reports / "model_selection.csv"
    sel = pd.read_csv(sel_path).set_index("product") if sel_path.exists() else None
    origin = max(d["date"].max() for d in panel.values())
    from preciocentral.adapters.models import truncate_panel
    sub = truncate_panel(panel, origin)
    fcs, lgbm = [], None
    for m in models:
        fc = m.forecast(sub, origin, list(HORIZONS))
        fc["model"] = m.name
        fcs.append(fc)
        if m.name == "lightgbm_supply" or (m.name == "lightgbm" and lgbm is None):
            lgbm = m
    allfc = pd.concat(fcs, ignore_index=True)
    allfc["origin"] = origin
    allfc["target_date"] = origin + pd.to_timedelta(allfc["horizon"] * 7, unit="D")
    chosen = (sel["model"] if sel is not None else pd.Series(dtype=str)).to_dict()
    allfc["selected"] = [chosen.get(p, "lightgbm") == m for p, m in zip(allfc["product"], allfc["model"])]
    latest = {p: d.set_index("date")["mean"].iloc[-1] for p, d in sub.items()}
    allfc["latest_price"] = allfc["product"].map(latest)

    shap = lgbm.last_shap if lgbm is not None else None
    expl = TemplateExplainer()
    texts, drv_rows = {}, []
    for p in sub:
        f1 = allfc[(allfc["product"] == p) & allfc["selected"] & (allfc["horizon"] == 1)]
        if f1.empty:
            continue
        r, last = f1.iloc[0], latest[p]
        drivers = []
        if shap is not None:
            s = shap[(shap["product"] == p) & (shap["horizon"] == 1)]
            drivers = top_drivers(s, k=3)
            for f, v, x in top_drivers(s, k=8):
                drv_rows.append(dict(product=p, feature=f, shap=v, value=x))
        text = expl.explain(p, r["p50"] / last - 1, (r["p10"] / last - 1, r["p90"] / last - 1), drivers)
        if r["model"] != lgbm.name:
            text += f" (Forecast from the {r['model']} model; drivers are from the {lgbm.name} model.)"
        texts[p] = text
    allfc["explanation"] = allfc["product"].map(texts)
    allfc.to_parquet(paths.forecasts, index=False)
    pd.DataFrame(drv_rows).to_parquet(paths.drivers, index=False)
    return allfc

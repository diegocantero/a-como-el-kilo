# ¿A cómo el kilo?

Wholesale price forecasts for Medellín's Central Mayorista (formerly *PrecioCentral Medellín*).

Weekly wholesale price forecasts for the **Central Mayorista de Antioquia**, 1 to 4 weeks ahead.
Each forecast comes with a P10–P50–P90 range and a short explanation of what is driving it.
The data is DANE SIPSA, 2012 to present. The project plan is in [PLAN.md](PLAN.md), the data notes
in [docs/eda.md](docs/eda.md), and the backtest numbers in [docs/results.md](docs/results.md).

> **Educational project.** Personal learning project, not affiliated with DANE or the Central
> Mayorista de Antioquia. Forecasts are model estimates and can be wrong; they are not financial
> or purchasing advice.

**Live site (Spanish):** https://diegocantero.github.io/a-como-el-kilo/

## Quick start (Windows, Git Bash)

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
# optional: Chronos-Bolt (CPU torch, about 200 MB)
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install chronos-forecasting

.venv/Scripts/python -m pytest                              # test suite
.venv/Scripts/python -m preciocentral.interfaces.cli all    # full pipeline
.venv/Scripts/python -m preciocentral.interfaces.dashboard  # dashboard at http://127.0.0.1:7860
```

To use another port, set the `PORT` environment variable, for example
`PORT=7861 .venv/Scripts/python -m preciocentral.interfaces.dashboard`.
The dashboard only reads files. Run the pipeline first.

## Pipeline commands

`python -m preciocentral.interfaces.cli <command> [--no-chronos] [--refresh-catalog] [--origins N]`

| Command | What it does | Output |
|---|---|---|
| `download` | Builds the annex catalog from dane.gov.co (the 2012–2023 yearly pages, the AJAX historical module, and probes for the latest weeks), then downloads sequentially with a polite delay and backoff on HTTP 429. Files already present are never overwritten | `data/raw/sipsa/`, `data/raw/sipsa_catalog.json` |
| `ingest` | Version-aware parsing of every annex. Keeps Central Mayorista rows, resolves week dating and normalizes product names | `data/processed/prices.parquet`, `reports/ingest_log.json` |
| `eda` | Coverage per product and selection of the MVP products | `reports/coverage.csv`, `data/processed/mvp_products.json` |
| `external` | Weather (Open-Meteo), ONI (NOAA) and TRM, aligned to SIPSA weeks | `data/processed/exog_weekly.parquet` |
| `supply` | Parse SIPSA_A supply microdata (`data/raw/supply/`) for the Central Mayorista | `data/processed/supply_daily.parquet` |
| `backtest` | Rolling-origin backtest of every model (40 origins, every 4 weeks, horizons 1–4): first half selects the model, second half is held out for reporting | `reports/backtest_results.csv` (held-out), `reports/model_selection.csv`, `reports/supply_ablation.csv`, `docs/results.md` |
| `forecast` | Forecasts from the latest week with every model. Marks the model selected per product and adds SHAP drivers and an explanation text. Also appends the selected forecasts to the forecast log | `data/processed/forecasts.parquet`, `data/processed/drivers.parquet`, `data/forecast_log.csv` |
| `log` | Appends the current forecasts to the log without re-forecasting. The first forecast per (week, product, horizon) is kept and never rewritten, so it can be scored honestly against the real price later | `data/forecast_log.csv` |
| `site` | Builds the static site for GitHub Pages: one HTML page plus CSVs, with plain-language advice and the forecast-vs-actual history | `site/` |
| `all` | Runs every step in order | |

`data/raw/` (about 1.5 GB) is not in the repository. Run `download` to rebuild it. The processed
files in `data/processed/` are committed, so the dashboard and the site work right after cloning.

To publish an update: run the pipeline, then commit `site/` and `data/forecast_log.csv`. Pushing to
`main` redeploys GitHub Pages (`.github/workflows/pages.yml`).

`--refresh-catalog` rebuilds the catalog. Without it, `download` reuses the saved catalog.

## Architecture (hexagonal)

```
src/preciocentral/
  domain/        models.py: PriceObservation, Forecast, text and week helpers (pure)
  ports/         PriceSource, WeatherSource, ClimateIndexSource, CalendarSource, ForecastModel, Explainer
  application/   ingest, features (leak-free design matrix), backtest (splits and metrics), pipeline (use cases)
  adapters/      sipsa_catalog, sipsa_excel, open_meteo, noaa_oni, trm, calendar_co,
                 models (naive, seasonal naive, SARIMAX, LightGBM quantile, Chronos-Bolt), explainers
  interfaces/    cli.py, dashboard.py (Gradio)
tests/           unit tests; fixtures are real SIPSA annexes (2012, 2015, 2018, 2026)
```

## Models

- **naive**: last week's price. The range comes from empirical h-week log returns over the last 3 years.
- **seasonal_naive**: the price in the same week last year.
- **sarimax**: SARIMAX(1,1,1) on log price, with annual Fourier terms. Last 5 years, refitted at every origin.
- **lightgbm**: one model across all products, trained per horizon and per quantile (P10/P50/P90)
  on the log return. Features are price lags, rolling deviations, volatility, the min–max spread,
  lagged weather, ONI, TRM and calendar effects of the target week. SHAP values come from
  LightGBM's TreeSHAP (`pred_contrib`).
- **chronos_bolt_small**: `amazon/chronos-bolt-small`, zero-shot on CPU.

For each product, the selected model is the one with the lowest mean MAE over horizons 1–4 on the earlier *selection* window of backtest origins; reported errors come from the later *held-out* window.
Baselines are selected when they win, and [docs/results.md](docs/results.md) says where.

## Explanations

`TemplateExplainer` turns the top three SHAP drivers into a sentence, for example:
*"Papa capira: expected +4.1% next week (range -6.0% to +15.2%). Main drivers: ..."*.
Every number in the text comes from the model or its inputs. `LLMExplainer` is a stub for local
Ollama or OpenRouter. It is not wired in, because no API keys are used.

## Weekly automation (step 11, documented, not scheduled)

A weekly cycle would run after DANE publishes, usually on Friday or Saturday:

1. `cli download --refresh-catalog` (the probe also picks up the newest annex)
2. `cli ingest && cli external`
3. `cli forecast` (selection is reused from the last backtest)
4. Monthly: `cli backtest` to refresh the selection and the error numbers
5. Monitoring: join the previous `forecasts.parquet` with the new actuals, then append MAE and
   coverage to a log

This can be scheduled with Windows Task Scheduler or cron (`0 9 * * 6 cd /path && .venv/bin/python -m preciocentral.interfaces.cli all --no-chronos`),
or with a GitHub Actions workflow on a schedule that commits the parquet outputs.
None of this is set up yet.

## Not done or known limits

See "Known gaps" in [docs/eda.md](docs/eda.md): no fuel price, and the
weather zones are a first approximation. Nothing has been deployed to Hugging Face.

## License

Code: [MIT](LICENSE). Third-party data keeps its own terms; see [ATTRIBUTION.md](ATTRIBUTION.md).

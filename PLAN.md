# ¿A cómo el kilo? (formerly PrecioCentral Medellín) — Project Plan

Forecast weekly wholesale food prices at the Central Mayorista de Antioquia (Medellín),
1–4 weeks ahead, with uncertainty ranges and a plain-language explanation of the drivers.

## 1. Problem and users

- **Problem:** shopkeepers, restaurants and small producers buy without knowing whether prices will rise or fall.
- **Gap:** existing work (Banco de la República, DANE dashboards, La Mayorista dashboard) either forecasts
  national food inflation or only describes past prices. Nothing forecasts per-product prices for Medellín.
- **Output:** "Papa capira: expected +8% next week (range +3% to +13%). Main drivers: supply down 12%, heavy rain in Oriente antioqueño."

## 2. Data sources

| Source | Role | Granularity | Status |
|---|---|---|---|
| DANE SIPSA weekly wholesale annex (.xlsx) | Target: min / max / mean COP per kg | Weekly, per product, per market | Verified (includes Central Mayorista de Antioquia) |
| DANE SIPSA history 2012–2023 | Target history | Weekly | Available, format to confirm |
| DANE SIPSA supply (abastecimiento) | Feature: tonnes entering the market | Monthly / bi-weekly | Verified for Medellín, format to confirm |
| Open-Meteo historical API | Feature: rain, temperature in producing zones | Daily | Public, free |
| NOAA ONI index | Feature: El Niño / La Niña | Monthly | Public |
| Python `holidays` (CO) | Feature: holidays, Ley Emiliani long weekends | Daily | Library |
| Banco de la República | Feature: TRM (exchange rate), fuel price | Daily / monthly | Public |

## 3. Features

- **Price history:** lags (1, 2, 4, 8, 52 weeks), rolling means, min–max spread (intra-week volatility).
- **Weather:** rainfall and temperature in producing zones, lagged 2–8 weeks.
- **Climate regime:** ONI index.
- **Season and consumption:** week of year, rainy seasons, harvest cycles, Semana Santa, December,
  Feria de las Flores, holidays and long weekends, paydays (15th and 30th), school calendar.
- **Supply:** tonnes entering the Central Mayorista and its change versus the previous period.
- **Costs:** fuel (ACPM) and TRM (relevant for imported products).

## 4. Models (compared on the same backtest)

1. **Naive baseline:** last week's price, and same week last year.
2. **SARIMAX:** reproduces the academic approach.
3. **LightGBM:** with all features, quantile regression for P10 / P50 / P90, SHAP for explanations.
4. **Chronos / TimesFM (Hugging Face):** zero-shot foundation models.

A model is kept only if it beats the naive baseline.

## 5. Evaluation

- **Rolling-origin backtest** (train on the past, test on the next weeks). Never a random split.
- **Metrics:** MAE and MAPE per product and horizon; interval coverage (does P10–P90 contain ~80% of actuals?).
- **Evaluation set:** frozen once, versioned, reused by every model.

## 6. Architecture (hexagonal)

```
src/preciocentral/
  domain/        # PriceObservation, Forecast, Product — pure, no I/O
  application/   # use cases: ingest, build_features, train, forecast, explain
  ports/         # PriceSource, WeatherSource, CalendarSource, ForecastModel, Explainer
  adapters/      # sipsa_excel, open_meteo, noaa_oni, holidays_co, lightgbm, chronos, llm_explainer
  interfaces/    # CLI and Gradio dashboard
tests/           # unit tests per layer, fixtures from real SIPSA files
data/            # raw/ (immutable downloads), processed/ (parquet)
```

Changing city or data source means adding an adapter, not rewriting the core.

**Stack:** Python, pandas / polars, parquet, LightGBM, statsmodels, Hugging Face (Chronos), SHAP,
Gradio, pytest. Strict TDD: parsers and features are tested against real file fixtures first.

## 7. Runtime and infrastructure

| Component | Where it runs | Notes |
|---|---|---|
| Ingestion, features, baseline, SARIMAX, LightGBM, SHAP | Local, CPU | ~700 weekly points per product; trains in seconds to minutes |
| Chronos-Bolt small / base | Local, CPU | Downloaded from the Hugging Face Hub |
| Larger Chronos / TimesFM | Google Colab (free GPU), optional | Only if local hardware is not enough |
| Explanation LLM | Behind the `Explainer` port | Options: local Ollama (e.g. Qwen 2.5 7B, free), OpenRouter (switch models), or Anthropic API (prompt caching). Few tokens per product per week |
| Dashboard | Hugging Face Spaces (Gradio) | Free hosting |
| Clean dataset | Hugging Face Hub (datasets) | Publish the cleaned Medellín SIPSA series |
| Weekly automation | GitHub Actions (scheduled) or local cron | Downloads the new annex and publishes the forecast |

Target cost: no paid infrastructure. The only possible cost is the LLM if a hosted API is chosen.

## 8. Steps

Each step is done when its check passes, not on a date.

1. **Project setup.** Repository, environment, test runner, folder structure.
   *Done when:* an empty test suite runs.
2. **SIPSA ingestion.** Download every weekly annex (2012–2026), parse every category sheet,
   normalize encoding, product names and units, filter Central Mayorista de Antioquia, store as parquet.
   *Done when:* parser tests pass on real fixtures and the series has no unexplained gaps.
3. **Exploratory analysis.** Coverage per product, gaps, methodology changes, seasonality, volatility.
   Choose about 20 MVP products with enough history.
   *Done when:* product list and data-quality notes are written.
4. **External features.** Weather, ONI, calendar, supply, costs; align everything to the weekly grain
   using only information available at forecast time (no leakage).
   *Done when:* feature tests pass, including a leakage test.
5. **Baseline and backtest harness.** Naive models plus the rolling backtest and metrics.
   *Done when:* baseline scores are recorded for every product and horizon.
6. **SARIMAX and LightGBM.** Quantile forecasts and SHAP.
   *Done when:* results are compared with the baseline per product and horizon.
7. **Foundation models.** Chronos / TimesFM zero-shot on the same backtest.
   *Done when:* added to the comparison table.
8. **Model selection.** Pick the best model per product or product group, with calibrated intervals.
   *Done when:* the selection is documented with its numbers.
9. **Explanation layer.** Turn SHAP values into a short text; the LLM only writes the sentence,
   it never produces the number.
   *Done when:* explanations match the SHAP drivers on a test set.
10. **Dashboard.** Gradio app on Hugging Face Spaces: product, forecast, range, drivers, history.
    *Done when:* it is deployed and loads the latest forecast.
11. **Weekly automation.** Download the new annex, retrain or update, publish the forecast,
    and monitor error against what actually happened.
    *Done when:* a full weekly cycle runs without manual steps.

## 9. Risks

| Risk | Mitigation |
|---|---|
| Annex format changes across years | Version-aware parsers, tests per format |
| Product names change | Normalization table, reviewed manually |
| Missing weeks | Explicit gap handling, never silent interpolation |
| Very volatile products | Keep them out of the MVP, report wider intervals |
| Data leakage | Features built only from information available at forecast time, tested |
| Overstated accuracy | Always publish ranges and backtest error alongside the forecast |

## 10. Open questions

- Exact format of the 2012–2023 history file.
- Format and granularity of the supply (abastecimiento) series.
- Which producing zones supply each product (needed to pick weather locations).
- Whether La Mayorista would share daily data later.

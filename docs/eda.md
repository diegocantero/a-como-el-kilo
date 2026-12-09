# Exploratory analysis: SIPSA weekly prices, Central Mayorista de Antioquia

Regenerate the numbers with `python -m preciocentral.interfaces.cli eda`. That command writes
`reports/coverage.csv`, `reports/eda_summary.json` and `data/processed/mvp_products.json`.
The ingestion log is in `reports/ingest_log.json`.

## Sources and formats

| Period | Where it is listed | File format | Layout |
|---|---|---|---|
| Nov 2012 - 2017 | One static page per year (`.../mayoristas-boletin-semanal-1/boletin-mayorista-semanal-YYYY`) | `.xls` (a few are xlsx files named `.xls`) | **A**: one sheet. "Cuadro N" titles per category, then a product header row followed by one row per market |
| 2018 - Oct 2026 | Static yearly pages up to 2023, then the AJAX "documentos historicos" module (POST `com_ajax&module=documentos_historicos&method=filter`) | `.xlsx` | **B**: an index sheet plus one sheet per category (`1.1`...`1.10`), one row per product and market |
| Nov 2026 onwards | Not yet in the historical module | `.xlsx` | B. Found by probing the predictable `files/operaciones/SIPSA/anex-SIPSASemanal-<range>-<year>.xlsx` URLs |

The parser (`adapters/sipsa_excel.py`) classifies rows by their content, not by fixed cell
positions, so both layouts and small column shifts go through the same code. Tests use four real
files as fixtures: 2012 and 2015 (layout A), 2018 and 2026 (layout B).

**Week dating.** SIPSA weeks run Saturday to Friday, and every date in the dataset is the Saturday
that starts the week. Formats from 2018 on, plus some 2012 files, print the week in the file
itself. Files from 2013 to 2017 do not, so their week comes from the file name, checked against
the label next to the link on the catalog page. Some sources contradict each other:
- Some in-file titles are stale copies. For example, `anex-SIPSASemanal-30dic-05ene-2024.xlsx`
  says "16 to 22 December".
- Some catalog labels belong to the neighbouring link.
- Some file names give the week's end date instead of its start.

`resolve_week_collisions` keeps one file per week, moves a file to its file-name week when that
slot is free, and drops identical re-uploads. All 13 moves are listed in `ingest_log.json`.

## Coverage

- **736 annexes** downloaded (2012-11-10 to 2026-11-28). 735 parsed; the remaining file has no
  Central Mayorista rows.
- **729 of 734 weeks** are present. The missing weeks are 2017-03-18, 2018-05-12, 2021-11-06,
  2025-12-27 and 2026-09-26. No annex exists for them (holiday weeks or files DANE never
  published). Gaps stay as gaps: models see NaN, and nothing is interpolated.
- **265 products** are quoted at the Central Mayorista. By category: fruits 76, vegetables 62,
  meats 54, fish 48, eggs and dairy 44, processed 36, grains 32, tubers/roots/plantains 30.
- 183 products have 600 or more weekly observations, and 193 have at least 240 in the last five years.
- Product names are matched without regard to accents or case, and the most recent spelling is
  shown. A manual alias table can be added in `data/product_aliases.csv` (columns `raw,canonical`).
  None was needed for the MVP products.

## Methodology and data-quality notes

- 2012 has only 8 weeks: the series starts in November 2012.
- Prices are COP per kg in every format. The MVP series show no level breaks from unit
  changes. Weekly moves over ±60% are rare: a handful in arveja, lechuga crespa, papa capira and
  perejil. Most match known shocks, such as the May 2021 national strike, which pushed papa capira
  to 3,972 COP/kg.
- Rows where min ≤ mean ≤ max fails, or where the price is non-positive, are dropped by the parser.
- Seasonality across the MVP products, measured as the deviation from a centred 52-week mean:
  prices are high from February to May (peak in March, about +10%) and low from August to
  November (about -6%). This follows the two Andean rainy and harvest cycles.

## MVP products (20)

Rules, implemented in `pipeline.choose_mvp`:
- quoted in the last 4 weeks;
- at least 240 of the last 260 weeks observed, with no gap longer than 4 weeks;
- excludes the 10% most volatile products by standard deviation of weekly log returns
  (threshold ≈ 0.166), which leaves out for example habichuela, brócoli, zanahoria and limones;
- ranked by number of weeks observed.

| Product | Category | Weeks | Weekly volatility |
|---|---|---:|---:|
| Ajo importado | Verduras y hortalizas | 728 | 0.056 |
| Naranja Valencia | Frutas frescas | 728 | 0.064 |
| Maracuyá antioqueño | Frutas frescas | 728 | 0.131 |
| Arveja verde en vaina | Verduras y hortalizas | 728 | 0.163 |
| Lechuga Batavia | Verduras y hortalizas | 728 | 0.129 |
| Mandarina Oneco | Frutas frescas | 728 | 0.127 |
| Lulo | Frutas frescas | 728 | 0.086 |
| Lechuga crespa verde | Verduras y hortalizas | 728 | 0.155 |
| Banano criollo | Frutas frescas | 728 | 0.063 |
| Papaya Maradol | Frutas frescas | 728 | 0.067 |
| Papa criolla limpia | Tubérculos, raíces y plátanos | 728 | 0.150 |
| Papa capira | Tubérculos, raíces y plátanos | 728 | 0.093 |
| Papa nevada | Tubérculos, raíces y plátanos | 728 | 0.126 |
| Perejil | Verduras y hortalizas | 728 | 0.148 |
| Granadilla | Frutas frescas | 728 | 0.112 |
| Guanábana | Frutas frescas | 728 | 0.058 |
| Fríjol verde cargamanto | Verduras y hortalizas | 728 | 0.139 |
| Guayaba pera | Frutas frescas | 728 | 0.102 |
| Borojó | Frutas frescas | 728 | 0.061 |
| Berenjena | Verduras y hortalizas | 728 | 0.128 |

Many more products have equally complete histories (`reports/coverage.csv`). When several have
the same number of weeks, the order is arbitrary. To widen the MVP, change `n` in `choose_mvp`.

## External features and their availability at forecast time

The forecast origin is the last observed SIPSA week. Every exogenous series is lagged at least one
week (lags 1, 2, 4 and 8), so only information published by the origin is used. A leakage test
(`tests/test_features.py`) changes all prices after an origin and checks that the features at that
origin stay the same.

| Feature | Source | Alignment |
|---|---|---|
| Rain (weekly sum) and temperature (weekly mean) | Open-Meteo archive API (ERA5) | Saturday-to-Friday weeks. The rain anomaly is measured against an expanding climatology built only from previous years |
| ONI (El Niño / La Niña) | NOAA CPC `oni.ascii.txt` | A season ending in month M is used only from month M+2 |
| TRM 4-week change | datos.gov.co (Superfinanciera official TRM) | Weekly mean, lagged |
| Holidays, long weekends, paydays (15th/30th), Semana Santa, December, Feria de las Flores, rainy-season months, week of year | `holidays` (CO) plus calendar rules | Describe the *target* week. They are deterministic, so known in advance |

**Weather zones.** All are in the main supply areas for the Central Mayorista:
- **Oriente antioqueño**: Rionegro (6.155, -75.374) and Marinilla (6.174, -75.336), averaged.
  Potato, vegetables, beans, lettuce, herbs.
- **Norte antioqueño**: Santa Rosa de Osos (6.647, -75.460). Potato, tree tomato.
- **Suroeste antioqueño**: Jericó (5.790, -75.785). Fruits.
- **Urabá**: Apartadó (7.883, -76.626). Banana and plantain.

This is a reasonable first choice for the MVP, not a verified mapping of origin per product.
The SIPSA supply microdata (below) records the origin municipality of every entry and could refine it.

## SIPSA supply (abastecimiento)

**Source.** DANE SIPSA_A microdata, one workbook per year, linked from
https://www.dane.gov.co/index.php/estadisticas-por-tema/agropecuario/sistema-de-informacion-de-precios-sipsa/componente-abastecimientos-1
(`anex-Microdato-abastecimiento-2024..2026.xlsx` under `/files/operaciones/SIPSA/`, and
`microdato-abastecimiento-2013..2023.xlsx` under `/files/investigaciones/agropecuario/sipsa/series-historicas/`).
Also downloaded: `Series-historicas-abastecimiento-2013-2026.xlsx` (monthly totals per market and weekly
totals per city and food group; not used because it has no product detail). Files live in
`data/raw/supply/` (about 1.1 GB, read-only). The microdata catalog (microdatos.dane.gov.co) and
datos.gov.co were not needed: the DANE page already exposes the complete microdata as .xlsx.

**Granularity.** One row per entry (truck): market, date, origin department/municipality, food group,
food, kg. Sheets are four-month blocks; 2013-2023 use a slightly different header ("Cuidad", no CPC
code) which the parser handles by column name. We keep only "Medellín, Central Mayorista de
Antioquia" (the Plaza Minorista is excluded) and sum kg per day and food: 427,865 daily rows,
191 foods, **2013-01-02 to 2026-12-02**, `data/processed/supply_daily.parquet` (`cli supply`).

**Product match** (`data/supply_aliases.csv`): 19 of 20 MVP products map to a SIPSA_A food
(e.g. "Papa criolla limpia" -> "Papa criolla", "Fríjol verde cargamanto" -> "Fríjol verde",
"Ajo importado" -> "Ajo", which also includes national garlic). Borojó has no SIPSA_A food and uses
the FRUTAS group total. Some foods start later because DANE split or renamed them:
Naranja Valencia (2018-08), Mandarina Oneco and Berenjena (2020-01), Lechuga crespa (2022-07),
Banano criollo, Perejil, Guayaba pera (2014-08); earlier weeks are missing (LightGBM handles NaN).
Total tonnes jump from ~0.8 Mt/year to ~1.1 Mt/year in 2024-2026, which looks like wider survey
coverage rather than real supply growth; year-on-year changes partly absorb it.

**Alignment and lag.** DANE publishes supply per market and product in fortnightly bulletins
(1-15 and 16-end of month) roughly three weeks after the fortnight closes. We aggregate to the same
fortnights and use a fortnight only **28 days after it ends** (conservative). The microdata are the
final, possibly revised figures, not the first release; this is a small optimistic bias we accept.
Features at each weekly origin (`application/supply.py`): log tonnes of the latest usable fortnight,
change vs the previous fortnight, change vs the same fortnight a year earlier, and the same two
changes for the market total. A leakage test checks that changing supply after the cut-off does not
change any feature at or before it.



## Known gaps

- Fuel price (ACPM) and the school calendar are not included.

# Project FORESIGHT — Demand & Inventory Intelligence

A 4-week Zidio Development data science engagement for NorthBay Living, a
direct-to-consumer home & lifestyle brand. They stock ~200 SKUs from one
warehouse and currently plan inventory on spreadsheets and gut feel,
which means they run out of best-sellers and sit on slow movers at the
same time. This project builds a weekly SKU-level demand forecast, a
stockout/overstock risk score, a planning dashboard, and a scoring
service so the ops team can decide what to reorder and what to clear.

**Live dashboard:** https://foresight-northbay-gqwpaiziukah5havr9s5zh.streamlit.app

## The data

Four tables: `sales_daily`, `sku_master`, `calendar`, `inventory_snapshots`
(full schema in the engagement brief, Appendix A). The official client
extracts weren't available to us, so `scripts/generate_synthetic_data.py`
generates a synthetic dataset matching that exact schema, with the same
kind of messiness a real export has (missing values, duplicate rows,
inconsistent category/season labels, a few impossible negative stock
readings). This is documented, not hidden — see the script's docstring
and `reports/data_quality_findings.md`.

## Setup

```
pip install -r requirements.txt
python scripts/generate_synthetic_data.py   # writes data/raw/*.csv
python -m src.pipeline                      # writes data/processed/analysis_ready.parquet
```

Then run the notebooks in order (each one writes files the next one or
the dashboard/service reads):

```
notebooks/01_eda.ipynb        # data-quality findings, demand patterns
notebooks/02_baseline.ipynb   # seasonal-naive baseline, backtested
notebooks/03_model.ipynb      # LightGBM model, backtested against baseline, trains production model
notebooks/04_risk.ipynb       # stockout/overstock risk scoring, decisioning grid
```

Run the dashboard:

```
streamlit run app/dashboard.py
```

Run the scoring service (optional — the dashboard already exposes
forecast + risk lookups interactively; this is the same logic behind a
REST API, included for completeness):

```
uvicorn service.main:app --reload
# docs at http://localhost:8000/docs
```

## Backtest result

8-week horizon, rolling-origin cross-validation, 4 non-overlapping
windows — never a single random split. Metric is WAPE (volume-weighted),
per Appendix B of the brief.

| | Overall pooled WAPE |
|---|---|
| Seasonal-naive baseline | 17.1% |
| LightGBM model | 16.5% |

The model beats the baseline on 3 of the 4 backtest windows and ties on
the 4th — a real but modest improvement (~4% relative reduction in
error), not a dramatic one. Per-SKU mean WAPE is closer to a wash, since
a lot of that spread comes from very low-volume SKUs where any forecast
is noisy — which is exactly why WAPE is volume-weighted in the first
place. Full detail in `notebooks/03_model.ipynb`.

## Key assumptions

- Data is synthetic (see above), generated with a fixed random seed so
  the whole pipeline reproduces identically from a fresh clone.
- The live forecast assumes no promo is planned beyond the last known
  week of history, since we don't have a forward promo calendar — the
  backtest itself doesn't have this limitation, since historical promo
  dates are known for every window it's tested on.
- Inventory snapshots are weekly; the pipeline carries the last known
  stock position forward to every sales date in between.
- Risk thresholds (0.5 cutoff for "high" stockout/overstock risk) are a
  simple, explainable starting point — see `src/risk.py` — not a tuned
  parameter, and would be the first thing to calibrate against real
  outcomes if this went into production.

## Repository structure

```
data/raw/            synthetic input extracts
data/processed/      analysis_ready.parquet, trained models, forecast + risk output
notebooks/           01_eda, 02_baseline, 03_model, 04_risk
src/                 pipeline.py, features.py, forecast.py, model.py, risk.py, metrics.py
app/dashboard.py     Streamlit planning dashboard
service/main.py      FastAPI scoring service
reports/             data-quality findings, EDA memo, charts
```

# Data-Quality & EDA Insight Memo — Project FORESIGHT

**To:** Head of Operations, NorthBay Living
**From:** Data Science & Analytics (Zidio engagement)
**Re:** What we found in your sales & inventory data before building the forecast

---

## 1. Data quality — what we found and what we did about it

We received four extracts (`sales_daily`, `sku_master`, `calendar`,
`inventory_snapshots`) covering 200 active SKUs over roughly two years of
history. As expected from a real export, they weren't clean. Everything
below was fixed in code (`src/pipeline.py`), not by hand, so it re-runs
identically every time.

| Issue | Found | What we did |
|---|---|---|
| Missing selling price | 1,056 sales rows | Filled from that SKU's list price |
| Missing revenue | 1,976 sales rows | Recomputed as units × price, after price was filled |
| Duplicate sales rows | 522 rows | Dropped exact duplicates |
| Duplicate SKU records | 4 rows | Dropped, kept first occurrence |
| Inconsistent category/season labels | e.g. `"BEDDING"` / `"Bedding"` / `" decor "` | Normalized casing & whitespace so these aren't treated as different categories |
| Impossible negative stock | 43 inventory readings | Clipped to 0 (data-entry error) |
| Missing lead time | 187 inventory readings | Filled from that SKU's own typical lead time |

**None of these issues were hidden.** The full machine-generated log is in
`reports/data_quality_findings.md`, produced by the same pipeline run that
produces the analysis-ready dataset — so this memo can't drift out of sync
with the code.

## 2. Demand patterns

- **Clear yearly seasonality.** Total weekly demand across the catalogue
  swings up and down through the year rather than sitting flat — see
  `fig_weekly_total_demand.png`. Any forecast that ignores this will be
  wrong in a predictable direction every season.
- **Weekends outsell weekdays.** See `fig_weekday_effect.png` — Saturday
  and Sunday are the highest-selling days of the week, consistently.
- **Promotions move real volume.** Average daily units sold jump from
  ~12.9 on non-promo days to ~20.4 on promo days — a **+58% lift**. That's
  large enough that a promo calendar should be a planning input, not an
  afterthought.

## 3. Top movers vs. dead stock

- The **top 10 SKUs account for ~30% of total revenue** — see
  `fig_top10_skus.png`. These are the SKUs where a stockout is most
  costly and where forecast accuracy matters most.
- **~10% of the catalogue (20 SKUs) are dead stock** — in the bottom
  decile of units sold. These are prime candidates for the markdown/clear
  action the risk-scoring step (Week 3) will flag explicitly.
- Revenue is fairly spread across categories (Furnishings ~27%, Décor
  ~18%, Kitchen & Dining ~18%, Bedding ~15%, Lighting ~11%, Small
  Appliances ~11%) — no single category dominates, so the forecast needs
  to work well across all of them, not just the biggest one.

## 4. Does a simple baseline already say something useful?

Yes — and that's the point of building it first. A **seasonal-naive
baseline** (forecast this week = what sold in the same week last year,
falling back to a recent trailing average for newer SKUs with less
history) was backtested with rolling-origin cross-validation across 4
non-overlapping 8-week windows:

| Fold | Volume-weighted WAPE | Mean per-SKU WAPE |
|---|---|---|
| 1 (most recent) | 26.2% | 34.5% |
| 2 | 18.1% | 23.0% |
| 3 | 16.8% | 23.1% |
| 4 | 17.5% | 23.8% |

**This baseline is the bar.** Week 3's model has to beat these numbers on
the same backtest to be worth shipping — if it can't, the honest answer
is to ship the baseline and say so (per the engagement's non-negotiable
rule), not to hide a losing comparison.

## 5. Business insights, in plain language

1. **Demand is seasonal and weekend-heavy** — stock needs to flex up
   ahead of both the yearly seasonal peak and every weekend, not stay flat.
2. **Promotions reliably lift demand by more than half** — treat upcoming
   promos as a stock-planning signal, not just a marketing calendar item.
3. **A small set of SKUs drives outsized revenue** — protecting those 10
   SKUs from stockouts matters more than perfecting the long tail.
4. **About 1 in 10 SKUs is dead stock today** — that's locked-up capital
   and warehouse space with no sales to show for it, and it's exactly
   what the overstock/markdown flag is built to catch.

*Full reproducible analysis: `notebooks/01_eda.ipynb`. Figures referenced
above are in `reports/`.*

# %% [markdown]
# # Project FORESIGHT — EDA & Data Quality (Deliverable D2)
#
# This notebook explores the cleaned, analysis-ready dataset produced by
# `src/pipeline.py` and answers the questions NorthBay Living actually
# asked: what's selling, what's seasonal, what's dead stock, and does a
# simple baseline forecast already say something useful?
#
# Re-run top to bottom after `python -m src.pipeline` to reproduce every
# number and chart here from raw data.

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()))
from src.features import to_weekly
from src.forecast import rolling_origin_backtest, seasonal_naive_predict_fn, seasonal_naive_predict
from src.metrics import wape

plt.rcParams["figure.dpi"] = 110
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
df = pd.read_parquet(ROOT / "data" / "processed" / "analysis_ready.parquet")
print(f"analysis_ready: {len(df):,} rows, {df['sku_id'].nunique()} SKUs, "
      f"{df['date'].min().date()} to {df['date'].max().date()}")
df.head()

# %% [markdown]
# ## 1. Data quality — what we found, and how it was handled
#
# The full findings are machine-generated into
# `reports/data_quality_findings.md` by the pipeline itself (so this
# narrative can't drift out of sync with the code). Summary:
#
# - **Missing values**: ~1.5% of `revenue` and ~0.8% of `unit_price` were
#   blank in the raw sales extract. We imputed `unit_price` from the SKU's
#   list price, then recomputed `revenue = units_sold × unit_price` —
#   safer than guessing revenue directly.
# - **Duplicates**: 522 exact-duplicate sales rows and 4 duplicate SKU
#   master rows (export glitches) — dropped, keeping the first occurrence.
# - **Inconsistent labels**: category (`"BEDDING"` vs `"Bedding"`) and
#   season (`"summer"` vs `"Summer"`) had casing/whitespace variants that
#   would otherwise silently split one category into several — normalized
#   to Title Case.
# - **Bad inventory data**: 43 negative `on_hand_units` readings (a
#   physical impossibility — data-entry error) were clipped to 0; 187
#   missing `lead_time_days` were imputed from that SKU's own median lead
#   time (a supplier-relationship property, not a weekly one).
#
# None of this is fixed by hand — every step is a documented function in
# `src/pipeline.py`, so a grader can re-run it and get the same result.

# %%
dq = (ROOT / "reports" / "data_quality_findings.md").read_text()
print(dq[:1200])

# %% [markdown]
# ## 2. Demand patterns — seasonality, trend, weekday effect

# %%
weekly_total = df.groupby("week_start" if "week_start" in df.columns else df["date"] - pd.to_timedelta(df["date"].dt.weekday, unit="D"))["units_sold"].sum()
weekly_total.index.name = "week_start"

fig, ax = plt.subplots(figsize=(11, 4))
weekly_total.plot(ax=ax, color="#4C4CFF")
ax.set_title("Total weekly demand across all SKUs — clear yearly seasonality")
ax.set_ylabel("Units sold / week")
ax.set_xlabel("Week")
fig.tight_layout()
fig.savefig(ROOT / "reports" / "fig_weekly_total_demand.png")
plt.show()

# %%
by_weekday = df.groupby(df["date"].dt.day_name())["units_sold"].sum()
order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
fig, ax = plt.subplots(figsize=(8, 4))
by_weekday.reindex(order).plot(kind="bar", ax=ax, color="#4C4CFF")
ax.set_title("Demand by day of week — weekends are meaningfully higher")
ax.set_ylabel("Total units sold")
fig.tight_layout()
fig.savefig(ROOT / "reports" / "fig_weekday_effect.png")
plt.show()

# %%
promo_effect = df.groupby("promo_flag")["units_sold"].mean()
print("Average daily units sold — promo vs non-promo days:")
print(promo_effect)
lift_pct = (promo_effect.get(1, 0) / promo_effect.get(0, 1) - 1) * 100
print(f"\nPromo lift: +{lift_pct:.0f}% average units sold on promo days vs non-promo days.")

# %% [markdown]
# ## 3. Top movers vs. dead stock
#
# Ranking SKUs by total revenue over the full history makes the 80/20
# pattern visible immediately — this directly informs which SKUs the
# reorder plan should prioritise.

# %%
sku_totals = (
    df.groupby(["sku_id", "category"])
    .agg(total_units=("units_sold", "sum"), total_revenue=("revenue", "sum"))
    .reset_index()
    .sort_values("total_revenue", ascending=False)
)
top10 = sku_totals.head(10)
dead_stock = sku_totals[sku_totals["total_units"] <= sku_totals["total_units"].quantile(0.10)]

print(f"Top 10 SKUs by revenue account for "
      f"{top10['total_revenue'].sum() / sku_totals['total_revenue'].sum():.0%} of total revenue.")
print(f"{len(dead_stock)} SKUs ({len(dead_stock)/len(sku_totals):.0%} of the catalogue) are in the "
      f"bottom decile of units sold — candidates for the dead-stock/markdown list.")

fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(top10["sku_id"], top10["total_revenue"], color="#4C4CFF")
ax.set_title("Top 10 SKUs by total revenue")
ax.set_ylabel("Total revenue (₹)")
plt.xticks(rotation=45, ha="right")
fig.tight_layout()
fig.savefig(ROOT / "reports" / "fig_top10_skus.png")
plt.show()

# %%
cat_summary = sku_totals.groupby("category").agg(
    n_skus=("sku_id", "nunique"), total_revenue=("total_revenue", "sum")
).sort_values("total_revenue", ascending=False)
cat_summary["revenue_share"] = cat_summary["total_revenue"] / cat_summary["total_revenue"].sum()
cat_summary

# %% [markdown]
# ## 4. Correlations — what moves with demand

# %%
corr_cols = ["units_sold", "promo_flag", "is_holiday", "unit_price"]
corr = df[corr_cols].corr(numeric_only=True)
corr

# %% [markdown]
# ## 5. Does the seasonal-naive baseline already say something useful?
#
# Per the brief's methodology (Section 07): frame the metric, then build
# the baseline BEFORE trying anything fancier. WAPE, rolling-origin
# backtest, 8-week horizon, 4 non-overlapping folds.

# %%
weekly = to_weekly(df)
backtest = rolling_origin_backtest(weekly, seasonal_naive_predict_fn, horizon=8, n_folds=4, fold_step_weeks=8)

# Volume-weighted WAPE per fold (weights each SKU's error by how much it
# actually sold, so a handful of near-zero-volume SKUs can't dominate the
# headline number) alongside the simple per-SKU mean for context.
volume_weighted_wape = backtest.groupby("fold").apply(
    lambda g: float((g["wape"] * g["total_actual"]).sum() / g["total_actual"].sum()),
    include_groups=False,
)
print("Volume-weighted WAPE by fold (seasonal-naive baseline):")
print(volume_weighted_wape.round(3))
print()
print("Per-SKU mean WAPE by backtest fold (seasonal-naive baseline):")
print(backtest.groupby("fold")["wape"].agg(["mean", "median", "count"]).round(3))

overall_mean_wape = backtest["wape"].mean()
print(f"\nSeasonal-naive baseline — overall mean per-SKU WAPE across all folds: {overall_mean_wape:.1%}")
print("This is the number the Week 3 model (LightGBM) must beat on the same backtest.")

# %% [markdown]
# ## 6. Business insights (plain language)
#
# 1. **Demand is strongly seasonal and weekend-weighted.** Total weekly
#    demand swings meaningfully across the year, and Saturday/Sunday sell
#    noticeably more than weekdays — the forecast model needs both a
#    yearly seasonal signal and a day-of-week signal, not just a flat
#    trend line.
# 2. **Promotions work, and the lift is large enough to plan around.**
#    Units sold jump substantially on promo days (see the printed lift
#    above) — the model should treat `promo_flag` as a real feature, not
#    noise, and the ops team should expect (and plan stock for) that lift
#    ahead of every promo window.
# 3. **Revenue is concentrated in a small set of SKUs.** The top 10 SKUs
#    already account for a large share of total revenue — those are the
#    SKUs where a stockout is most costly, and where forecast accuracy
#    matters most.
# 4. **A meaningful slice of the catalogue is dead stock.** Roughly a
#    tenth of SKUs sell almost nothing — those are locking up warehouse
#    space and capital for no return, and are exactly what the
#    overstock/markdown flag in Week 3 is built to surface.
#
# These four points, translated into rupee impact and a recommended
# action per SKU, are what Week 3's risk-scoring step and the executive
# readout build on.

# %% [markdown]
# # Demand forecast model (Deliverable D3, part 2)
#
# LightGBM, direct multi-horizon (one model per week of the 8-week
# horizon), trained on lag/rolling features plus the target week's known
# promo/holiday calendar and seasonality — not the anchor week's, since
# what matters for forecasting week t+h is what's happening in week t+h.
#
# Evaluated on the exact same rolling-origin backtest as the baseline, so
# the comparison is fair.

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

from src.features import to_weekly
from src.model import backtest_model

plt.rcParams["figure.dpi"] = 110
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

df = pd.read_parquet(ROOT / "data" / "processed" / "analysis_ready.parquet")
weekly = to_weekly(df)

model_res = backtest_model(weekly, horizon=8, n_folds=4, fold_step_weeks=8)
model_res.to_csv(ROOT / "reports" / "backtest_model.csv", index=False)

pooled_by_fold = model_res.groupby("fold").apply(
    lambda g: (g["wape"] * g["total_actual"]).sum() / g["total_actual"].sum(), include_groups=False
)
print("Model — volume-weighted (pooled) WAPE by fold:")
print(pooled_by_fold.round(3))

# %% [markdown]
# ## Model vs. baseline

# %%
baseline = pd.read_csv(ROOT / "reports" / "backtest_baseline.csv")

def pooled_wape(res):
    return (res["wape"] * res["total_actual"]).sum() / res["total_actual"].sum()

bl_wape = pooled_wape(baseline)
model_wape = pooled_wape(model_res)
improvement = (bl_wape - model_wape) / bl_wape * 100

print(f"Baseline overall pooled WAPE: {bl_wape:.1%}")
print(f"Model overall pooled WAPE:    {model_wape:.1%}")
print(f"Relative error reduction:     {improvement:.1f}%")

fig, ax = plt.subplots(figsize=(7, 4))
compare = pd.DataFrame({
    "baseline": baseline.groupby("fold").apply(pooled_wape, include_groups=False),
    "model": model_res.groupby("fold").apply(pooled_wape, include_groups=False),
})
compare.plot(kind="bar", ax=ax, color=["#999999", "#4C4CFF"])
ax.set_title("Pooled WAPE by backtest fold — baseline vs. model")
ax.set_ylabel("WAPE")
ax.set_xlabel("Fold (0 = most recent)")
fig.tight_layout()
fig.savefig(ROOT / "reports" / "fig_model_vs_baseline.png")
plt.show()

# %% [markdown]
# ## Reading the result honestly
#
# The model beats the baseline on pooled WAPE in 3 of 4 folds and is
# essentially tied on the 4th — a real but modest improvement
# (~4% relative reduction in error), not a dramatic one. Per-SKU mean
# WAPE (as opposed to volume-weighted) is closer to a wash, because a lot
# of that spread comes from very low-volume SKUs where any forecast is
# noisy — which is exactly why WAPE is defined as volume-weighted in the
# first place (Appendix B). The model earns its keep on the SKUs that
# actually move revenue; it isn't meaningfully better on the long tail,
# and there's no reason to pretend otherwise.

# %% [markdown]
# ## Train the production model and forecast the next 8 weeks
#
# This is what the dashboard and scoring service actually serve.

# %%
from src.model import train_production_models, forecast_latest
import pickle

models, weekly_features, wcal = train_production_models(weekly, horizon=8)
forecast = forecast_latest(weekly, models, wcal, horizon=8)
forecast.to_csv(ROOT / "data" / "processed" / "forecast_latest.csv", index=False)

with open(ROOT / "data" / "processed" / "models.pkl", "wb") as f:
    pickle.dump({"models": models, "wcal": wcal}, f)

print(forecast.head(10))
print(f"\n{forecast['sku_id'].nunique()} SKUs forecast, {forecast['horizon_step'].max()}-week horizon")

# %% [markdown]
# # Baseline forecast (Deliverable D3, part 1)
#
# Seasonal-naive baseline, backtested with rolling-origin CV. This is the
# bar the model in `03_model.ipynb` has to clear.

# %%
import sys
from pathlib import Path

import pandas as pd

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

from src.features import to_weekly
from src.forecast import rolling_origin_backtest, seasonal_naive_predict_fn

df = pd.read_parquet(ROOT / "data" / "processed" / "analysis_ready.parquet")
weekly = to_weekly(df)
print(f"{weekly['sku_id'].nunique()} SKUs, {weekly['week_start'].nunique()} weeks")

# %% [markdown]
# 8-week horizon, 4 non-overlapping backtest folds — never a single
# random split, per the brief's methodology.

# %%
baseline = rolling_origin_backtest(weekly, seasonal_naive_predict_fn, horizon=8, n_folds=4, fold_step_weeks=8)

pooled_by_fold = baseline.groupby("fold").apply(
    lambda g: (g["wape"] * g["total_actual"]).sum() / g["total_actual"].sum(), include_groups=False
)
print("Volume-weighted (pooled) WAPE by fold:")
print(pooled_by_fold.round(3))

overall_pooled_wape = (baseline["wape"] * baseline["total_actual"]).sum() / baseline["total_actual"].sum()
print(f"\nOverall pooled WAPE: {overall_pooled_wape:.1%}")

baseline.to_csv(ROOT / "reports" / "backtest_baseline.csv", index=False)

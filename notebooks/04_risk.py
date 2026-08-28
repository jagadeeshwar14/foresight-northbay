# %% [markdown]
# # Stockout / overstock risk scoring (Deliverable D4)
#
# Turns the forecast into a decision per SKU, plotted on the same
# stockout-vs-overstock grid as Section 08 of the brief.

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

from src.features import to_weekly
from src.risk import score_risk

plt.rcParams["figure.dpi"] = 110
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

df = pd.read_parquet(ROOT / "data" / "processed" / "analysis_ready.parquet")
weekly = to_weekly(df)
sku_master = df.drop_duplicates("sku_id")[["sku_id", "category", "subcategory", "unit_cost", "list_price"]]
forecast = pd.read_csv(ROOT / "data" / "processed" / "forecast_latest.csv")

risk = score_risk(forecast, weekly, sku_master)
risk.to_csv(ROOT / "data" / "processed" / "risk_scores.csv", index=False)

print(risk["quadrant"].value_counts())
print(f"\nRevenue at risk from likely stockouts: Rs {risk['revenue_at_risk'].sum():,.0f}")
print(f"Capital locked in likely overstock:    Rs {risk['capital_locked'].sum():,.0f}")

# %% [markdown]
# ## Decisioning grid

# %%
colors = {"Reorder Now": "#d1495b", "Watch / Volatile": "#edae49", "Markdown / Clear": "#66a3d2", "Healthy": "#2e8b57"}

fig, ax = plt.subplots(figsize=(8, 7))
for q, g in risk.groupby("quadrant"):
    size = 30 + 200 * (g["rupee_at_stake"] / risk["rupee_at_stake"].max())
    ax.scatter(g["overstock_risk"], g["stockout_risk"], s=size, alpha=0.7, color=colors[q], label=q)

ax.axvline(0.5, color="gray", linestyle="--", linewidth=1)
ax.axhline(0.5, color="gray", linestyle="--", linewidth=1)
ax.set_xlim(-0.02, 1.02)
ax.set_ylim(-0.02, 1.02)
ax.set_xlabel("Overstock risk →")
ax.set_ylabel("Stockout risk →")
ax.set_title("Every SKU placed on the stockout vs. overstock grid\n(bubble size = rupee value at stake)")
ax.legend(loc="upper right", framealpha=0.9)
fig.tight_layout()
fig.savefig(ROOT / "reports" / "fig_decisioning_grid.png")
plt.show()

# %% [markdown]
# ## Top SKUs to act on this week

# %%
top_reorder = risk[risk["quadrant"] == "Reorder Now"].sort_values("revenue_at_risk", ascending=False)
top_markdown = risk[risk["quadrant"] == "Markdown / Clear"].sort_values("capital_locked", ascending=False)

print("Reorder now (highest revenue at risk first):")
print(top_reorder[["sku_id", "category", "forecast_demand_lead_time", "on_hand_units", "on_order_units", "revenue_at_risk"]].head(10).to_string(index=False))

print("\nMarkdown / clear (highest capital locked first):")
print(top_markdown[["sku_id", "category", "on_hand_units", "forecast_demand_horizon", "capital_locked"]].head(10).to_string(index=False))

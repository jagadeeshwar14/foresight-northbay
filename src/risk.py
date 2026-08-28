"""Deliverable D4 — stockout / overstock risk scoring.

Turns the forecast into a decision per SKU: reorder now, clear stock,
watch, or leave alone — plus the rupee value behind that decision, so
the recommendation isn't a black box. Logic:

  stockout risk  = forecast demand over the SKU's own lead time, compared
                    against on-hand + on-order stock.
  overstock risk = on-hand stock, compared against forecast demand over
                    the full forecast horizon.

Both are 0-1 scores. 0.5 is the cutoff used to place a SKU on the
decisioning grid (Section 08 of the brief) — high stockout risk + low
overstock risk = reorder now, and so on.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

QUADRANT_ACTIONS = {
    "Reorder Now": "Raise a replenishment order before stock runs out.",
    "Watch / Volatile": "Investigate — demand is erratic; review manually.",
    "Markdown / Clear": "Promote or discount to free up capital.",
    "Healthy": "No action needed; leave as is.",
}


def _quadrant(stockout_risk: float, overstock_risk: float) -> str:
    if stockout_risk >= 0.5 and overstock_risk < 0.5:
        return "Reorder Now"
    if stockout_risk >= 0.5 and overstock_risk >= 0.5:
        return "Watch / Volatile"
    if stockout_risk < 0.5 and overstock_risk >= 0.5:
        return "Markdown / Clear"
    return "Healthy"


def score_risk(forecast: pd.DataFrame, weekly: pd.DataFrame, sku_master: pd.DataFrame) -> pd.DataFrame:
    """forecast: output of model.forecast_latest (sku_id, horizon_step, forecast_units).
    weekly: per-sku weekly table (for the latest on-hand/on-order/lead_time/reorder_point).
    sku_master: for unit_cost / list_price / category.
    """
    latest_inv = (
        weekly.sort_values("week_start")
        .groupby("sku_id")
        .tail(1)
        .set_index("sku_id")[["on_hand_units", "on_order_units", "lead_time_days", "reorder_point"]]
    )

    horizon = int(forecast["horizon_step"].max())
    rows = []
    for sku_id, g in forecast.groupby("sku_id"):
        g = g.sort_values("horizon_step")
        fc = g["forecast_units"].to_numpy()

        if sku_id not in latest_inv.index:
            continue
        inv = latest_inv.loc[sku_id]
        on_hand = float(inv["on_hand_units"]) if pd.notna(inv["on_hand_units"]) else 0.0
        on_order = float(inv["on_order_units"]) if pd.notna(inv["on_order_units"]) else 0.0
        lead_time_days = float(inv["lead_time_days"]) if pd.notna(inv["lead_time_days"]) else 14.0

        lead_weeks = max(1, math.ceil(lead_time_days / 7))
        lead_weeks = min(lead_weeks, horizon)
        demand_lead_time = fc[:lead_weeks].sum()
        available = on_hand + on_order

        stockout_risk = 0.0 if demand_lead_time <= 0 else float(np.clip((demand_lead_time - available) / demand_lead_time, 0, 1))
        units_short = max(demand_lead_time - available, 0.0)

        demand_horizon = fc.sum()
        weekly_rate = demand_horizon / horizon if horizon else 0.0
        if weekly_rate > 0:
            weeks_of_cover = on_hand / weekly_rate
            overstock_risk = float(np.clip((weeks_of_cover - horizon) / horizon, 0, 1))
        else:
            # no forecast demand at all -> any stock on hand is dead-stock overstock
            overstock_risk = 1.0 if on_hand > 0 else 0.0
        excess_units = max(on_hand - demand_horizon, 0.0)

        rows.append(dict(
            sku_id=sku_id,
            on_hand_units=on_hand,
            on_order_units=on_order,
            lead_time_days=lead_time_days,
            forecast_demand_lead_time=round(demand_lead_time, 1),
            forecast_demand_horizon=round(demand_horizon, 1),
            stockout_risk=round(stockout_risk, 3),
            overstock_risk=round(overstock_risk, 3),
            units_short=round(units_short, 1),
            excess_units=round(excess_units, 1),
        ))

    risk = pd.DataFrame(rows).merge(
        sku_master[["sku_id", "category", "subcategory", "unit_cost", "list_price"]], on="sku_id", how="left"
    )

    risk["revenue_at_risk"] = (risk["units_short"] * risk["list_price"]).round(2)
    risk["capital_locked"] = (risk["excess_units"] * risk["unit_cost"]).round(2)
    risk["quadrant"] = risk.apply(lambda r: _quadrant(r["stockout_risk"], r["overstock_risk"]), axis=1)
    risk["recommended_action"] = risk["quadrant"].map(QUADRANT_ACTIONS)
    risk["rupee_at_stake"] = risk.apply(
        lambda r: r["revenue_at_risk"] if r["stockout_risk"] >= r["overstock_risk"] else r["capital_locked"], axis=1
    )

    return risk.sort_values("rupee_at_stake", ascending=False).reset_index(drop=True)

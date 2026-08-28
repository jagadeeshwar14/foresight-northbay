"""Weekly aggregation and feature engineering for the demand model."""

from __future__ import annotations

import numpy as np
import pandas as pd


def to_weekly(df: pd.DataFrame) -> pd.DataFrame:
    """Roll the daily (date, sku_id) panel up to weekly (week_start, sku_id)."""
    df = df.copy()
    df["week_start"] = df["date"] - pd.to_timedelta(df["date"].dt.weekday, unit="D")

    agg = (
        df.groupby(["sku_id", "week_start"])
        .agg(
            units_sold=("units_sold", "sum"),
            revenue=("revenue", "sum"),
            promo_flag=("promo_flag", "max"),
            is_holiday=("is_holiday", "max"),
            on_hand_units=("on_hand_units", "last"),
            on_order_units=("on_order_units", "last"),
            lead_time_days=("lead_time_days", "last"),
            reorder_point=("reorder_point", "last"),
            category=("category", "last"),
            subcategory=("subcategory", "last"),
            unit_cost=("unit_cost", "last"),
            list_price=("list_price", "last"),
            launch_date=("launch_date", "last"),
        )
        .reset_index()
    )
    return agg.sort_values(["sku_id", "week_start"]).reset_index(drop=True)


def weekly_calendar(weekly: pd.DataFrame) -> pd.DataFrame:
    """One row per week with the calendar signals that are known ahead of
    time (promo, holiday) — same across every SKU, so just dedup down to
    the week level. Used to tell the model what's happening in the week
    it's forecasting, not just the week it's forecasting from."""
    return weekly.groupby("week_start")[["promo_flag", "is_holiday"]].max().reset_index()


def add_model_features(weekly: pd.DataFrame) -> pd.DataFrame:
    """Lag and rolling-window features, computed from each SKU's own
    history up to and including its own row. Nothing here looks ahead —
    every lag/rolling stat is shifted by at least one week first.

    Calendar/seasonality features for the week being FORECAST (not the
    week these lags are computed from) are added separately in model.py,
    per horizon step — the target week's promo/holiday/seasonality is
    what the model should condition on, not the anchor week's.
    """
    weekly = weekly.sort_values(["sku_id", "week_start"]).copy()
    g = weekly.groupby("sku_id")["units_sold"]

    for lag in (1, 2, 3, 4, 8, 52):
        weekly[f"lag_{lag}"] = g.shift(lag)

    shifted = g.shift(1)
    weekly["roll_mean_4"] = shifted.rolling(4).mean().reset_index(level=0, drop=True)
    weekly["roll_mean_8"] = shifted.rolling(8).mean().reset_index(level=0, drop=True)
    weekly["roll_std_4"] = shifted.rolling(4).std().reset_index(level=0, drop=True)

    weekly["weeks_since_launch"] = (
        (weekly["week_start"] - weekly["launch_date"]).dt.days / 7
    ).clip(lower=0)

    return weekly

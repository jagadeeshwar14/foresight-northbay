"""Deliverable D3 — gradient-boosted demand forecast, trained to beat the
seasonal-naive baseline on the same rolling-origin backtest.

Direct multi-horizon forecasting: one LightGBM model per horizon step
(h=1..8), trained on all SKU-weeks pooled together. Two kinds of features
go in:

  - anchor features: lags/rolling stats computed from history up to the
    forecast origin (the cutoff week) — what's true "now".
  - target features: promo/holiday/seasonality for the week being
    FORECAST, not the cutoff week. A retailer plans promos in advance, so
    knowing "week t+h is a promo week" is legitimate information at
    forecast time, not a leak — the leak would be using week t+h's actual
    SALES, which this never does.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from src.features import add_model_features, weekly_calendar
from src.metrics import wape, mape, bias

HORIZON_WEEKS = 8

ANCHOR_COLS = [
    "lag_1", "lag_2", "lag_3", "lag_4", "lag_8", "lag_52",
    "roll_mean_4", "roll_mean_8", "roll_std_4",
    "weeks_since_launch", "unit_cost", "list_price", "category",
]
TARGET_COLS = ["month_t", "sin_woy_t", "cos_woy_t", "promo_flag_t", "is_holiday_t"]
FEATURE_COLS = ANCHOR_COLS + TARGET_COLS

LGBM_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    verbosity=-1,
)


def _prep(weekly_features: pd.DataFrame) -> pd.DataFrame:
    df = weekly_features.copy()
    df["category"] = df["category"].astype("category")
    return df


def _target_week_features(week_start: pd.Series, h: int, wcal: pd.DataFrame) -> pd.DataFrame:
    """Calendar features for week_start + h weeks, looked up from the
    known promo/holiday calendar. Weeks outside the calendar's range
    (forecasting past the end of known history) default to no promo/
    holiday — the honest assumption when no promo calendar is on file."""
    target_week = week_start + pd.Timedelta(weeks=h)
    woy = target_week.dt.isocalendar().week.astype(int)

    out = pd.DataFrame({
        "target_week": target_week,
        "month_t": target_week.dt.month,
        "sin_woy_t": np.sin(2 * np.pi * woy / 52),
        "cos_woy_t": np.cos(2 * np.pi * woy / 52),
    })
    out = out.merge(
        wcal.rename(columns={"week_start": "target_week", "promo_flag": "promo_flag_t", "is_holiday": "is_holiday_t"}),
        on="target_week", how="left",
    )
    out[["promo_flag_t", "is_holiday_t"]] = out[["promo_flag_t", "is_holiday_t"]].fillna(0)
    return out.drop(columns="target_week")


def train_one_horizon(train_df: pd.DataFrame, h: int, wcal: pd.DataFrame) -> LGBMRegressor:
    target = train_df.groupby("sku_id")["units_sold"].shift(-h).to_numpy()
    rows = train_df[ANCHOR_COLS].reset_index(drop=True)
    rows = pd.concat([rows, _target_week_features(train_df["week_start"], h, wcal)], axis=1)
    rows["target"] = target

    rows = rows.dropna(subset=[c for c in FEATURE_COLS if c != "category"] + ["target"])
    model = LGBMRegressor(**LGBM_PARAMS)
    model.fit(rows[FEATURE_COLS], rows["target"], categorical_feature=["category"])
    return model


def train_all_horizons(train_df: pd.DataFrame, wcal: pd.DataFrame, horizon: int = HORIZON_WEEKS) -> dict[int, LGBMRegressor]:
    return {h: train_one_horizon(train_df, h, wcal) for h in range(1, horizon + 1)}


def predict_at_cutoff(
    models: dict[int, LGBMRegressor],
    weekly_features: pd.DataFrame,
    cutoff: pd.Timestamp,
    wcal: pd.DataFrame,
) -> dict[str, np.ndarray]:
    latest = weekly_features[weekly_features["week_start"] == cutoff].set_index("sku_id")
    anchor = latest[ANCHOR_COLS].copy()
    anchor["category"] = anchor["category"].astype("category")

    preds = {sku_id: [] for sku_id in latest.index}
    for h in sorted(models):
        tgt = _target_week_features(latest["week_start"], h, wcal)
        tgt.index = latest.index
        x = pd.concat([anchor, tgt], axis=1)[FEATURE_COLS]
        p = np.clip(models[h].predict(x), 0, None)
        for sku_id, val in zip(latest.index, p):
            preds[sku_id].append(val)

    return {sku_id: np.array(v) for sku_id, v in preds.items()}


def backtest_model(
    weekly: pd.DataFrame,
    horizon: int = HORIZON_WEEKS,
    n_folds: int = 4,
    fold_step_weeks: int = 8,
) -> pd.DataFrame:
    weekly_features = _prep(add_model_features(weekly))
    wcal = weekly_calendar(weekly)
    all_weeks = sorted(weekly["week_start"].unique())
    results = []

    for fold in range(n_folds):
        cutoff_idx = len(all_weeks) - 1 - horizon - fold * fold_step_weeks
        if cutoff_idx < 52:
            break
        cutoff = all_weeks[cutoff_idx]
        eval_weeks = all_weeks[cutoff_idx + 1: cutoff_idx + 1 + horizon]
        if len(eval_weeks) < horizon:
            continue

        train_df = weekly_features[weekly_features["week_start"] <= cutoff]
        models = train_all_horizons(train_df, wcal, horizon)
        preds_by_sku = predict_at_cutoff(models, weekly_features, cutoff, wcal)

        for sku_id, g in weekly.groupby("sku_id"):
            if sku_id not in preds_by_sku:
                continue
            g_actual = g.set_index("week_start")["units_sold"]
            if g_actual.loc[:cutoff].shape[0] < 8:
                continue
            actual = g_actual.reindex(eval_weeks).fillna(0).to_numpy()
            preds = preds_by_sku[sku_id]
            results.append(dict(
                fold=fold, cutoff=cutoff, sku_id=sku_id,
                wape=wape(actual, preds), mape=mape(actual, preds), bias=bias(actual, preds),
                total_actual=actual.sum(),
            ))

    return pd.DataFrame(results)


def train_production_models(weekly: pd.DataFrame, horizon: int = HORIZON_WEEKS):
    """Train on all available history — this is what the dashboard and
    scoring service actually serve, as opposed to the backtest above."""
    weekly_features = _prep(add_model_features(weekly))
    wcal = weekly_calendar(weekly)
    models = train_all_horizons(weekly_features, wcal, horizon)
    return models, weekly_features, wcal


def forecast_latest(weekly: pd.DataFrame, models, wcal, horizon: int = HORIZON_WEEKS) -> pd.DataFrame:
    weekly_features = _prep(add_model_features(weekly))
    last_week = weekly_features["week_start"].max()
    preds = predict_at_cutoff(models, weekly_features, last_week, wcal)

    rows = []
    for sku_id, arr in preds.items():
        for h, p in enumerate(arr, start=1):
            rows.append(dict(
                sku_id=sku_id,
                forecast_week=last_week + pd.Timedelta(weeks=h),
                horizon_step=h,
                forecast_units=round(float(p), 1),
            ))
    return pd.DataFrame(rows)

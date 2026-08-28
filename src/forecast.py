"""Demand forecasting: seasonal-naive baseline + rolling-origin backtest.

The gradient-boosted model gets added here in Week 3, evaluated with the
same backtest harness so the comparison to baseline is apples-to-apples.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from src.metrics import wape, mape, bias

HORIZON_WEEKS = 8


def seasonal_naive_predict(history: pd.Series, horizon: int = HORIZON_WEEKS) -> np.ndarray:
    """Forecast = demand in the same week 52 weeks ago. Falls back to the
    trailing 8-week mean for SKUs without a full year of history."""
    history = history.sort_index()
    n = len(history)
    preds = np.zeros(horizon)
    fallback = history.tail(8).mean() if n > 0 else 0.0

    for h in range(horizon):
        idx = n - 52 + h
        if 0 <= idx < n:
            preds[h] = history.iloc[idx]
        else:
            preds[h] = fallback if not np.isnan(fallback) else 0.0
    return preds


def rolling_origin_backtest(
    weekly: pd.DataFrame,
    predict_fn: Callable[[pd.DataFrame, str, pd.Timestamp, int], np.ndarray],
    horizon: int = HORIZON_WEEKS,
    n_folds: int = 4,
    fold_step_weeks: int = 8,
) -> pd.DataFrame:
    """Backtest a predict_fn(weekly, sku_id, cutoff, horizon) across
    several non-overlapping cutoff dates, each scored against the
    `horizon` weeks that actually follow it. Never a single random split.
    """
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

        for sku_id, g in weekly.groupby("sku_id"):
            g_actual = g.set_index("week_start")["units_sold"]
            if g_actual.loc[:cutoff].shape[0] < 8:
                continue
            actual = g_actual.reindex(eval_weeks).fillna(0).to_numpy()
            preds = predict_fn(weekly, sku_id, cutoff, horizon)
            results.append(
                dict(
                    fold=fold,
                    cutoff=cutoff,
                    sku_id=sku_id,
                    wape=wape(actual, preds),
                    mape=mape(actual, preds),
                    bias=bias(actual, preds),
                    total_actual=actual.sum(),
                )
            )

    return pd.DataFrame(results)


def seasonal_naive_predict_fn(weekly: pd.DataFrame, sku_id: str, cutoff: pd.Timestamp, horizon: int) -> np.ndarray:
    hist = weekly.loc[
        (weekly["sku_id"] == sku_id) & (weekly["week_start"] <= cutoff), ["week_start", "units_sold"]
    ].set_index("week_start")["units_sold"]
    return seasonal_naive_predict(hist, horizon)

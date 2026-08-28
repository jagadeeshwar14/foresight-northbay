"""Forecast accuracy metrics."""

import numpy as np


def wape(actual, forecast):
    """Weighted Absolute Percentage Error. Primary metric — robust to
    low-volume SKUs where MAPE blows up."""
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    denom = np.sum(np.abs(actual))
    if denom == 0:
        return np.nan
    return float(np.sum(np.abs(actual - forecast)) / denom)


def mape(actual, forecast):
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    mask = actual != 0
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.abs((actual[mask] - forecast[mask]) / actual[mask])))


def bias(actual, forecast):
    """Mean signed error. Positive = over-forecasting on average."""
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    return float(np.mean(forecast - actual))

"""Deliverable D6 — scoring service.

Serves the pre-computed forecast + risk score for a SKU, or a batch of
SKUs. Scoring is done offline (pipeline + notebooks) and this just serves
the result — standard for a weekly planning use case, keeps the API fast
and simple, no ML runtime needed here.

Run: uvicorn service.main:app --reload
Docs: http://localhost:8000/docs
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent

app = FastAPI(
    title="FORESIGHT Scoring Service",
    description="Forecast + stockout/overstock risk for NorthBay Living SKUs.",
    version="1.0",
)

_forecast: pd.DataFrame | None = None
_risk: pd.DataFrame | None = None


def _load():
    global _forecast, _risk
    if _forecast is None:
        _forecast = pd.read_csv(ROOT / "data" / "processed" / "forecast_latest.csv", parse_dates=["forecast_week"])
        _risk = pd.read_csv(ROOT / "data" / "processed" / "risk_scores.csv")
    return _forecast, _risk


class ForecastPoint(BaseModel):
    week: str
    forecast_units: float


class SkuScore(BaseModel):
    sku_id: str
    category: str
    forecast: list[ForecastPoint]
    stockout_risk: float
    overstock_risk: float
    quadrant: str
    recommended_action: str
    rupee_at_stake: float


class BatchRequest(BaseModel):
    sku_ids: list[str]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/score/{sku_id}", response_model=SkuScore)
def score_sku(sku_id: str):
    """Forecast + risk for one SKU. 404 if the SKU isn't in the catalogue."""
    forecast, risk = _load()

    risk_row = risk[risk["sku_id"] == sku_id]
    if risk_row.empty:
        raise HTTPException(status_code=404, detail=f"unknown sku_id: {sku_id}")

    fc = forecast[forecast["sku_id"] == sku_id].sort_values("horizon_step")
    r = risk_row.iloc[0]

    return SkuScore(
        sku_id=sku_id,
        category=r["category"],
        forecast=[
            ForecastPoint(week=row["forecast_week"].strftime("%Y-%m-%d"), forecast_units=row["forecast_units"])
            for _, row in fc.iterrows()
        ],
        stockout_risk=r["stockout_risk"],
        overstock_risk=r["overstock_risk"],
        quadrant=r["quadrant"],
        recommended_action=r["recommended_action"],
        rupee_at_stake=r["rupee_at_stake"],
    )


@app.post("/score/batch", response_model=list[SkuScore])
def score_batch(req: BatchRequest):
    """Same as /score/{sku_id} for a list of SKUs. Unknown SKUs are
    skipped, not errored — a partial batch result is more useful to a
    caller than the whole request failing over one typo."""
    results = []
    for sku_id in req.sku_ids:
        try:
            results.append(score_sku(sku_id))
        except HTTPException:
            continue
    return results

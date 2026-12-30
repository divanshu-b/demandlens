"""DemandLens API — FastAPI service.

Demo mode: if no trained model exists, one is trained on startup from
the reproducible synthetic dataset, so `docker compose up` / a bare
`uvicorn` run works immediately with zero setup.
In production the API also serves the built frontend (frontend/dist)
when present, so a single container is a complete deployable product.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .data import HOLIDAYS
from .features import FEATURES
from .train import ARTIFACTS, prediction_intervals, train_all

app = FastAPI(title="DemandLens", version="1.0.0",
              description="ML retail demand forecasting service")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_methods=["*"], allow_headers=["*"],
)

_state: dict = {}


def _load() -> dict:
    if "model" not in _state:
        model_path = ARTIFACTS / "model.joblib"
        if not model_path.exists():  # demo mode: train on first boot
            train_all()
        bundle = joblib.load(model_path)
        _state["model"] = bundle["model"]
        _state["history"] = pd.read_pickle(ARTIFACTS / "history.pkl")
        _state["report"] = json.loads((ARTIFACTS / "metrics.json").read_text())
        if "prediction_interval" not in _state["report"]:
            # Artifacts trained before intervals existed: calibrate from
            # the stored held-out series instead of forcing a retrain.
            _state["report"]["prediction_interval"] = prediction_intervals(
                _state["report"]["test_series"])
    return _state


class PredictRequest(BaseModel):
    sku: str
    date: str = Field(description="Forecast date, YYYY-MM-DD")
    price: float = Field(gt=0)
    promo: int = Field(default=0, ge=0, le=1)


@app.get("/health")
def health():
    s = _load()
    return {"status": "ok", "model": s["report"]["best_model"],
            "skus": s["report"]["skus"]}


@app.get("/metrics")
def get_metrics():
    r = _load()["report"]
    return {k: r[k] for k in ("best_model", "models", "feature_importance",
                              "train_rows", "test_rows", "cutoff", "skus",
                              "prediction_interval")}


@app.get("/series")
def series(sku: str | None = None):
    rows = _load()["report"]["test_series"]
    return [r for r in rows if sku is None or r["sku"] == sku]


@app.post("/predict")
def predict(req: PredictRequest):
    s = _load()
    hist = s["history"][s["history"]["sku"] == req.sku].sort_values("date")
    if hist.empty:
        raise HTTPException(404, f"unknown sku {req.sku}; known: {s['report']['skus']}")
    try:
        date = pd.Timestamp(req.date)
    except ValueError:
        raise HTTPException(422, "date must be YYYY-MM-DD")

    units = hist["units"].to_numpy(float)
    row = {
        "price": req.price, "promo": req.promo,
        "price_vs_sku_mean": req.price / hist["price"].mean(),
        "dow": date.dayofweek, "month": date.month, "dayofyear": date.dayofyear,
        "is_weekend": int(date.dayofweek >= 5),
        "is_holiday": int((date.month, date.day) in HOLIDAYS),
        "dow_sin": np.sin(2 * np.pi * date.dayofweek / 7),
        "dow_cos": np.cos(2 * np.pi * date.dayofweek / 7),
        "doy_sin": np.sin(2 * np.pi * date.dayofyear / 365.25),
        "doy_cos": np.cos(2 * np.pi * date.dayofyear / 365.25),
        "lag_1": units[-1], "lag_7": units[-7],
        "lag_14": units[-14], "lag_28": units[-28],
        "roll_mean_7": units[-7:].mean(), "roll_mean_28": units[-28:].mean(),
        "roll_std_7": units[-7:].std(ddof=1),
        "sku_mean_units": units.mean(),
    }
    X = pd.DataFrame([row])[FEATURES]
    pred = float(max(0.0, s["model"].predict(X)[0]))
    interval = s["report"]["prediction_interval"]
    factors = interval["by_sku"][req.sku]
    return {"sku": req.sku, "date": req.date, "price": req.price,
            "promo": req.promo, "predicted_units": round(pred, 1),
            "interval_level": interval["level"],
            "interval_lower_units": round(pred * factors["lower_factor"], 1),
            "interval_upper_units": round(pred * factors["upper_factor"], 1),
            "model": s["report"]["best_model"]}


# Production: serve the built dashboard from the same process/container.
_dist = Path(os.getenv("FRONTEND_DIST",
                       Path(__file__).resolve().parents[2] / "frontend" / "dist"))
if _dist.exists():
    app.mount("/", StaticFiles(directory=_dist, html=True), name="frontend")

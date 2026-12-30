"""Train and compare demand-forecasting models.

Models: seasonal-naive baseline (lag_7), Ridge, RandomForest,
HistGradientBoosting. Evaluation uses a strict time-based split —
the last 90 days are held out, never shuffled.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import generate
from .features import FEATURES, TARGET, add_features, time_split

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"


def prediction_intervals(series: list[dict], level: float = 0.8) -> dict:
    """Per-SKU empirical prediction interval from held-out residuals.

    Demand scales differ ~6x across SKUs, so absolute residual offsets
    would be far too wide for small SKUs and too narrow for large ones.
    Instead calibrate the ratio actual/predicted per SKU: the interval
    for a new forecast is [pred * p10(ratio), pred * p90(ratio)] for an
    80% interval. Calibration uses only the held-out test window, the
    same untouched data the headline metrics come from.
    """
    tail = (1 - level) / 2
    by_sku: dict[str, dict] = {}
    skus = sorted({r["sku"] for r in series})
    for sku in skus:
        rows = [r for r in series if r["sku"] == sku and r["predicted"] > 0]
        ratios = np.array([r["actual"] / r["predicted"] for r in rows])
        lower_f = float(np.quantile(ratios, tail))
        upper_f = float(np.quantile(ratios, 1 - tail))
        covered = float(np.mean((ratios >= lower_f) & (ratios <= upper_f)))
        by_sku[sku] = {
            "lower_factor": round(lower_f, 4),
            "upper_factor": round(upper_f, 4),
            "calibration_rows": len(rows),
            "calibration_coverage": round(covered, 3),
        }
    return {
        "level": level,
        "method": "per-SKU empirical ratio quantiles (actual/predicted) "
                  "on the held-out test window",
        "by_sku": by_sku,
    }


def metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {
        "mae": round(float(np.mean(np.abs(y_true - y_pred))), 2),
        "rmse": round(float(np.sqrt(np.mean((y_true - y_pred) ** 2))), 2),
        "mape_pct": round(
            float(np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1))) * 100), 2
        ),
    }


def train_all(seed: int = 42) -> dict:
    df = add_features(generate(seed=seed))
    train, test, cutoff = time_split(df, test_days=90)
    X_tr, y_tr = train[FEATURES], train[TARGET]
    X_te, y_te = test[FEATURES], test[TARGET]

    candidates = {
        "seasonal_naive_lag7": None,  # handled specially
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "random_forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=seed
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.06, max_depth=None,
            min_samples_leaf=10, random_state=seed,
        ),
    }

    results, fitted = {}, {}
    for name, model in candidates.items():
        if model is None:
            pred = test["lag_7"].to_numpy(float)
        else:
            model.fit(X_tr, y_tr)
            pred = np.maximum(0, model.predict(X_te))
            fitted[name] = model
        results[name] = metrics(y_te, pred)

    best_name = min(
        (n for n in results if n in fitted), key=lambda n: results[n]["mae"]
    )
    best = fitted[best_name]

    # Feature importance: native for RF; permutation-free fallback otherwise.
    if hasattr(best, "feature_importances_"):
        importance = [
            {"feature": f, "importance": round(float(v), 4)}
            for f, v in sorted(
                zip(FEATURES, best.feature_importances_),
                key=lambda x: -x[1],
            )
        ]
    else:
        from sklearn.inspection import permutation_importance

        pi = permutation_importance(
            best, X_te, y_te, n_repeats=5, random_state=seed, n_jobs=-1
        )
        importance = [
            {"feature": f, "importance": round(float(v), 4)}
            for f, v in sorted(
                zip(FEATURES, pi.importances_mean), key=lambda x: -x[1]
            )
        ]

    # Held-out series for the dashboard (all SKUs, test window).
    test_out = test[["date", "sku", TARGET]].copy()
    test_out["predicted"] = np.maximum(0, best.predict(X_te)).round(1)
    series = [
        {
            "date": str(r.date.date()),
            "sku": r.sku,
            "actual": int(getattr(r, TARGET)),
            "predicted": float(r.predicted),
        }
        for r in test_out.itertuples()
    ]

    report = {
        "best_model": best_name,
        "models": results,
        "feature_importance": importance,
        "train_rows": len(train),
        "test_rows": len(test),
        "cutoff": str(cutoff.date()),
        "test_series": series,
        "prediction_interval": prediction_intervals(series),
        "skus": sorted(df["sku"].unique().tolist()),
        "features": FEATURES,
    }

    ARTIFACTS.mkdir(exist_ok=True)
    joblib.dump({"model": best, "features": FEATURES}, ARTIFACTS / "model.joblib")
    # Keep recent history per SKU so /predict can build lag features.
    history = df.sort_values("date").groupby("sku").tail(60)
    history.to_pickle(ARTIFACTS / "history.pkl")
    (ARTIFACTS / "metrics.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    r = train_all()
    print(f"best: {r['best_model']}")
    for name, m in r["models"].items():
        print(f"  {name:26s} MAE={m['mae']:7.2f} RMSE={m['rmse']:7.2f} MAPE={m['mape_pct']:.2f}%")
    print(f"train={r['train_rows']} test={r['test_rows']} cutoff={r['cutoff']}")

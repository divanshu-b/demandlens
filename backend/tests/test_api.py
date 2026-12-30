from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert len(r.json()["skus"]) == 5


def test_metrics_shape():
    r = client.get("/metrics")
    assert r.status_code == 200
    body = r.json()
    assert body["best_model"] in body["models"]
    for m in body["models"].values():
        assert {"mae", "rmse", "mape_pct"} <= m.keys()
    # ML model must beat the seasonal-naive baseline on MAE
    assert body["models"][body["best_model"]]["mae"] < \
        body["models"]["seasonal_naive_lag7"]["mae"]


def test_predict_and_promo_lift():
    base = {"sku": "SKU-1003", "date": "2026-01-05", "price": 249.0, "promo": 0}
    r = client.post("/predict", json=base)
    assert r.status_code == 200
    assert r.json()["predicted_units"] > 0

    promo = client.post("/predict", json={**base, "price": 199.0, "promo": 1})
    assert promo.json()["predicted_units"] > r.json()["predicted_units"]


def test_predict_unknown_sku_404():
    r = client.post("/predict", json={
        "sku": "NOPE", "date": "2026-01-05", "price": 100.0, "promo": 0})
    assert r.status_code == 404


def test_series_filter():
    r = client.get("/series", params={"sku": "SKU-1001"})
    assert r.status_code == 200
    rows = r.json()
    assert rows and all(x["sku"] == "SKU-1001" for x in rows)
    assert {"date", "actual", "predicted"} <= rows[0].keys()


def test_predict_interval_brackets_forecast():
    r = client.post("/predict", json={
        "sku": "SKU-1003", "date": "2026-01-05", "price": 249.0, "promo": 0})
    assert r.status_code == 200
    body = r.json()
    assert body["interval_level"] == 0.8
    assert 0 <= body["interval_lower_units"] < body["predicted_units"]
    assert body["predicted_units"] < body["interval_upper_units"]


def test_metrics_prediction_interval_calibration():
    body = client.get("/metrics").json()
    interval = body["prediction_interval"]
    assert interval["level"] == 0.8
    assert set(interval["by_sku"]) == set(body["skus"])
    for sku, f in interval["by_sku"].items():
        assert 0 < f["lower_factor"] < 1 < f["upper_factor"], sku
        assert f["calibration_rows"] == 90
        # 80% interval calibrated on these rows: coverage near 0.8,
        # not degenerate (0 or 1 would mean broken quantiles).
        assert 0.7 <= f["calibration_coverage"] <= 0.9, sku

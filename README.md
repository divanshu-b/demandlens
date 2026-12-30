# DemandLens — ML Demand Forecasting

A full-stack ML product that forecasts daily retail demand per product,
with honest time-based evaluation and a what-if pricing simulator.
Built by [Divanshu Bansal](https://github.com/divanshu-b).

**Try it in one command** (demo mode: pre-trained model + sample data,
nothing to configure):

```bash
docker compose up --build
# open http://localhost:8000
```

## What it does

- Generates a reproducible synthetic retail dataset (5 SKUs, 900 days:
  trend, weekly/yearly seasonality, price elasticity, promotions,
  holiday spikes, log-normal noise — fixed seed, same data everywhere)
- Engineers leakage-safe features: lags (1/7/14/28d), rolling means/std,
  calendar + cyclical encodings, promo flag, price vs SKU mean
- Trains and compares 4 models on a **strict time-based split**
  (last 90 days held out, never shuffled)
- Serves the best model via FastAPI and a React dashboard:
  actual-vs-predicted chart, model comparison, feature importance,
  and a what-if form (change price / toggle promo → forecast with an
  80% prediction interval calibrated per SKU on held-out residuals)

## Demo snapshot

![DemandLens held-out forecast for SKU-1003: actual vs predicted daily units over the last 90 days](docs/demo-snapshot.svg)

Generated from the real held-out series in `metrics.json` by
`backend/scripts/make_demo_snapshot.py` — every plotted point is a
measured test-window value, not a mock-up.

## Architecture

```mermaid
flowchart LR
    subgraph data["Data & ML (Python)"]
        G[Synthetic generator<br/>seed=42] --> F[Feature engineering<br/>lags · rolling · calendar]
        F --> T[Train & compare<br/>naive · Ridge · RF · HistGB]
        T --> M[(model.joblib<br/>metrics.json)]
    end
    subgraph serve["Serving (single container)"]
        M --> API[FastAPI<br/>/predict /metrics /series /health]
        API --> UI[React + TypeScript dashboard<br/>served by the API]
    end
    U[User] --> UI
    UI -->|what-if price/promo| API
```

## Results (real measured run)

Held-out last 90 days · train 3,910 rows · test 450 rows · cutoff 2025-03-20

| Model | MAE | RMSE | MAPE |
|---|---|---|---|
| Seasonal naive (lag-7) | 67.55 | 137.15 | 22.19% |
| Ridge | 37.74 | 77.26 | 13.71% |
| Random Forest | 31.77 | 54.02 | 12.13% |
| **HistGradientBoosting** | **28.81** | **46.29** | **11.21%** |

Prediction intervals: per-SKU empirical ratio quantiles
(actual/predicted, p10–p90 on the held-out window), so the 80%
interval scales with each SKU's demand level. Example — SKU-1003 at
₹199 with promo: **420.7 units, 80% interval 374.8–513.7**.

Top features (permutation importance): `roll_mean_28`,
`price_vs_sku_mean`, `sku_mean_units`, `promo`, `lag_1`.

> Raw price is deliberately **not** a feature: it acts as a SKU
> identifier and breaks what-if pricing. Price relative to the SKU's
> own mean carries the elasticity signal and generalises.

## API

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Status, active model, known SKUs |
| GET | `/metrics` | Per-model MAE/RMSE/MAPE, feature importance, split info |
| GET | `/series?sku=SKU-1003` | Held-out actual vs predicted series |
| POST | `/predict` | `{"sku","date","price","promo"}` → `predicted_units` + 80% interval |
| GET | `/docs` | Interactive OpenAPI docs |

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"sku":"SKU-1003","date":"2026-01-05","price":199,"promo":1}'
```

## Run it

### Option 1 — Docker (recommended, demo-ready)

```bash
docker compose up --build        # dashboard + API on :8000
PORT=9000 docker compose up      # custom port (see .env.example)
```

The image trains the demo model at build time, so the container starts
instantly with a working product. One container serves both the API
and the built frontend.

### Option 2 — Local dev

```bash
# Backend
cd backend
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m app.train                 # train + evaluate
.venv/bin/uvicorn app.main:app --reload      # API on :8000
.venv/bin/python -m pytest tests/ -q         # 10 tests

# Frontend (separate terminal)
cd frontend && npm install && npm run dev    # dashboard on :5173
```

No trained model? The API trains one on first boot (demo mode), so a
bare `uvicorn app.main:app` also works immediately.

Regenerate the dataset as CSV: `python -m scripts.generate_data data/sales.csv`

### Deploy

Any container host works — it's a single image listening on `$PORT`:

- **Render / Railway / Fly.io**: point the service at this repo's
  `Dockerfile`, set no env vars (or copy `.env.example`), deploy.
- **VPS**: `docker compose up -d --build` behind your reverse proxy.
- **Split hosting**: build `frontend/` to any static host with
  `VITE_API_URL=https://your-api…`, run the API container separately,
  and set `CORS_ORIGINS` on the API to your frontend origin.

## Design decisions

- **Time-based split only.** Random splits leak future demand patterns
  into training and flatter the metrics; the last 90 days are untouched.
- **Leakage-safe features.** Every lag/rolling/expanding feature is
  shifted; a unit test asserts `lag_1` equals yesterday's actual units.
- **Baseline first.** Seasonal-naive is the bar; ML models must beat it
  (a test enforces this) — 22.2% → 11.2% MAPE is the honest gain.
- **Demo mode.** Pre-trained at image build / auto-trained on first
  boot, so anyone can try the product in one command.
- **Single-container production.** FastAPI serves the built React app;
  no CORS or multi-service wiring needed for the common case.

## Limitations & roadmap

- Synthetic data: patterns are realistic but cleaner than real retail
  (no stockouts, returns, or competitor effects).
- `/predict` builds lag features from the most recent history, so it
  forecasts "a day like the requested date, given recent demand" —
  multi-step recursive forecasting is future work.
- Tree models plateau outside the training price range; extreme
  what-if prices saturate instead of extrapolating elasticity.
- Roadmap: real-data CSV upload + retraining endpoint, per-SKU
  models, drift monitoring. (Prediction intervals shipped: empirical
  per-SKU ratio quantiles; quantile regression would model interval
  width as a function of the features instead.)

## Tech

Python · scikit-learn · pandas · FastAPI · React · TypeScript · Vite ·
Recharts · Docker · GitHub Actions

## License

MIT © Divanshu Bansal

// In production the API serves this app, so calls are same-origin.
// In dev, Vite proxies /api -> localhost:8000. VITE_API_URL overrides both.
const BASE = (import.meta.env.VITE_API_URL as string | undefined)
  ?? (import.meta.env.DEV ? "/api" : "");

export interface ModelMetrics { mae: number; rmse: number; mape_pct: number }
export interface Metrics {
  best_model: string;
  models: Record<string, ModelMetrics>;
  feature_importance: { feature: string; importance: number }[];
  train_rows: number; test_rows: number; cutoff: string; skus: string[];
}
export interface SeriesPoint { date: string; sku: string; actual: number; predicted: number }
export interface Prediction {
  sku: string; date: string; price: number; promo: number;
  predicted_units: number; model: string;
  interval_level: number;
  interval_lower_units: number; interval_upper_units: number;
}

async function get<T>(path: string): Promise<T> {
  const r = await fetch(`${BASE}${path}`);
  if (!r.ok) throw new Error(`${path} -> ${r.status}`);
  return r.json() as Promise<T>;
}

export const fetchMetrics = () => get<Metrics>("/metrics");
export const fetchSeries = (sku: string) =>
  get<SeriesPoint[]>(`/series?sku=${encodeURIComponent(sku)}`);

export async function predict(body: {
  sku: string; date: string; price: number; promo: number;
}): Promise<Prediction> {
  const r = await fetch(`${BASE}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(`predict -> ${r.status}: ${await r.text()}`);
  return r.json() as Promise<Prediction>;
}

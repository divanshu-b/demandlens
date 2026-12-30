import { useEffect, useState } from "react";
import {
  Bar, BarChart, CartesianGrid, Legend, Line, LineChart,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import {
  fetchMetrics, fetchSeries, predict,
  type Metrics, type Prediction, type SeriesPoint,
} from "./api";

export default function App() {
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [series, setSeries] = useState<SeriesPoint[]>([]);
  const [sku, setSku] = useState("SKU-1003");
  const [error, setError] = useState("");
  const [form, setForm] = useState({ date: "2026-01-05", price: "249", promo: false });
  const [result, setResult] = useState<Prediction | null>(null);
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(true);

  const friendly = (e: unknown) =>
    e instanceof TypeError
      ? "Could not reach the DemandLens API. Check the backend is running, then reload."
      : String(e).replace(/^Error: /, "");

  useEffect(() => {
    fetchMetrics().then(setMetrics)
      .catch((e) => setError(friendly(e)))
      .finally(() => setLoading(false));
  }, []);
  useEffect(() => {
    fetchSeries(sku).then(setSeries).catch((e) => setError(friendly(e)));
  }, [sku]);

  async function onPredict(e: React.FormEvent) {
    e.preventDefault();
    const price = Number(form.price);
    if (!form.date) { setError("Please choose a forecast date."); setResult(null); return; }
    if (!form.price || !Number.isFinite(price) || price <= 0) {
      setError("Price must be a number greater than 0."); setResult(null); return;
    }
    setBusy(true); setError("");
    try {
      setResult(await predict({
        sku, date: form.date, price,
        promo: form.promo ? 1 : 0,
      }));
    } catch (err) { setError(friendly(err)); setResult(null); }
    finally { setBusy(false); }
  }

  const importance = (metrics?.feature_importance ?? []).slice(0, 8);

  return (
    <>
      <header>
        <h1>DemandLens</h1>
        <p>ML retail demand forecasting — time-based evaluation, what-if pricing.
          {metrics && <> Best model: <b>{metrics.best_model}</b>,
            held-out MAPE {metrics.models[metrics.best_model].mape_pct}%.</>}</p>
      </header>
      <main>
        {error && <div className="card error" role="alert">{error}</div>}
        {loading && <div className="card muted" role="status">Loading model metrics…</div>}

        <section className="card">
          <h2>Actual vs predicted (held-out last 90 days)</h2>
          <label style={{ maxWidth: 220, marginBottom: 12 }}>Product
            <select value={sku} onChange={(e) => setSku(e.target.value)}>
              {(metrics?.skus ?? [sku]).map((s) => <option key={s}>{s}</option>)}
            </select>
          </label>
          <ResponsiveContainer width="100%" height={320}>
            <LineChart data={series}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="date" tick={{ fontSize: 11 }} minTickGap={40} />
              <YAxis />
              <Tooltip /><Legend />
              <Line type="monotone" dataKey="actual" stroke="#123332" dot={false} isAnimationActive={false} />
              <Line type="monotone" dataKey="predicted" stroke="#e07a2f" dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </section>

        <div className="grid">
          <section className="card">
            <h2>Model comparison (time-based split)</h2>
            <table>
              <thead><tr><th>Model</th><th>MAE</th><th>RMSE</th><th>MAPE</th></tr></thead>
              <tbody>
                {metrics && Object.entries(metrics.models).map(([name, m]) => (
                  <tr key={name} className={name === metrics.best_model ? "best" : ""}>
                    <td>{name}</td><td>{m.mae}</td><td>{m.rmse}</td><td>{m.mape_pct}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {!metrics && !loading && <p className="muted">No model metrics available.</p>}
            {metrics && <p className="muted">Train {metrics.train_rows} rows ·
              test {metrics.test_rows} rows · cutoff {metrics.cutoff}</p>}
          </section>

          <section className="card">
            <h2>Feature importance</h2>
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={importance} layout="vertical">
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis type="number" />
                <YAxis type="category" dataKey="feature" width={130}
                       tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="importance" fill="#177e5a" isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </section>
        </div>

        <section className="card">
          <h2>What-if forecast</h2>
          <form onSubmit={onPredict}>
            <label>Product
              <select value={sku} onChange={(e) => setSku(e.target.value)}>
                {(metrics?.skus ?? [sku]).map((s) => <option key={s}>{s}</option>)}
              </select>
            </label>
            <label>Date
              <input type="date" required value={form.date}
                     onChange={(e) => setForm({ ...form, date: e.target.value })} />
            </label>
            <label>Price (₹)
              <input type="number" min="1" step="any" required value={form.price}
                     onChange={(e) => setForm({ ...form, price: e.target.value })} />
            </label>
            <label className="checkbox">
              <input type="checkbox" checked={form.promo}
                     onChange={(e) => setForm({ ...form, promo: e.target.checked })} />
              Promotion running
            </label>
            <button disabled={busy}>{busy ? "Forecasting…" : "Forecast demand"}</button>
          </form>
          {result && (
            <p><span className="result">{result.predicted_units} units</span>{" "}
              <span className="muted">predicted for {result.sku} on {result.date}{" "}
              at ₹{result.price}{result.promo ? " with promo" : ""} ({result.model})</span><br />
              <span className="muted">{Math.round(result.interval_level * 100)}% prediction
              interval: <b>{result.interval_lower_units}–{result.interval_upper_units} units</b>{" "}
              (per-SKU ratio quantiles calibrated on the held-out window)</span></p>
          )}
        </section>
      </main>
    </>
  );
}

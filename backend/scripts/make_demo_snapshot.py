"""Generate docs/demo-snapshot.svg from the real held-out test series.

An SVG (text) snapshot renders on GitHub and travels through text-only
push routes that binary PNG screenshots cannot. Every number plotted
comes from backend/artifacts/metrics.json — nothing is hand-drawn.
Run after training: python -m scripts.make_demo_snapshot
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
report = json.loads((ROOT / "backend/artifacts/metrics.json").read_text())
sku = "SKU-1003"
rows = [r for r in report["test_series"] if r["sku"] == sku]
best = report["best_model"]
m = report["models"][best]
naive = report["models"]["seasonal_naive_lag7"]

W, H, X0, Y0, X1, Y1 = 880, 380, 56, 120, 844, 320
lo = min(min(r["actual"], r["predicted"]) for r in rows)
hi = max(max(r["actual"], r["predicted"]) for r in rows)
pad = (hi - lo) * 0.08
lo, hi = lo - pad, hi + pad


def pts(key):
    return " ".join(
        f"{X0 + i * (X1 - X0) / (len(rows) - 1):.1f},"
        f"{Y1 - (r[key] - lo) / (hi - lo) * (Y1 - Y0):.1f}"
        for i, r in enumerate(rows))


svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Segoe UI, Helvetica, Arial, sans-serif">
  <rect width="{W}" height="{H}" rx="14" fill="#123332"/>
  <text x="36" y="46" font-size="25" font-weight="700" fill="#ffffff">DemandLens — held-out forecast, {sku}</text>
  <text x="36" y="74" font-size="14" fill="#b7d8d2">Actual vs predicted daily units, last 90 days (never trained on) · best model: {best}</text>
  <text x="36" y="98" font-size="14" fill="#b7d8d2">MAPE {m["mape_pct"]}% vs seasonal-naive {naive["mape_pct"]}% · MAE {m["mae"]} · train {report["train_rows"]} rows · cutoff {report["cutoff"]}</text>
  <rect x="{X0-16}" y="{Y0-14}" width="{X1-X0+32}" height="{Y1-Y0+44}" rx="10" fill="#ffffff"/>
  <polyline points="{pts("actual")}" fill="none" stroke="#123332" stroke-width="2"/>
  <polyline points="{pts("predicted")}" fill="none" stroke="#e07a2f" stroke-width="2"/>
  <text x="{X0}" y="{Y1+26}" font-size="12" fill="#123332">— actual</text>
  <text x="{X0+90}" y="{Y1+26}" font-size="12" fill="#e07a2f">— predicted</text>
  <text x="{X1-150}" y="{Y1+26}" font-size="12" fill="#5b6b7a">{rows[0]["date"]} → {rows[-1]["date"]}</text>
</svg>
'''
out = ROOT / "docs/demo-snapshot.svg"
out.parent.mkdir(exist_ok=True)
out.write_text(svg)
print(f"wrote {out} ({len(svg)} bytes, {len(rows)} points)")

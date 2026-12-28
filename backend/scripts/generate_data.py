"""Generate the reproducible synthetic dataset as CSV.

Usage: python -m scripts.generate_data [output.csv]
Fixed seed (42) — same data on every machine, every run.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.data import generate  # noqa: E402

if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/sales.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df = generate(seed=42)
    df.to_csv(out, index=False)
    print(f"wrote {len(df)} rows -> {out}")

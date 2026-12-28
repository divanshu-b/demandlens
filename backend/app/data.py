"""Synthetic-but-realistic retail demand data generation.

Generates daily unit sales for a small catalogue of products with:
trend, weekly + yearly seasonality, price elasticity, promotions,
holiday spikes and noise. Fully reproducible via a fixed seed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PRODUCTS = [
    # sku, base_demand, base_price, elasticity, promo_lift
    ("SKU-1001", 120.0, 499.0, -1.2, 0.45),
    ("SKU-1002", 80.0, 899.0, -0.9, 0.35),
    ("SKU-1003", 200.0, 249.0, -1.5, 0.60),
    ("SKU-1004", 45.0, 1499.0, -0.7, 0.30),
    ("SKU-1005", 150.0, 349.0, -1.1, 0.50),
]

HOLIDAYS = {(1, 1), (1, 26), (8, 15), (10, 2), (12, 25), (12, 31)}


def generate(start: str = "2023-01-01", days: int = 900, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start, periods=days, freq="D")
    frames: list[pd.DataFrame] = []

    for sku, base, base_price, elasticity, promo_lift in PRODUCTS:
        t = np.arange(days)
        trend = 1.0 + 0.00035 * t
        weekly = 1.0 + 0.18 * np.sin(2 * np.pi * dates.dayofweek / 7.0)
        yearly = 1.0 + 0.22 * np.sin(2 * np.pi * (dates.dayofyear - 30) / 365.25)
        weekend = np.where(dates.dayofweek >= 5, 1.25, 1.0)

        # Price wanders around base; promos are random ~12% of days.
        price_walk = np.cumsum(rng.normal(0, 0.004, days))
        price = base_price * np.exp(price_walk)
        promo = (rng.random(days) < 0.12).astype(int)
        price = np.where(promo == 1, price * rng.uniform(0.75, 0.9, days), price)

        price_effect = (price / base_price) ** elasticity
        promo_effect = 1.0 + promo * promo_lift
        holiday = np.array(
            [1.6 if (d.month, d.day) in HOLIDAYS else 1.0 for d in dates]
        )
        noise = rng.lognormal(mean=0.0, sigma=0.12, size=days)

        demand = (
            base * trend * weekly * yearly * weekend
            * price_effect * promo_effect * holiday * noise
        )
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "sku": sku,
                    "price": np.round(price, 2),
                    "promo": promo,
                    "units": np.maximum(0, np.round(demand)).astype(int),
                }
            )
        )

    df = pd.concat(frames, ignore_index=True).sort_values(["sku", "date"])
    return df.reset_index(drop=True)


if __name__ == "__main__":
    out = generate()
    print(out.head())
    print(f"{len(out)} rows, {out['sku'].nunique()} SKUs, "
          f"{out['date'].min().date()} -> {out['date'].max().date()}")

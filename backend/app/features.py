"""Feature engineering for demand forecasting.

All lag/rolling features are computed per-SKU and shifted so that a
row's features only ever use information available before that day —
no target leakage.
"""
from __future__ import annotations

import pandas as pd

FEATURES = [
    # NOTE: raw price is deliberately excluded — it acts as a SKU
    # identifier and breaks what-if pricing. The ratio to the SKU's
    # own mean price carries the elasticity signal instead.
    "promo", "price_vs_sku_mean",
    "dow", "month", "dayofyear", "is_weekend", "is_holiday",
    "dow_sin", "dow_cos", "doy_sin", "doy_cos",
    "lag_1", "lag_7", "lag_14", "lag_28",
    "roll_mean_7", "roll_mean_28", "roll_std_7",
    "sku_mean_units",
]
TARGET = "units"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    import numpy as np

    from .data import HOLIDAYS

    df = df.sort_values(["sku", "date"]).copy()
    df["date"] = pd.to_datetime(df["date"])

    df["dow"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["dayofyear"] = df["date"].dt.dayofyear
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["is_holiday"] = df["date"].apply(
        lambda d: int((d.month, d.day) in HOLIDAYS)
    )
    df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7)
    df["doy_sin"] = np.sin(2 * np.pi * df["dayofyear"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["dayofyear"] / 365.25)

    g = df.groupby("sku", group_keys=False)
    df["sku_mean_units"] = g[TARGET].transform(
        lambda s: s.shift(1).expanding().mean()
    )
    df["price_vs_sku_mean"] = df["price"] / g["price"].transform(
        lambda s: s.shift(1).expanding().mean()
    )
    for lag in (1, 7, 14, 28):
        df[f"lag_{lag}"] = g[TARGET].shift(lag)
    shifted = g[TARGET].shift(1)
    df["roll_mean_7"] = shifted.groupby(df["sku"]).transform(
        lambda s: s.rolling(7).mean()
    )
    df["roll_mean_28"] = shifted.groupby(df["sku"]).transform(
        lambda s: s.rolling(28).mean()
    )
    df["roll_std_7"] = shifted.groupby(df["sku"]).transform(
        lambda s: s.rolling(7).std()
    )

    return df.dropna(subset=FEATURES).reset_index(drop=True)


def time_split(df: pd.DataFrame, test_days: int = 90):
    """Split by time: last `test_days` calendar days are the test set."""
    cutoff = df["date"].max() - pd.Timedelta(days=test_days)
    train = df[df["date"] <= cutoff].reset_index(drop=True)
    test = df[df["date"] > cutoff].reset_index(drop=True)
    return train, test, cutoff

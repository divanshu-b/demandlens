import pandas as pd

from app.data import generate
from app.features import FEATURES, add_features, time_split


def test_generate_is_reproducible():
    a, b = generate(seed=42), generate(seed=42)
    pd.testing.assert_frame_equal(a, b)
    assert a["sku"].nunique() == 5
    assert (a["units"] >= 0).all()


def test_features_have_no_leakage_and_no_nans():
    df = add_features(generate(days=200))
    assert df[FEATURES].isna().sum().sum() == 0
    # lag_1 must equal the previous day's units for the same SKU
    raw = generate(days=200).sort_values(["sku", "date"])
    merged = df.merge(raw, on=["sku", "date"], suffixes=("", "_raw"))
    sku = merged[merged["sku"] == "SKU-1001"].reset_index(drop=True)
    assert (sku["lag_1"].iloc[1:] == sku["units"].iloc[:-1].values).all()


def test_time_split_is_chronological():
    df = add_features(generate(days=300))
    train, test, cutoff = time_split(df, test_days=90)
    assert train["date"].max() <= cutoff < test["date"].min()
    assert len(test) > 0 and len(train) > len(test)

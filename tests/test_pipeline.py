"""Smoke & invariant tests for the freight_rate package."""
from __future__ import annotations

import numpy as np
import pandas as pd

from freight_rate.data import clean, daily_market
from freight_rate.features import LOAD_FEATURES, build_load_features, calendar_features


def test_clean_fixes_negative_weight_and_imputes_market_index() -> None:
    df = pd.DataFrame(
        {
            "date": ["2025-01-01", "2025-01-01", "2025-01-02"],
            "weight": [-30000.0, np.nan, 47500.0],
            "market_index": [0.95, np.nan, 1.05],
            "quote_signal": [2.1, 2.0, 2.2],
        }
    )
    daily = daily_market(df)
    out = clean(df, daily)
    assert out.loc[0, "weight"] == 30000.0
    assert out.loc[0, "weight_negative"] == 1
    assert np.isnan(out.loc[1, "weight"])
    assert out.loc[1, "weight_missing"] == 1
    assert np.isclose(out.loc[1, "market_index"], 0.95)
    assert out.loc[1, "market_index_missing"] == 1


def test_load_features_exclude_leaky_and_temporal_columns() -> None:
    assert "quote_signal" not in LOAD_FEATURES
    assert "log_market_index" not in LOAD_FEATURES
    assert "date" not in LOAD_FEATURES


def test_calendar_features_normalized_doq_bounds() -> None:
    # Span Q1 (90d), Q2 (91d), Q3 (92d), Q4 (92d)
    dates = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    cal = calendar_features(dates, pd.Timestamp("2025-01-01"))
    assert cal["doq_frac"].min() == 0.0
    assert cal["doq_frac"].max() == 1.0
    assert (cal["doq_frac"] >= 0.0).all() and (cal["doq_frac"] <= 1.0).all()

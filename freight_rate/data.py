"""Loading and cleaning of the raw CSV files."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import WEIGHT_MAX, WEIGHT_MIN, data_file


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (train, validation, template, december) frames with parsed dates."""
    train = pd.read_csv(data_file("train_test.csv"), parse_dates=["date"])
    validation = pd.read_csv(data_file("validation.csv"), parse_dates=["date"])
    template = pd.read_csv(data_file("validation_predictions_template.csv"))
    december = pd.read_csv(data_file("december_chart_inputs.csv"))
    return train, validation, template, december


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    """Lookup table city -> (lat, lon). Coordinates are constant per city in the data."""
    parts = []
    for frame in frames:
        for side in ("pickup", "delivery"):
            cols = [side, f"{side}_lat", f"{side}_lon"]
            if set(cols).issubset(frame.columns):
                parts.append(frame[cols].set_axis(["city", "lat", "lon"], axis=1))
    coords = pd.concat(parts).dropna().drop_duplicates("city").set_index("city")
    return coords


def daily_market(*frames: pd.DataFrame) -> pd.DataFrame:
    """Daily mean of the market signals across every load (labels are never used).

    Used both as a feature (the day's market level) and to impute missing
    per-load market_index values.
    """
    stacked = pd.concat([f[["date", "market_index", "quote_signal"]] for f in frames])
    stacked["date"] = pd.to_datetime(stacked["date"])
    daily = stacked.groupby("date").agg(
        market_index_day=("market_index", "mean"),
        quote_signal_day=("quote_signal", "mean"),
    )
    return daily


def clean(frame: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """Fix data-quality issues in the load features.

    * weight: negative values are sign-flipped duplicates of the positive
      distribution, so take abs(); implausible / missing values -> NaN and
      imputed later by the model pipeline (equipment median); flags kept.
    * market_index: missing for ~0.8% of loads -> impute with that day's mean.
    """
    out = frame.copy()
    out["date"] = pd.to_datetime(out["date"])
    weight = pd.to_numeric(out["weight"], errors="coerce")
    out["weight_missing"] = weight.isna().astype(int)
    out["weight_negative"] = (weight < 0).astype(int)
    weight = weight.abs()
    weight = weight.where((weight >= WEIGHT_MIN) & (weight <= WEIGHT_MAX))
    out["weight"] = weight

    out = out.join(daily, on="date")
    out["market_index_missing"] = out["market_index"].isna().astype(int)
    out["market_index"] = out["market_index"].fillna(out["market_index_day"])
    return out


def december_frame(december: pd.DataFrame, coords: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """Build model-ready rows for the fixed December chart lane.

    The chart file only carries lane, distance, equipment, weight and date.
    Lat/lon come from the city lookup; the per-load market signals are set to
    that day's average across all validation loads (the observed market on
    that date).
    """
    out = december.drop(columns=["predicted_rate"], errors="ignore").copy()
    out["date"] = pd.to_datetime(out["date"])
    for side in ("pickup", "delivery"):
        out[f"{side}_lat"] = out[side].map(coords["lat"])
        out[f"{side}_lon"] = out[side].map(coords["lon"])
    days = daily.reindex(out["date"])
    out["market_index"] = days["market_index_day"].to_numpy()
    out["quote_signal"] = days["quote_signal_day"].to_numpy()
    if out[["pickup_lat", "delivery_lat", "market_index"]].isna().any().any():
        raise ValueError("December rows could not be fully populated from the lookup tables")
    return out


def haversine_miles(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(h))

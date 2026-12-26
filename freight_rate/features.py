"""Feature engineering for the two-stage freight rate model.

Two cleanly separated feature groups match the two stages of the model:

* Static load features (Stage 1 LightGBM): haul geometry, coordinates,
  equipment, and cleaned weight. Deliberately excludes:
    1. ``quote_signal`` -- a regime-switching trap feature (r = +0.99 in
       months 1-3/6/9, r = -0.99 in months 4-5/7/10, pure random noise in
       month 8 and both validation months Nov-Dec).
    2. Date/calendar fields and ``market_index`` -- ``market_index`` carries
       a strong seasonal wave that correlates with time in Jan-Jun, causing
       greedy trees to steal slope from the secular trend and mis-extrapolate
       when ``market_index`` swings in Jul-Dec.
* Market & calendar features (Stage 2 parametric OLS): linear ``market_index``
  (plus ``market_index * log_distance`` pass-through), secular daily trend ``t``,
  equipment-specific normalized quarter-end B-splines ``doq_frac in [0, 1]``,
  and day-of-week effects.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import WEIGHT_CAP
from .data import haversine_miles

EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]

LOAD_FEATURES = [
    "log_distance",
    "great_circle",
    "circuity",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "delta_lat",
    "delta_lon",
    "equipment_code",
    "weight",
    "weight_missing",
    "weight_at_cap",
]
CATEGORICAL = ["equipment_code"]


def build_load_features(
    frame: pd.DataFrame,
    *,
    include_market_index: bool = False,
    include_quote_signal: bool = False,
) -> pd.DataFrame:
    """Build Stage-1 load features (static by default; flags exist for ablations)."""
    df = frame
    feats = pd.DataFrame(index=df.index)
    feats["log_distance"] = np.log(df["distance"].clip(lower=1.0))
    feats["great_circle"] = haversine_miles(
        df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"]
    )
    feats["circuity"] = df["distance"] / feats["great_circle"].clip(lower=1.0)
    for col in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
        feats[col] = df[col]
    feats["delta_lat"] = df["delivery_lat"] - df["pickup_lat"]
    feats["delta_lon"] = df["delivery_lon"] - df["pickup_lon"]

    feats["equipment_code"] = pd.Categorical(df["equipment"], categories=EQUIPMENT).codes
    feats["weight"] = df["weight"]
    feats["weight_missing"] = df["weight"].isna().astype(int)
    feats["weight_at_cap"] = (df["weight"] >= WEIGHT_CAP - 1.0).astype(int)

    cols = list(LOAD_FEATURES)
    if include_market_index:
        feats["log_market_index"] = np.log(df["market_index"])
        cols.append("log_market_index")
    if include_quote_signal:
        feats["quote_signal"] = df["quote_signal"]
        cols.append("quote_signal")
    return feats[cols]


def calendar_features(
    dates,
    origin: pd.Timestamp,
    *,
    equipment=None,
    market_index=None,
    distance=None,
) -> pd.DataFrame:
    """Date, market, and equipment features for the parametric Stage-2 level model."""
    dates_idx = pd.DatetimeIndex(pd.to_datetime(dates))
    q_start = dates_idx.to_period("Q").start_time
    q_end = dates_idx.to_period("Q").end_time.normalize()
    doq = (dates_idx - q_start).days.astype(float)
    q_len = (q_end - q_start).days.astype(float)
    out = pd.DataFrame(
        {
            "t": (dates_idx - origin).days.astype(float),
            "doq": doq,
            "doq_frac": doq / q_len,
            "dow": dates_idx.dayofweek,
        }
    )
    if equipment is not None:
        out["equipment"] = np.asarray(equipment)
    if market_index is not None:
        out["mi"] = np.asarray(market_index, dtype=float)
    if distance is not None:
        out["log_dist"] = np.log(np.clip(np.asarray(distance, dtype=float), 1.0, None))
    return out

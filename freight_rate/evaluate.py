"""Validation utilities: expanding-window temporal backtests, cold-start city test, adversarial validation."""
from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .config import RANDOM_STATE, TARGET
from .features import CATEGORICAL, build_load_features
from .model import FreightRateModel, flag_label_outliers

# Expanding-window folds, each forecasting the 2 months that follow the
# training window -- matching the real task (train Jan-Oct, score Nov-Dec).
BACKTEST_FOLDS = [
    ("2025-04-30", "2025-05-01", "2025-06-30"),
    ("2025-06-30", "2025-07-01", "2025-08-31"),
    ("2025-07-31", "2025-08-01", "2025-09-30"),  # months 2-3 of Q3 + M8 quote_signal noise
    ("2025-08-31", "2025-09-01", "2025-10-31"),
]


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    actual = np.asarray(actual, float)
    predicted = np.asarray(predicted, float)
    err = predicted - actual
    ape = np.abs(err) / actual
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAPE_%": float(100 * np.mean(ape)),
        "MedianAPE_%": float(100 * np.median(ape)),
        "Bias_%": float(100 * np.mean(err / actual)),
    }


# ---------------------------------------------------------------- baselines
class EquipmentRPMBaseline:
    """Median rate-per-mile by equipment and distance band, times distance."""

    bands = [0, 250, 500, 1000, 1500, 2000, 10_000]

    def fit(self, frame, **_kwargs):
        rpm = frame[TARGET] / frame["distance"]
        band = pd.cut(frame["distance"], self.bands)
        self.table_ = rpm.groupby([frame["equipment"], band], observed=True).median()
        return self

    def predict(self, frame):
        band = pd.cut(frame["distance"], self.bands)
        keys = list(zip(frame["equipment"], band))
        return self.table_.reindex(keys).to_numpy() * frame["distance"].to_numpy()


class LogLinearBaseline:
    """Outlier-trimmed OLS on log(rate per mile) with main load & market drivers."""

    formula = "y ~ np.log(distance) + I(np.log(distance)**2) + C(equipment) + w + market_index + C(dow)"

    def _prep(self, frame):
        return pd.DataFrame(
            {
                "distance": frame["distance"],
                "equipment": frame["equipment"],
                "w": frame["weight"].fillna(self.w_med_),
                "market_index": frame["market_index"],
                "dow": pd.to_datetime(frame["date"]).dt.dayofweek,
            }
        )

    def fit(self, frame, **_kwargs):
        self.w_med_ = float(frame["weight"].median())
        data = self._prep(frame)
        data["y"] = np.log(frame[TARGET] / frame["distance"]).to_numpy()
        first = smf.ols(self.formula, data=data).fit()
        keep = np.abs(first.resid) < 0.405
        self.model_ = smf.ols(self.formula, data=data[keep]).fit()
        return self

    def predict(self, frame):
        return np.exp(self.model_.predict(self._prep(frame))).to_numpy() * frame["distance"].to_numpy()


# ---------------------------------------------------------------- backtests
@dataclass
class Candidate:
    name: str
    factory: callable


def default_candidates() -> list[Candidate]:
    """Baselines and step-by-step ablations culminating in the final model."""
    return [
        Candidate("Equipment RPM Baseline", lambda: EquipmentRPMBaseline()),
        Candidate("Log-Linear OLS Baseline", lambda: LogLinearBaseline()),
        Candidate(
            "LGBM + quote_signal (Trap)",
            lambda: FreightRateModel(seeds=(0,), level_mode="coupled_trend", include_quote_signal=True),
        ),
        Candidate(
            "LGBM Load-Only (No Level)",
            lambda: FreightRateModel(seeds=(0,), level_mode="none"),
        ),
        Candidate(
            "LGBM Coupled MI + Trend",
            lambda: FreightRateModel(seeds=(0,), level_mode="coupled_trend"),
        ),
        Candidate(
            "LGBM Decomposed + Flat Level",
            lambda: FreightRateModel(seeds=(0,), level_mode="flat"),
        ),
        Candidate(
            "Final: Decomposed LGBM + OLS",
            lambda: FreightRateModel(seeds=(0, 1, 2), level_mode="unified"),
        ),
    ]


def run_backtest(
    frame: pd.DataFrame,
    candidates: list[Candidate],
    clean_mask: pd.Series,
) -> pd.DataFrame:
    """Score each candidate on every 2-month expanding-window fold.

    Outlier screening is fit strictly inside each fold's training window to
    prevent any leakage from future months.
    """
    rows = []
    for train_end, test_start, test_end in BACKTEST_FOLDS:
        train = frame[frame["date"] <= train_end].reset_index(drop=True)
        train_outliers = flag_label_outliers(train)
        test_sel = (frame["date"] >= test_start) & (frame["date"] <= test_end)
        test = frame[test_sel]
        test_clean = clean_mask[test_sel].to_numpy()
        fold_label = f"{test_start[:7]}..{test_end[:7]}"
        train_window = f"2025-01..{train_end[:7]}"
        for cand in candidates:
            model = cand.factory()
            if isinstance(model, FreightRateModel):
                model.fit(train, precomputed_outlier_mask=train_outliers)
            else:
                model.fit(train)
            pred = model.predict(test)
            for subset, mask in (("clean", test_clean), ("all", np.ones(len(test), bool))):
                rows.append(
                    {
                        "fold": fold_label,
                        "train_window": train_window,
                        "model": cand.name,
                        "labels": subset,
                        **metrics(test[TARGET].to_numpy()[mask], pred[mask]),
                    }
                )
    return pd.DataFrame(rows)


def cold_start_city_test(
    frame: pd.DataFrame,
    clean_mask: pd.Series,
    n_cities: int = 8,
    repeats: int = 3,
) -> pd.DataFrame:
    """Hold out every load touching a random set of 8 cities, train on the rest.

    Validation contains 8 cities never seen in training (12.1% of rows);
    this directly estimates generalization to unseen origin/destination cities.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    cities = np.array(sorted(set(frame["pickup"]) | set(frame["delivery"])))
    rows = []
    for rep in range(repeats):
        held = set(rng.choice(cities, n_cities, replace=False))
        touches = frame["pickup"].isin(held) | frame["delivery"].isin(held)
        train = frame[~touches].reset_index(drop=True)
        test = frame[touches & clean_mask]
        model = FreightRateModel(seeds=(0,), level_mode="unified").fit(train)
        rows.append(
            {
                "repeat": rep,
                "held_out_cities": n_cities,
                "held_out_rows": len(test),
                **metrics(test[TARGET].to_numpy(), model.predict(test)),
            }
        )
    return pd.DataFrame(rows)


def adversarial_validation(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    include_market_index: bool = True,
) -> dict:
    """Can a classifier tell training loads from validation loads?

    Excludes dates and ``quote_signal``; reports ROC-AUC and gain share.
    Running with and without ``market_index`` separates the expected seasonal
    market swing from static load-mix stationarity.
    """
    X = pd.concat(
        [
            build_load_features(train, include_market_index=include_market_index),
            build_load_features(validation, include_market_index=include_market_index),
        ],
        ignore_index=True,
    )
    cols = list(X.columns)
    y = np.r_[np.zeros(len(train)), np.ones(len(validation))]
    oof = np.zeros(len(y))
    params = dict(n_estimators=250, learning_rate=0.05, num_leaves=31, n_jobs=-1, random_state=RANDOM_STATE, verbose=-1)
    for fit_idx, pred_idx in StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE).split(X, y):
        clf = lgb.LGBMClassifier(**params).fit(X.iloc[fit_idx], y[fit_idx], categorical_feature=CATEGORICAL)
        oof[pred_idx] = clf.predict_proba(X.iloc[pred_idx])[:, 1]
    clf = lgb.LGBMClassifier(**params).fit(X, y, categorical_feature=CATEGORICAL)
    importance = pd.Series(clf.booster_.feature_importance("gain"), index=cols).sort_values(ascending=False)
    importance = importance / importance.sum()
    return {"auc": float(roc_auc_score(y, oof)), "importance": importance}

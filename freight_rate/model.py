"""Two-stage freight rate model.

    log(posted_rate / distance) = f_LGBM(static load & geo) + g_OLS(market_index, date, equipment)

* Stage 1 (``f_LGBM``): multi-seed LightGBM ensemble on strictly time-invariant
  load features (haul geometry, origin/destination coordinates, equipment, and
  cleaned weight).  Both ``quote_signal`` (a regime-switching trap that turns
  into random noise in Month 8 and Nov-Dec) and ``market_index`` (whose seasonal
  wave correlates with time in Jan-Jun) are excluded from Stage 1 so greedy
  trees cannot steal slope from the secular trend or overfit noise.
* Stage 2 (``g_OLS``): backfitted parametric model on linear ``market_index``,
  secular daily trend ``t``, equipment-specific normalized quarter-end splines
  ``bs(doq_frac, df=6, bounds=[0, 1])``, and day-of-week effects.

Corrupted target labels (rates 2-5x off; 1.41% of rows) are flagged with an
out-of-fold Huber screen and excluded before fitting.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.model_selection import KFold

from .config import OUTLIER_LOG_THRESHOLD, RANDOM_STATE, TARGET
from .features import CATEGORICAL, LOAD_FEATURES, build_load_features, calendar_features

LGB_PARAMS = dict(
    objective="regression",
    learning_rate=0.03,
    n_estimators=1200,
    num_leaves=31,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    n_jobs=-1,
    verbose=-1,
)

UNIFIED_FORMULAS = {
    "unified": "r ~ mi + t + C(equipment) * bs(doq_frac, df=6, lower_bound=0, upper_bound=1) + C(dow)",
    "flat": "r ~ mi + C(equipment) * bs(doq_frac, df=6, lower_bound=0, upper_bound=1) + C(dow)",
}
COUPLED_FORMULA = "level ~ t + bs(doq_frac, df=6, lower_bound=0, upper_bound=1) + C(dow)"


def log_rpm(frame: pd.DataFrame) -> pd.Series:
    return np.log(frame[TARGET] / frame["distance"])


def _lgb(seed: int, **overrides) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(**{**LGB_PARAMS, **overrides, "random_state": seed})


def flag_label_outliers(
    frame: pd.DataFrame,
    n_splits: int = 5,
    threshold: float = OUTLIER_LOG_THRESHOLD,
    return_residuals: bool = False,
) -> pd.Series | tuple[pd.Series, np.ndarray]:
    """Boolean mask of rows whose label disagrees wildly with an out-of-fold Huber screen."""
    X = build_load_features(frame, include_market_index=True, include_quote_signal=False)
    X["doy"] = pd.to_datetime(frame["date"]).dt.dayofyear
    y = log_rpm(frame).to_numpy()
    oof = np.zeros(len(frame))
    for fit_idx, pred_idx in KFold(n_splits, shuffle=True, random_state=RANDOM_STATE).split(X):
        model = _lgb(
            RANDOM_STATE,
            objective="huber",
            alpha=0.15,
            n_estimators=300,
            learning_rate=0.08,
        )
        model.fit(X.iloc[fit_idx], y[fit_idx], categorical_feature=CATEGORICAL)
        oof[pred_idx] = model.predict(X.iloc[pred_idx])
    abs_resid = np.abs(y - oof)
    mask = pd.Series(abs_resid > threshold, index=frame.index, name="label_outlier")
    if return_residuals:
        return mask, abs_resid
    return mask


@dataclass
class FreightRateModel:
    seeds: tuple[int, ...] = (0, 1, 2)
    remove_outliers: bool = True
    level_mode: str = "unified"  # "unified" | "flat" | "coupled_trend" | "none"
    include_quote_signal: bool = False
    backfit_iterations: int = 2
    params: dict = field(default_factory=dict)

    models_: list = field(default_factory=list, init=False)
    feature_names_: list[str] = field(default_factory=list, init=False)
    level_model_: object = field(default=None, init=False)
    daily_level_: pd.DataFrame | None = field(default=None, init=False)
    outlier_mask_: pd.Series | None = field(default=None, init=False)
    origin_: pd.Timestamp | None = field(default=None, init=False)

    def _build_X(self, frame: pd.DataFrame) -> pd.DataFrame:
        include_mi = self.level_mode in ("coupled_trend", "none")
        return build_load_features(
            frame,
            include_market_index=include_mi,
            include_quote_signal=self.include_quote_signal,
        )

    # ------------------------------------------------------------------ fit
    def fit(
        self,
        frame: pd.DataFrame,
        *,
        precomputed_outlier_mask: pd.Series | np.ndarray | None = None,
    ) -> "FreightRateModel":
        frame = frame.reset_index(drop=True)
        if self.remove_outliers:
            if precomputed_outlier_mask is not None:
                mask = np.asarray(precomputed_outlier_mask, dtype=bool)
                self.outlier_mask_ = pd.Series(mask, index=frame.index, name="label_outlier")
            else:
                self.outlier_mask_ = flag_label_outliers(frame)
            frame = frame.loc[~self.outlier_mask_.to_numpy()].reset_index(drop=True)

        X = self._build_X(frame)
        self.feature_names_ = list(X.columns)
        y = log_rpm(frame).to_numpy()
        dates = pd.to_datetime(frame["date"])
        self.origin_ = pd.Timestamp("2025-01-01")

        if self.level_mode in ("unified", "flat"):
            s2 = calendar_features(
                dates,
                self.origin_,
                equipment=frame["equipment"],
                market_index=frame["market_index"],
            )
            formula = UNIFIED_FORMULAS[self.level_mode]
            s2["r"] = y
            self.level_model_ = smf.ols(formula, data=s2).fit()
            offset = np.asarray(self.level_model_.predict(s2))

            for _ in range(self.backfit_iterations):
                self.models_ = [
                    _lgb(s, **self.params).fit(X, y - offset, categorical_feature=CATEGORICAL)
                    for s in self.seeds
                ]
                pred_load = self._load_predict(X)
                s2["r"] = y - pred_load
                self.level_model_ = smf.ols(formula, data=s2).fit()
                offset = np.asarray(self.level_model_.predict(s2))

            # Store observed pure calendar offset per (date, equipment) holding mi = 1.0
            beta_mi = float(self.level_model_.params["mi"])
            cal_obs = pd.Series(y - self._load_predict(X) - beta_mi * (frame["market_index"].to_numpy() - 1.0))
            grp = cal_obs.groupby([dates, frame["equipment"]]).agg(["mean", "size"]).reset_index()
            grp.columns = ["date", "equipment", "level", "n"]
            self.daily_level_ = grp
            return self

        if self.level_mode == "none":
            self.models_ = [
                _lgb(s, **self.params).fit(X, y, categorical_feature=CATEGORICAL)
                for s in self.seeds
            ]
            self.level_model_ = None
            return self

        if self.level_mode == "coupled_trend":
            offset = np.zeros(len(frame))
            for _ in range(self.backfit_iterations + 1):
                self.models_ = [
                    _lgb(s, **self.params).fit(X, y - offset, categorical_feature=CATEGORICAL)
                    for s in self.seeds
                ]
                residual = pd.Series(y - self._load_predict(X), index=frame.index)
                daily = residual.groupby(dates).agg(["mean", "size"])
                offset = dates.map(daily["mean"]).to_numpy()
            cal = calendar_features(daily.index, self.origin_)
            cal["level"] = daily["mean"].to_numpy()
            cal["n"] = daily["size"].to_numpy()
            self.daily_level_ = cal
            self.level_model_ = smf.wls(COUPLED_FORMULA, data=cal, weights=cal["n"]).fit()
            return self

        raise ValueError(f"Unknown level_mode: {self.level_mode}")

    # -------------------------------------------------------------- predict
    def _load_predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.mean([m.predict(X) for m in self.models_], axis=0)

    def calendar_level(self, dates, equipment=None) -> np.ndarray:
        """Pure calendar log-RPM offset evaluated at neutral market_index = 1.0."""
        if self.level_model_ is None:
            return np.zeros(len(dates))
        cal = calendar_features(
            dates,
            self.origin_,
            equipment=equipment,
            market_index=np.ones(len(dates), dtype=float),
        )
        return np.asarray(self.level_model_.predict(cal))

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        X = self._build_X(frame)
        log_pred = self._load_predict(X)
        if self.level_mode in ("unified", "flat"):
            s2 = calendar_features(
                frame["date"],
                self.origin_,
                equipment=frame["equipment"],
                market_index=frame["market_index"],
            )
            log_pred = log_pred + np.asarray(self.level_model_.predict(s2))
        elif self.level_mode == "coupled_trend":
            cal = calendar_features(frame["date"], self.origin_)
            log_pred = log_pred + np.asarray(self.level_model_.predict(cal))
        return np.exp(log_pred) * frame["distance"].to_numpy()

    def feature_importance(self) -> pd.Series:
        gain = np.mean([m.booster_.feature_importance("gain") for m in self.models_], axis=0)
        return pd.Series(gain, index=self.feature_names_).sort_values(ascending=False)

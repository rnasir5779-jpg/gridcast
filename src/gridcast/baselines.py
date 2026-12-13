"""Baselines: persistence, seasonal naive and XGBoost."""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb

from .features import xgb_feature_cols


def persistence(df: pd.DataFrame) -> pd.Series:
    """Same hour yesterday."""
    return df["load"].shift(24)


def seasonal_naive(df: pd.DataFrame) -> pd.Series:
    """Same hour last week."""
    return df["load"].shift(168)


def fit_xgboost(df: pd.DataFrame, train: pd.Series, val: pd.Series, cfg: dict, weather: str):
    cols = xgb_feature_cols(cfg["features"]["load_lags_h"], weather)
    # PMTD is undefined on day 1 of each month. XGBoost handles missing values natively,
    # so those hours are kept (same as the LSTM, which forecasts every day).
    required = [c for c in cols if c != "pmtd_issue"]
    ok = df["load_valid"].astype(bool) & df[required].notna().all(axis=1)
    tr, va = train & ok, val & ok
    p = cfg["xgboost"]
    model = xgb.XGBRegressor(
        n_estimators=p["n_estimators"],
        learning_rate=p["learning_rate"],
        max_depth=p["max_depth"],
        subsample=p["subsample"],
        colsample_bytree=p["colsample_bytree"],
        early_stopping_rounds=p["early_stopping_rounds"],
        random_state=cfg["seed"],
        n_jobs=-1,
    )
    model.fit(df.loc[tr, cols], df.loc[tr, "load"], eval_set=[(df.loc[va, cols], df.loc[va, "load"])], verbose=False)
    pred = pd.Series(np.nan, index=df.index)
    has = df[required].notna().all(axis=1)
    pred[has] = model.predict(df.loc[has, cols])
    importance = pd.Series(model.feature_importances_, index=cols).sort_values(ascending=False)
    return pred, model, importance

"""Features and labels, all computed as of the forecast issue time.

Forecast setup: a forecast is issued at 00:00 Pacific Standard Time (UTC-8) for the
24 hours of that day. For an hour h in [0, 23] of day D, a load lag of k >= 24 hours
points to time D + h - k <= D - 1 h, which is before the issue time. All rolling
statistics and PMTD are therefore computed from data the forecaster already had.
"""
from __future__ import annotations

import holidays
import numpy as np
import pandas as pd


def add_time_index(df: pd.DataFrame, day_tz: str) -> pd.DataFrame:
    df = df.copy()
    local = df.index.tz_convert(day_tz)
    df["day"] = local.tz_localize(None).normalize()
    df["hour"] = local.hour
    df["dow"] = local.dayofweek
    df["month"] = local.month
    df["dom"] = local.day
    df["ym"] = local.year * 100 + local.month
    doy = local.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7)
    years = range(local.year.min(), local.year.max() + 1)
    hol = holidays.US(years=years)
    df["holiday"] = df["day"].dt.date.map(lambda d: d in hol).astype(int)
    df["weekend"] = (df["dow"] >= 5).astype(int)
    return df


def add_peak_columns(df: pd.DataFrame) -> pd.DataFrame:
    """PMTD at issue time, running PMTD, new-peak label and monthly-peak flag."""
    df = df.copy()
    daily_max = df.groupby("day")["load"].max()
    ym_of_day = df.groupby("day")["ym"].first()
    # max over earlier days of the same month (NaN on day 1)
    pmtd_issue = daily_max.groupby(ym_of_day).transform(lambda s: s.cummax().ffill().shift(1))
    df["pmtd_issue"] = df["day"].map(pmtd_issue)
    # running max over earlier hours of the same month (for labels only)
    df["pmtd_running"] = df.groupby("ym")["load"].transform(lambda s: s.cummax().ffill().shift(1))
    df["new_peak"] = (df["load"] > df["pmtd_running"]).astype(int)
    df.loc[df["load"].isna(), "new_peak"] = 0
    month_max_idx = df.groupby("ym")["load"].idxmax()
    df["monthly_peak"] = 0
    df.loc[month_max_idx.dropna().tolist(), "monthly_peak"] = 1
    return df


def add_weather_features(df: pd.DataFrame, cfg: dict, rng: np.random.Generator) -> pd.DataFrame:
    """Observed temperature features and a forecast-like noisy version.

    Day-ahead temperature forecast error is correlated within a day, so the noise is a
    per-day bias plus a smaller hourly term; total standard deviation = sigma.
    """
    f = cfg["features"]
    df = df.copy()
    sigma = f["forecast_temp_noise_f"]
    days = df["day"].unique()
    bias = pd.Series(rng.normal(0, sigma * 0.8, len(days)), index=days)
    noise = df["day"].map(bias).to_numpy() + rng.normal(0, sigma * 0.6, len(df))
    df["temp_obs"] = df["temp_inland"]
    df["temp_fc"] = df["temp_inland"] + noise
    for kind in ("obs", "fc"):
        t = df[f"temp_{kind}"]
        df[f"cdh_{kind}"] = (t - f["cdh_base_f"]).clip(lower=0)
        df[f"hdh_{kind}"] = (f["hdh_base_f"] - t).clip(lower=0)
        # daily max of the day being forecast (known from the day-ahead forecast)
        df[f"tmax_{kind}"] = df.groupby("day")[f"temp_{kind}"].transform("max")
    return df


def add_load_features(df: pd.DataFrame, lags: list[int]) -> pd.DataFrame:
    df = df.copy()
    for k in lags:
        assert k >= 24, "lags below 24 h would leak data after the issue time"
        df[f"lag_{k}"] = df["load"].shift(k)
    past = df["load"].shift(24)
    df["roll24_mean"] = past.rolling(24, min_periods=20).mean()
    df["roll24_max"] = past.rolling(24, min_periods=20).max()
    # same hour, mean of the last 7 days (all >= 24 h old)
    df["same_hour_7d"] = sum(df["load"].shift(24 * i) for i in range(1, 8)) / 7
    return df


CALENDAR = ["hour", "dow", "month", "dom", "doy_sin", "doy_cos", "holiday", "weekend"]


def xgb_feature_cols(lags: list[int], weather: str) -> list[str]:
    load = [f"lag_{k}" for k in lags] + ["roll24_mean", "roll24_max", "same_hour_7d", "pmtd_issue"]
    wx = [f"temp_{weather}", f"cdh_{weather}", f"hdh_{weather}", f"tmax_{weather}"]
    return load + CALENDAR + wx


def build_frame(df_clean: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rng = np.random.default_rng(cfg["seed"])
    f = cfg["features"]
    df = add_time_index(df_clean, f["day_tz"])
    df = add_peak_columns(df)
    df = add_weather_features(df, cfg, rng)
    df = add_load_features(df, f["load_lags_h"])
    return df


def split_mask(df: pd.DataFrame, cfg: dict, name: str) -> pd.Series:
    start, end = cfg["split"][name]
    return (df["day"] >= pd.Timestamp(start)) & (df["day"] <= pd.Timestamp(end))

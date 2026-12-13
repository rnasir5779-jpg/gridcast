"""Load the raw CAISO + weather CSV, put it on a clean hourly UTC grid, and clean it.

Steps (report Sec. III-B):
  1. Parse timestamps in their source time zone and convert to UTC. Nonexistent
     (spring-forward) and ambiguous (fall-back) local hours become missing and are
     filled by step 4, so the UTC grid has exactly one row per hour.
  2. Flag one-hour load spikes (jump up > spike_up_mw, then down > spike_down_mw).
  3. Treat zero runs longer than zero_run_missing_h as missing (meter dropouts).
  4. Linearly interpolate gaps of <= max_interp_gap_h hours; longer gaps stay NaN
     and are masked out of training and evaluation.
  5. Set weather values inside stuck (flat) runs longer than 24 h to missing,
     interpolate short gaps, and build the load-weighted inland temperature.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import resolve


def _run_lengths(mask: pd.Series) -> pd.Series:
    """Length of the consecutive True run each element belongs to (0 where False)."""
    grp = (mask != mask.shift()).cumsum()
    lengths = mask.groupby(grp).transform("size")
    return lengths.where(mask, 0)


def read_raw(cfg: dict) -> pd.DataFrame:
    d = cfg["data"]
    df = pd.read_csv(resolve(cfg, d["path"]))
    needed = [d["timestamp_col"], d["load_col"], *d["inland_temp_cols"], *d["coastal_temp_cols"]]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise KeyError(
            f"Columns {missing} not found in {d['path']}. Edit the 'data' block of "
            f"config.yaml. Available columns: {list(df.columns)}"
        )
    ts = pd.to_datetime(df[d["timestamp_col"]])
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize(d["timestamp_tz"], ambiguous="NaT", nonexistent="NaT")
    df.index = ts.dt.tz_convert("UTC")
    df = df[df.index.notna()]
    df = df[~df.index.duplicated(keep="first")].sort_index()
    cols = {d["load_col"]: "load"}
    df = df.rename(columns=cols)[["load", *d["inland_temp_cols"], *d["coastal_temp_cols"]]]
    df = df.apply(pd.to_numeric, errors="coerce")
    full = pd.date_range(df.index.min(), df.index.max(), freq="h", tz="UTC")
    return df.reindex(full)


def flag_spikes(load: pd.Series, up: float, down: float) -> pd.Series:
    jump_in = load.diff()
    jump_out = load.shift(-1) - load
    return (jump_in > up) & (jump_out < -down)


def clean(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    c, d = cfg["cleaning"], cfg["data"]
    df = df.copy()
    report = {"hours": len(df), "missing_load_raw": int(df["load"].isna().sum())}

    spikes = flag_spikes(df["load"], c["spike_up_mw"], c["spike_down_mw"])
    report["spikes"] = int(spikes.sum())
    df.loc[spikes, "load"] = np.nan

    zeros = df["load"].eq(0)
    long_zero = _run_lengths(zeros) > c["zero_run_missing_h"]
    report["zero_run_hours"] = int(long_zero.sum())
    df.loc[long_zero, "load"] = np.nan

    gap = c["max_interp_gap_h"]
    na = df["load"].isna()
    run = _run_lengths(na)
    interp = df["load"].interpolate(method="time", limit_area="inside")
    df["load"] = df["load"].where(~(na & (run <= gap)), interp)
    df["load_valid"] = df["load"].notna()
    report["missing_load_after"] = int((~df["load_valid"]).sum())

    # Weather: values inside a stuck (flat) run longer than 24 h are set to missing,
    # then short gaps are interpolated.
    temp_cols = [*d["inland_temp_cols"], *d["coastal_temp_cols"]]
    stuck = {}
    for col in temp_cols:
        flat = df[col].diff().eq(0)
        run = _run_lengths(flat)
        bad = run > 24
        # include the first value of each flat run
        bad = bad | bad.shift(-1, fill_value=False)
        stuck[col] = int(bad.sum())
        df.loc[bad, col] = np.nan
        df[col] = df[col].interpolate(method="time", limit=6, limit_area="inside")
    report["stuck_weather_hours"] = stuck

    # Load-weighted inland temperature; weights are renormalised over the stations
    # that are available in each hour.
    w = pd.Series(d["inland_weights"], index=d["inland_temp_cols"], dtype=float)
    temps = df[d["inland_temp_cols"]]
    avail = temps.notna().mul(w, axis=1)
    df["temp_inland"] = temps.fillna(0).mul(w, axis=1).sum(axis=1) / avail.sum(axis=1).replace(0, np.nan)
    df["temp_inland"] = df["temp_inland"].interpolate(method="time", limit_area="inside").bfill().ffill()
    df["temp_coastal"] = df[d["coastal_temp_cols"]].mean(axis=1)
    return df, report

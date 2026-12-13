"""Correctness tests: leakage, labels, cleaning and the evaluation rules.

Run with:  pytest -q
They use a small synthetic series, so they take a few seconds and need no data download.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gridcast.config import load_config  # noqa: E402
from gridcast.data import clean, flag_spikes  # noqa: E402
from gridcast.evaluate import alerts, demand_charge  # noqa: E402
from gridcast.features import build_frame, xgb_feature_cols  # noqa: E402


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _toy(cfg, days=60, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-06-01 08:00", periods=24 * days, freq="h", tz="UTC")
    h = idx.tz_convert("Etc/GMT+8").hour
    load = 25000 + 4000 * np.sin(2 * np.pi * (h - 12) / 24) + rng.normal(0, 300, len(idx))
    df = pd.DataFrame({"load": load}, index=idx)
    for c in cfg["data"]["inland_temp_cols"] + cfg["data"]["coastal_temp_cols"]:
        df[c] = 70 + 15 * np.sin(2 * np.pi * (h - 9) / 24) + rng.normal(0, 1, len(idx))
    return df


def test_features_do_not_use_future_load(cfg):
    """Changing the load on day D must not change any feature on day D."""
    raw = _toy(cfg)
    base, _ = clean(raw, cfg)
    f0 = build_frame(base, cfg)
    target_day = f0["day"].unique()[40]
    on_day = f0["day"] == target_day
    changed = base.copy()
    changed.loc[on_day.to_numpy(), "load"] *= 1.5
    f1 = build_frame(changed, cfg)
    cols = xgb_feature_cols(cfg["features"]["load_lags_h"], "fc")
    pd.testing.assert_frame_equal(f0.loc[on_day, cols], f1.loc[on_day, cols])


def test_pmtd_issue_is_known_at_midnight(cfg):
    base, _ = clean(_toy(cfg), cfg)
    f = build_frame(base, cfg)
    for day, g in f.groupby("day"):
        if g["dom"].iat[0] == 1:
            assert g["pmtd_issue"].isna().all()
            continue
        earlier = f[(f["ym"] == g["ym"].iat[0]) & (f["day"] < day)]["load"].max()
        assert np.isclose(g["pmtd_issue"].iat[0], earlier)
        assert g["pmtd_issue"].nunique() == 1  # constant within the forecast day


def test_new_peak_label(cfg):
    base, _ = clean(_toy(cfg), cfg)
    f = build_frame(base, cfg)
    for ym, g in f.groupby("ym"):
        running = g["load"].cummax().shift(1)
        expect = (g["load"] > running).astype(int)
        assert (expect.iloc[1:] == g["new_peak"].iloc[1:]).all()
        assert g["monthly_peak"].sum() == 1


def test_spike_flag_and_cleaning(cfg):
    raw = _toy(cfg)
    t = raw.index[500]
    raw.loc[t, "load"] += 6000
    raw.iloc[700:702, 0] = np.nan      # short gap -> interpolated
    raw.iloc[900:910, 0] = np.nan      # long gap -> stays missing
    assert flag_spikes(raw["load"], 3000, 2000)[t]
    out, rep = clean(raw, cfg)
    assert rep["spikes"] >= 1
    assert out["load"].iloc[700:702].notna().all()
    assert out["load"].iloc[900:910].isna().all()
    assert not out["load_valid"].iloc[900:910].any()


def test_dst_local_timestamps_give_full_utc_grid(cfg, tmp_path):
    idx = pd.date_range("2022-03-12", "2022-03-15", freq="h", tz="America/Los_Angeles").tz_localize(None)
    df = pd.DataFrame({"timestamp": idx, cfg["data"]["load_col"]: 20000.0})
    for c in cfg["data"]["inland_temp_cols"] + cfg["data"]["coastal_temp_cols"]:
        df[c] = 60.0
    p = tmp_path / "toy.csv"
    df.to_csv(p, index=False)
    from gridcast.data import read_raw
    c2 = {**cfg, "data": {**cfg["data"], "path": str(p)}}
    out = read_raw(c2)
    assert (out.index.to_series().diff().dropna() == pd.Timedelta("1h")).all()


def test_alert_and_demand_charge_rules(cfg):
    day = pd.Timestamp("2023-07-10")
    ev = pd.DataFrame({
        "load": [100.0, 120.0, 90.0], "pred": [95.0, 118.0, 80.0], "pmtd_issue": [110.0] * 3,
        "load_valid": True, "day": day, "ym": 202307, "dom": 10, "new_peak": [0, 1, 0], "monthly_peak": [0, 1, 0],
    })
    a = alerts(ev, thr=0.0)
    assert a.tolist() == [False, True, False]
    res = demand_charge(ev, a, cfg, scale=1.0)
    rate, shave, c = (cfg["evaluation"][k] for k in ("demand_rate_per_kw", "shave_fraction", "cost_per_alert_hour"))
    assert np.isclose(res["bill_no_action"], 120 * rate)
    assert np.isclose(res["bill"], max(100, 120 * (1 - shave), 90) * rate + c)

"""Generate a synthetic CAISO-like hourly file with the same layout as the real one.

Used only to test the pipeline end to end when the real data is not available.
It reproduces the main patterns from the Phase 3 EDA (evening peaks, temperature
hockey stick, spring midday solar dip, holidays) and plants the same quality issues
(DST gap/duplicate, a one-hour spike, a stuck coastal sensor). Results on this file
are NOT real results and must not be reported as such.

Usage: python scripts/make_synthetic.py [--out data/raw/synthetic_caiso.csv]
"""
import argparse
from pathlib import Path

import holidays
import numpy as np
import pandas as pd


def main(out: str, seed: int = 7):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-01", "2023-12-31 23:00", freq="h", tz="America/Los_Angeles")
    n = len(idx)
    doy = idx.dayofyear.to_numpy()
    hour = idx.hour.to_numpy()
    dow = idx.dayofweek.to_numpy()

    def ar1(phi, sd, size):
        x = np.zeros(size)
        e = rng.normal(0, sd, size)
        for i in range(1, size):
            x[i] = phi * x[i - 1] + e[i]
        return x

    season = -np.cos(2 * np.pi * (doy - 15) / 365.25)          # -1 mid Jan, +1 mid Jul
    diurnal = np.sin(2 * np.pi * (hour - 9) / 24)               # max ~3 PM
    anomaly = ar1(0.995, 0.08, n)                               # multi-day weather swings (SD ~0.8)
    stations = {
        "temp_bakersfield": (66, 20, 12, 1.0),
        "temp_fresno": (64, 19, 12, 1.0),
        "temp_riverside": (66, 13, 10, 0.9),
        "temp_san_francisco": (59, 4, 5, 0.4),
        "temp_el_segundo": (63, 6, 6, 0.5),
    }
    df = pd.DataFrame(index=idx)
    for name, (mean, amp_s, amp_d, k) in stations.items():
        df[name] = mean + amp_s * season + amp_d * diurnal + k * 9 * anomaly + rng.normal(0, 1.2, n)

    inland = 0.3 * df["temp_bakersfield"] + 0.3 * df["temp_fresno"] + 0.4 * df["temp_riverside"]
    # daily load shape (GW): overnight trough, evening peak
    shape = 21 + 3.5 * np.exp(-((hour - 18.5) ** 2) / 8) + 1.5 * np.exp(-((hour - 9) ** 2) / 10) - 3 * np.exp(-((hour - 3.5) ** 2) / 6)
    spring = np.exp(-((doy - 105) ** 2) / (2 * 35**2))
    solar = -6 * spring * np.exp(-((hour - 13) ** 2) / 8)        # behind-the-meter solar dip
    cool = 0.07 * np.clip(inland - 75, 0, None) ** 1.6          # hockey stick above ~75 F
    heat = 0.05 * np.clip(50 - inland, 0, None)
    hol = holidays.US(years=[2021, 2022, 2023])
    is_hol = np.array([d in hol for d in idx.date])
    weekend = (dow >= 5) | is_hol
    load = (shape + solar + cool + heat - 1.8 * weekend + ar1(0.9, 0.25, n)) * 1000.0  # MW

    df["load_mw"] = load.round(1)
    out_df = df.round(2)
    out_df.index = out_df.index.tz_localize(None)           # local clock time, like many exports
    out_df.index.name = "timestamp"
    out_df = out_df[~out_df.index.duplicated(keep="first")]  # fall-back hour collapsed
    # plant quality issues
    spike_t = pd.Timestamp("2021-07-05 11:00")
    out_df.loc[spike_t, "load_mw"] += 4900
    stuck = out_df.loc["2022-03-10":"2022-03-14 18:00"].index
    out_df.loc[stuck, "temp_san_francisco"] = out_df.loc[stuck[0], "temp_san_francisco"]
    drop = rng.choice(len(out_df), 12, replace=False)
    out_df.iloc[drop, out_df.columns.get_loc("load_mw")] = np.nan
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out)
    print(f"wrote {out}: {len(out_df)} rows, load {out_df.load_mw.min():.0f} to {out_df.load_mw.max():.0f} MW")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/synthetic_caiso.csv")
    main(ap.parse_args().out)

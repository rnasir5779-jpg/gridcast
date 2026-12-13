"""Download the real data used in the report and write data/raw/caiso_weather_2021_2023.csv.

Sources (no account or API key needed):
  - Load: CAISO OASIS, report SLD_FCST with market_run_id=ACTUAL, area "CA ISO-TAC"
    ("Total Actual Hourly Integrated Load", MW), fetched 30 days at a time.
  - Weather: hourly air temperature (degrees F) observed at five airport weather stations
    (ASOS), from the Iowa Environmental Mesonet archive: Bakersfield (BFL), Fresno (FAT),
    Riverside (RAL) inland, and San Francisco (SFO), Los Angeles/El Segundo (LAX) coastal.

Timestamps are written in UTC, one row per hour (hour-beginning).

Usage: python scripts/fetch_data.py [--out data/raw/caiso_weather_2021_2023.csv]
Takes about 5 minutes (OASIS allows roughly one request every 5 seconds).
"""
from __future__ import annotations

import argparse
import io
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

START = pd.Timestamp("2020-12-31", tz="UTC")   # one extra day on each side so every
END = pd.Timestamp("2024-01-02", tz="UTC")     # Pacific day in 2021-2023 is complete

OASIS_URL = "http://oasis.caiso.com/oasisapi/SingleZip"
OASIS_AREA = "CA ISO-TAC"

ASOS_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
# Airport weather stations (ASOS); LAX is next to El Segundo.
STATIONS = {
    "temp_bakersfield": "BFL",
    "temp_fresno": "FAT",
    "temp_riverside": "RAL",
    "temp_san_francisco": "SFO",
    "temp_el_segundo": "LAX",
}


def fetch_oasis_month(start: pd.Timestamp, end: pd.Timestamp, tries: int = 6) -> pd.DataFrame:
    params = {
        "resultformat": 6,  # CSV inside a zip
        "queryname": "SLD_FCST",
        "market_run_id": "ACTUAL",
        "startdatetime": start.strftime("%Y%m%dT%H:%M-0000"),
        "enddatetime": end.strftime("%Y%m%dT%H:%M-0000"),
        "version": 1,
    }
    for attempt in range(tries):
        r = requests.get(OASIS_URL, params=params, timeout=120)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            csvs = [n for n in z.namelist() if n.endswith(".csv")]
            if csvs:
                df = pd.read_csv(z.open(csvs[0]))
                df = df[df["TAC_AREA_NAME"] == OASIS_AREA]
                ts = pd.to_datetime(df["INTERVALSTARTTIME_GMT"], utc=True)
                return pd.DataFrame({"load_mw": df["MW"].to_numpy()}, index=ts)
            message = z.read(z.namelist()[0]).decode("utf-8", "replace")
        # OASIS returns an XML error file instead of a CSV, for example when requests
        # come too fast. Wait and retry.
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"OASIS request failed for {start:%Y-%m-%d}: {message[-400:]}")


def fetch_load() -> pd.Series:
    parts = []
    # OASIS accepts at most 31 days per request, so fetch 30-day chunks.
    edges = list(pd.date_range(START, END, freq="30D")) + [END]
    edges = sorted(set(edges))
    for a, b in zip(edges[:-1], edges[1:]):
        print(f"  load {a:%Y-%m-%d} to {b:%Y-%m-%d}", flush=True)
        parts.append(fetch_oasis_month(a, b))
        time.sleep(6)
    load = pd.concat(parts).sort_index()
    load = load[~load.index.duplicated(keep="first")]
    return load["load_mw"]


def fetch_station(station: str, tries: int = 5) -> pd.Series:
    """Hourly temperature (deg F) for one airport, from routine hourly METAR reports.

    Routine reports are taken a few minutes before the hour (e.g. 14:54 UTC); each one is
    assigned to the hour it falls in (14:00 UTC), so there is one value per UTC hour.
    """
    params = {
        "station": station,
        "data": "tmpf",
        "year1": START.year, "month1": START.month, "day1": START.day,
        "year2": END.year, "month2": END.month, "day2": END.day,
        "tz": "Etc/UTC",
        "format": "onlycomma",
        "latlon": "no",
        "missing": "M",
        "trace": "T",
        "direct": "no",
        "report_type": 3,  # routine hourly reports only
    }
    for attempt in range(tries):
        r = requests.get(ASOS_URL, params=params, timeout=300)
        if r.ok and r.text.startswith("station"):
            df = pd.read_csv(io.StringIO(r.text), na_values="M")
            ts = pd.to_datetime(df["valid"], utc=True).dt.floor("h")
            return pd.Series(df["tmpf"].to_numpy(), index=ts).groupby(level=0).mean()
        time.sleep(15 * (attempt + 1))
    raise RuntimeError(f"ASOS download failed for {station}")


def fetch_weather() -> pd.DataFrame:
    cols = {}
    for name, station in STATIONS.items():
        print(f"  weather {name} ({station})", flush=True)
        cols[name] = fetch_station(station)
        time.sleep(5)
    return pd.DataFrame(cols)


def cached(path: Path, fetch):
    """Reuse a part that was already downloaded, so a failed run can be restarted."""
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)
    part = fetch()
    (part.to_frame() if isinstance(part, pd.Series) else part).to_csv(path)
    return pd.read_csv(path, index_col=0, parse_dates=True)


def main(out: str):
    raw_dir = Path(out).parent
    raw_dir.mkdir(parents=True, exist_ok=True)
    print("Downloading CAISO load from OASIS (about 5 minutes)...")
    load = cached(raw_dir / "_cache_load.csv", fetch_load)["load_mw"]
    print("Downloading weather from the Iowa Environmental Mesonet ASOS archive...")
    weather = cached(raw_dir / "_cache_weather.csv", fetch_weather)
    grid = pd.date_range(START, END, freq="h", tz="UTC", inclusive="left")
    df = pd.DataFrame(index=grid).join(load).join(weather)
    df.index.name = "timestamp"
    df = df.loc[(df.index >= "2021-01-01 08:00") & (df.index < "2024-01-01 08:00")]
    df.to_csv(out, date_format="%Y-%m-%dT%H:%M:%SZ")
    print(f"wrote {out}: {len(df)} hours, {df['load_mw'].isna().sum()} missing load hours, "
          f"load {df['load_mw'].min():.0f} to {df['load_mw'].max():.0f} MW")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/caiso_weather_2021_2023.csv")
    main(ap.parse_args().out)

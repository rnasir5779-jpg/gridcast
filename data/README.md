# Data

Raw data files are not committed. Put them in `data/raw/` (the script below does this).

## Main dataset: CAISO hourly load + weather, 2021 to 2023

Download everything with one command (no account or API key needed, about 5 minutes):

```
python scripts/fetch_data.py
```

This writes `data/raw/caiso_weather_2021_2023.csv`: 26,280 hourly rows (Jan 2021 to Dec 2023,
timestamps in UTC) with these columns:

| Column | Meaning | Source |
|---|---|---|
| `timestamp` | start of the hour, UTC | |
| `load_mw` | CAISO total actual hourly load (MW), area `CA ISO-TAC` | CAISO OASIS, report `SLD_FCST`, `market_run_id=ACTUAL` |
| `temp_bakersfield` | air temperature (°F), Bakersfield airport (BFL) | Iowa Environmental Mesonet ASOS archive |
| `temp_fresno` | air temperature (°F), Fresno airport (FAT) | same |
| `temp_riverside` | air temperature (°F), Riverside airport (RAL) | same |
| `temp_san_francisco` | air temperature (°F), San Francisco airport (SFO) | same |
| `temp_el_segundo` | air temperature (°F), Los Angeles airport (LAX, next to El Segundo) | same |

Weather comes from routine hourly airport reports, which are taken a few minutes before
each hour; each report is assigned to the UTC hour it falls in. A few station hours are
missing; the pipeline fills short gaps and averages over the stations that are available.

Source pages:
- CAISO OASIS: http://oasis.caiso.com
- Iowa Environmental Mesonet ASOS download: https://mesonet.agron.iastate.edu/request/download.phtml

If you use a different file, edit the `data` block of `config.yaml` so the column names
and time zone match.

## Synthetic test file (no download needed)

```
python scripts/make_synthetic.py      # writes data/raw/synthetic_caiso.csv
```

It copies the layout and the main patterns of the real file (evening peaks, temperature
hockey stick, spring solar dip, a spike, a stuck sensor, DST issues) so the full pipeline
can be checked end to end. Numbers produced from it are not real results; all figures made
from it are stamped "SYNTHETIC DATA".

# GridCast: Day-Ahead Load Forecasting for Demand-Charge Reduction

CS 450 Term Project, Fall 2026, San Diego State University.
Team: Ryan Nasir, Benjamin Nguyen, Charles Nicolai.

GridCast forecasts the next 24 hours of electricity load and raises an alert for any hour
expected to set a new month-to-date peak, so a commercial facility can shed load before the
peak that sets its monthly demand charge. The deep model is an encoder LSTM trained with an
asymmetric, peak-weighted loss that penalizes under-forecasting more than over-forecasting.
Models are ranked by demand-charge dollars saved, not only by MAPE.

## Results at a glance

After a run, `results/metrics_test.csv` has every model's test-year (2023) numbers, and
`report/results_macros.tex` holds the same numbers for the report. Models compared:

| Model | Role |
|---|---|
| Persistence (same hour yesterday) | naive baseline |
| Seasonal naive (same hour last week) | naive baseline |
| XGBoost, observed temperature | Phase 3 baseline (optimistic: uses actual weather) |
| XGBoost, forecast-like temperature | strong, honest baseline |
| LSTM, symmetric loss (alpha = 1) | ablation |
| **GridCast LSTM, asymmetric loss** | proposed model (alpha picked on validation) |

## Repository layout

```
gridcast/
├── config.yaml              all settings: columns, splits, model and tariff parameters
├── requirements.txt
├── data/
│   ├── README.md            how to get the data
│   └── raw/                 put the CSV here (not committed)
├── src/gridcast/
│   ├── data.py              read CSV, UTC grid, DST handling, spike/gap/stuck-sensor cleaning
│   ├── features.py          calendar, weather, lag features, PMTD and peak labels
│   ├── baselines.py         persistence, seasonal naive, XGBoost
│   ├── lstm.py              LSTM model, daily samples, asymmetric loss, training
│   ├── evaluate.py          MAE/RMSE/MAPE, peak alerts, demand-charge simulation
│   ├── plots.py             report figures
│   └── report_macros.py     writes numbers into the LaTeX report
├── scripts/
│   ├── fetch_data.py        downloads the real CAISO load + weather data
│   ├── run_pipeline.py      end-to-end run: clean, train, evaluate, figures
│   └── make_synthetic.py    synthetic test file with the same layout
├── tests/test_pipeline.py   leakage, label, cleaning and evaluation tests
├── results/                 metrics, predictions, figures (generated)
└── report/                  IEEE report (LaTeX) that reads results_macros.tex
```

## Setup

Python 3.10 or newer. CPU is enough; a full run takes about 10 minutes on a laptop.
The results in `results/` and the report were produced with Python 3.13 on CPU.

```bash
git clone https://github.com/rnasir5779-jpg/gridcast.git && cd gridcast
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproduce the results

1. **Get the data** (about 5 minutes, no account needed):
   ```bash
   python scripts/fetch_data.py
   ```
   This downloads real CAISO hourly load (CAISO OASIS) and hourly airport temperatures
   (Iowa Environmental Mesonet) for 2021 to 2023 into `data/raw/`. See `data/README.md`.
2. **Run the tests** (a few seconds, no data needed):
   ```bash
   pytest -q
   ```
3. **Run the pipeline:**
   ```bash
   python scripts/run_pipeline.py
   ```
   This cleans the data, builds features, trains both XGBoost baselines, trains the LSTM
   for each alpha in `config.yaml` (3 seeds each, averaged), picks alpha and the alert
   threshold on the validation set, and evaluates every model on the 2023 test year.
4. **Build the report** (optional): open `report/gridcast_report.tex` in Overleaf or run
   `cd report && pdflatex gridcast_report && pdflatex gridcast_report`.
   The tables and numbers come from `report/results_macros.tex`, which step 3 rewrites.

No real data yet? Run everything on the synthetic file:
```bash
python scripts/make_synthetic.py
python scripts/run_pipeline.py --data data/raw/synthetic_caiso.csv          # full run
python scripts/run_pipeline.py --data data/raw/synthetic_caiso.csv --quick  # ~30 s smoke test
```

### Expected outputs (`results/`)

| File | Contents |
|---|---|
| `cleaning_report.json` | hours, spikes removed, gaps filled, stuck weather hours |
| `metrics_test.csv`, `metrics_val.csv` | all metrics for every model |
| `alpha_sensitivity.csv` | LSTM results for each under-forecast weight alpha |
| `predictions_test.csv` | hourly test-year forecasts from every model |
| `xgb_importance.csv` | XGBoost feature importance |
| `figures/*.png` | EDA, peak week, monthly-peak error, alpha sensitivity, training curve |

## Method summary

- **Forecast setup.** Issued at 00:00 Pacific Standard Time (UTC-8) for the 24 hours of
  that day. Every input is from before the issue time (lags of 24 h or more; PMTD and
  rolling features as of the previous midnight). `tests/test_pipeline.py` checks this.
- **Splits.** Strictly time-ordered: train Jan 2021 to Jun 2022, validation Jul to Dec 2022,
  test Jan to Dec 2023. Scalers, alpha and alert thresholds use train/validation only.
- **Weather leakage.** The file has observed weather only, so future temperatures fed to the
  "forecast temp" models get Gaussian noise matched to typical day-ahead forecast error
  (per-day bias plus hourly noise, total SD 3 °F).
- **LSTM.** 2-layer LSTM (64 units) over the previous 168 hours; its final state is joined with
  the 24 known future inputs and a static PMTD input, and a dense head outputs all 24 hours.
- **Loss.** Asymmetric squared error: under-forecasts weighted by alpha (1, 2, 3, 5 tried),
  hours within 5% of PMTD weighted 1 + beta (beta = 4).
- **Alerts and dollars.** Alert when the forecast reaches (1 + thr) x PMTD. A proxy facility
  (regional load shape scaled to a 500 kW peak) sheds 10% of load in alerted hours at
  $5 per alert hour, billed $25 per kW of monthly maximum demand. Savings are reported
  against no action and against a perfect-foresight oracle.

All parameters are in `config.yaml`.

## Team contributions

Ryan Nasir, Benjamin Nguyen, and Charles Nicolai shared the work equally, with no fixed roles. Each member
contributed to data preparation, modeling, evaluation, and the report as tasks came up.

"""Run the full GridCast pipeline: clean -> features -> baselines -> LSTM -> evaluate.

Usage:
  python scripts/run_pipeline.py                      # uses data.path from config.yaml
  python scripts/run_pipeline.py --data data/raw/synthetic_caiso.csv --quick

Outputs (results/):
  cleaning_report.json, metrics_val.csv, metrics_test.csv, alpha_sensitivity.csv,
  xgb_importance.csv, predictions_test.csv, results.json, figures/*.png,
  and report/results_macros.tex (numbers the LaTeX report reads automatically).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gridcast import baselines, lstm  # noqa: E402
from gridcast.config import load_config, resolve  # noqa: E402
from gridcast.data import clean, read_raw  # noqa: E402
from gridcast.evaluate import evaluate, pick_threshold  # noqa: E402
from gridcast.features import build_frame, split_mask  # noqa: E402
from gridcast import plots  # noqa: E402
from gridcast.report_macros import write_macros  # noqa: E402


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def eval_frame(df: pd.DataFrame, mask: pd.Series, pred: pd.Series) -> pd.DataFrame:
    cols = ["load", "load_valid", "pmtd_issue", "new_peak", "monthly_peak", "dom", "ym", "day"]
    ev = df.loc[mask, cols].copy()
    ev["pred"] = pred[mask]
    ev = ev[ev["pred"].notna()]
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--data", default=None, help="override data.path")
    ap.add_argument("--quick", action="store_true", help="1 seed, 2 alphas, fewer epochs (smoke test)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.data:
        cfg["data"]["path"] = args.data
    if args.quick:
        cfg["lstm"].update(seeds=[0], alphas=[1.0, 3.0], max_epochs=25, patience=5)
        cfg["xgboost"].update(n_estimators=300)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    out = resolve(cfg, args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    # 1. Load and clean
    log(f"reading {cfg['data']['path']}")
    raw = read_raw(cfg)
    df_clean, rep = clean(raw, cfg)
    rep.update(start=str(raw.index.min()), end=str(raw.index.max()), columns=list(raw.columns))
    (out / "cleaning_report.json").write_text(json.dumps(rep, indent=2))
    log(f"cleaning: {rep}")

    # 2. Features
    df = build_frame(df_clean, cfg)
    tr, va, te = (split_mask(df, cfg, s) for s in ("train", "val", "test"))
    log(f"hours: train {tr.sum()}, val {va.sum()}, test {te.sum()}")

    preds = {
        "Persistence (yesterday)": baselines.persistence(df),
        "Seasonal naive (last week)": baselines.seasonal_naive(df),
    }

    # 3. XGBoost (observed temperature = Phase 3 setting; forecast-like temperature = honest)
    log("fitting XGBoost")
    preds["XGBoost (observed temp)"], _, _ = baselines.fit_xgboost(df, tr, va, cfg, "obs")
    preds["XGBoost (forecast temp)"], _, imp = baselines.fit_xgboost(df, tr, va, cfg, "fc")
    imp.to_csv(out / "xgb_importance.csv", header=["importance"])

    # 4. LSTM
    scaler = lstm.Scaler(df, tr)
    dfz = scaler.transform(df)
    p = cfg["lstm"]
    s = lstm.make_samples(dfz, p["encoder_h"], p["horizon_h"])
    day_of = df["day"].to_numpy()[s["starts"]]
    def idx_for(m):
        days = set(df.loc[m, "day"].unique())
        return np.array([i for i, d in enumerate(day_of) if d in days])
    tr_i, va_i, te_i = idx_for(tr), idx_for(va), idx_for(te)
    log(f"LSTM samples (days): train {len(tr_i)}, val {len(va_i)}, test {len(te_i)}")

    alpha_rows, alpha_preds, histories = [], {}, {}
    for alpha in p["alphas"]:
        runs = []
        for seed in p["seeds"]:
            model, hist = lstm.train_lstm(s, tr_i, va_i, cfg, alpha, seed, log)
            runs.append(lstm.predict(model, s))
            histories[(alpha, seed)] = hist
        pz = np.mean(runs, axis=0)  # seed ensemble
        hourly = lstm.to_hourly(pz, s, df.index, scaler)
        alpha_preds[alpha] = hourly
        ev_va = eval_frame(df, va, hourly)
        thr = pick_threshold(ev_va, cfg)
        mv = evaluate(ev_va, thr, cfg)
        mt = evaluate(eval_frame(df, te, hourly), thr, cfg)
        alpha_rows.append({"alpha": alpha, "val_bill": mv["bill"], "val_MAPE": mv["MAPE"], **{f"test_{k}": v for k, v in mt.items()}})
        log(f"  alpha={alpha}: val bill ${mv['bill']:,.0f}, test MAPE {mt['MAPE']:.2f}%, test savings ${mt['savings']:,.0f}")
    alpha_df = pd.DataFrame(alpha_rows)
    alpha_df.to_csv(out / "alpha_sensitivity.csv", index=False)
    best_alpha = float(alpha_df.loc[alpha_df["val_bill"].idxmin(), "alpha"])
    log(f"selected alpha = {best_alpha} (lowest validation demand-charge bill)")
    preds[f"LSTM symmetric (alpha=1)"] = alpha_preds[1.0] if 1.0 in alpha_preds else None
    preds[f"GridCast LSTM (alpha={best_alpha:g})"] = alpha_preds[best_alpha]
    preds = {k: v for k, v in preds.items() if v is not None}

    # 5. Evaluate every model: threshold picked on validation, reported on test
    rows_val, rows_test = [], []
    for name, pred in preds.items():
        ev_va = eval_frame(df, va, pred)
        thr = pick_threshold(ev_va, cfg)
        rows_val.append({"model": name, **evaluate(ev_va, thr, cfg)})
        rows_test.append({"model": name, **evaluate(eval_frame(df, te, pred), thr, cfg)})
    mval, mtest = pd.DataFrame(rows_val), pd.DataFrame(rows_test)
    mval.to_csv(out / "metrics_val.csv", index=False)
    mtest.to_csv(out / "metrics_test.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(mtest[["model", "MAE", "RMSE", "MAPE", "monthly_peaks_flagged", "new_peak_recall", "false_alarm_h_per_month", "savings", "pct_of_oracle"]].round(3))

    pt = df.loc[te, ["load"]].copy()
    for name, pred in preds.items():
        pt[name] = pred[te]
    pt.to_csv(out / "predictions_test.csv")

    # 6. Figures and report numbers
    synthetic = "synthetic" in cfg["data"]["path"]
    plots.make_all(df, te, preds, mtest, alpha_df, histories, best_alpha, out / "figures", synthetic)
    summary = {
        "data_path": cfg["data"]["path"], "synthetic": synthetic,
        "best_alpha": best_alpha, "cleaning": rep,
        "n_days": {"train": int(len(tr_i)), "val": int(len(va_i)), "test": int(len(te_i))},
        "test": mtest.set_index("model").to_dict(orient="index"),
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
    }
    (out / "results.json").write_text(json.dumps(summary, indent=2, default=str))
    write_macros(summary, mtest, alpha_df, resolve(cfg, "report/results_macros.tex"))
    log(f"done. results in {out}")


if __name__ == "__main__":
    main()

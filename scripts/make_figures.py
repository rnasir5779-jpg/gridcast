"""Redraw the report figures from saved results without retraining.

Usage: python scripts/make_figures.py [--data data/raw/your.csv]
Needs results/predictions_test.csv, metrics_test.csv and alpha_sensitivity.csv
from a previous run of scripts/run_pipeline.py.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gridcast import plots  # noqa: E402
from gridcast.config import load_config, resolve  # noqa: E402
from gridcast.data import clean, read_raw  # noqa: E402
from gridcast.features import build_frame, split_mask  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    cfg = load_config()
    out = resolve(cfg, args.out)
    summary = json.loads((out / "results.json").read_text())
    cfg["data"]["path"] = args.data or summary["data_path"]
    df = build_frame(clean(read_raw(cfg), cfg)[0], cfg)
    te = split_mask(df, cfg, "test")
    pt = pd.read_csv(out / "predictions_test.csv", index_col=0, parse_dates=True)
    preds = {c: pt[c].reindex(df.index) for c in pt.columns if c != "load"}
    alpha_df = pd.read_csv(out / "alpha_sensitivity.csv")
    mtest = pd.read_csv(out / "metrics_test.csv")
    plots.make_all(df, te, preds, mtest, alpha_df, None, summary["best_alpha"], out / "figures", summary["synthetic"])
    print(f"figures written to {out / 'figures'}")


if __name__ == "__main__":
    main()

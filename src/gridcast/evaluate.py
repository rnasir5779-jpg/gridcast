"""Point-forecast metrics, peak-alert metrics and the demand-charge simulation.

Alert rule (report Sec. III-F): hour t is alerted when the forecast for t is at or
above (1 + thr) * PMTD known at the issue time (the previous midnight). On the first
day of a month there is no PMTD yet, so the reference is that day's forecast maximum.
The threshold thr is picked on the validation set by demand-charge cost.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def point_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    m = ~np.isnan(y) & ~np.isnan(p)
    y, p = y[m], p[m]
    err = p - y
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAPE": float(np.mean(np.abs(err) / y) * 100),
    }


def alerts(ev: pd.DataFrame, thr: float) -> pd.Series:
    day_pred_max = ev.groupby("day")["pred"].transform("max")
    ref = ev["pmtd_issue"].fillna(day_pred_max)
    return ev["pred"] >= ref * (1 + thr)


def peak_metrics(ev: pd.DataFrame, alert: pd.Series, skip_days: int) -> dict:
    valid = ev["load_valid"].astype(bool)
    n_months = ev["ym"].nunique()
    late = valid & (ev["dom"] > skip_days)
    pos = late & ev["new_peak"].eq(1)
    mp = valid & ev["monthly_peak"].eq(1)
    under = (ev["load"] - ev["pred"]).clip(lower=0)
    return {
        "monthly_peaks_flagged": int((alert & mp).sum()),
        "n_months": int(n_months),
        "new_peak_recall": float((alert & pos).sum() / max(pos.sum(), 1)),
        "false_alarm_h_per_month": float((alert & late & ~ev["new_peak"].eq(1)).sum() / n_months),
        "alert_h_per_month": float(alert[valid].sum() / n_months),
        "peak_under_forecast": float(under[pos].mean()) if pos.any() else float("nan"),
    }


def demand_charge(ev: pd.DataFrame, alert: pd.Series, cfg: dict, scale: float) -> dict:
    """Monthly demand-charge bill for a facility that sheds load when alerted."""
    e = cfg["evaluation"]
    rate, shave, c_alert = e["demand_rate_per_kw"], e["shave_fraction"], e["cost_per_alert_hour"]
    valid = ev["load_valid"].astype(bool)
    kw = (ev["load"] * scale)[valid]
    a = alert[valid].astype(float)
    ym = ev["ym"][valid]
    shaved = kw * (1 - shave * a)
    no_action = (kw.groupby(ym).max() * rate).sum()
    with_alerts = (shaved.groupby(ym).max() * rate).sum() + c_alert * a.sum()
    # Oracle: alert exactly the hours that must be shaved to reach (1 - shave) * max.
    mmax = kw.groupby(ym).transform("max")
    oracle_a = (kw > (1 - shave) * mmax).astype(float)
    oracle = (kw * (1 - shave * oracle_a)).groupby(ym).max().mul(rate).sum() + c_alert * oracle_a.sum()
    saved = no_action - with_alerts
    best = no_action - oracle
    return {
        "bill_no_action": float(no_action),
        "bill": float(with_alerts),
        "savings": float(saved),
        "oracle_savings": float(best),
        "pct_of_oracle": float(100 * saved / best) if best > 0 else float("nan"),
    }


def facility_scale(load: pd.Series, cfg: dict) -> float:
    return cfg["evaluation"]["facility_peak_kw"] / float(load.max())


def pick_threshold(ev_val: pd.DataFrame, cfg: dict) -> float:
    """Threshold with the lowest validation demand-charge bill."""
    scale = facility_scale(ev_val["load"], cfg)
    best_thr, best_bill = None, np.inf
    for thr in cfg["evaluation"]["threshold_grid"]:
        bill = demand_charge(ev_val, alerts(ev_val, thr), cfg, scale)["bill"]
        if bill < best_bill:
            best_thr, best_bill = thr, bill
    return float(best_thr)


def evaluate(ev: pd.DataFrame, thr: float, cfg: dict) -> dict:
    """All metrics for one model on one split. ev needs load, pred and peak columns."""
    a = alerts(ev, thr)
    out = {"threshold": thr}
    out.update(point_metrics(ev["load"].to_numpy(float), ev["pred"].to_numpy(float)))
    out.update(peak_metrics(ev, a, cfg["evaluation"]["skip_first_days"]))
    out.update(demand_charge(ev, a, cfg, facility_scale(ev["load"], cfg)))
    return out

"""Report figures (static PNGs sized for an IEEE single column)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919", "#666666"
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.6, "figure.dpi": 200,
    "savefig.bbox": "tight", "lines.linewidth": 1.4,
})
COL_W = 3.45  # inches, IEEE column


def _note(fig, synthetic: bool):
    if synthetic:
        fig.text(0.5, 1.0, "SYNTHETIC DATA (pipeline test, not real results)", ha="center", va="bottom", fontsize=6.5, color="#c0392b")


def fig_eda(df: pd.DataFrame, path: Path, synthetic: bool):
    daily = df.groupby("day").agg(peak=("load", "max"), tmax=("temp_obs", "max"))
    peaks = df[df["monthly_peak"] == 1]
    fig, ax = plt.subplots(1, 2, figsize=(COL_W * 2, 2.2))
    ax[0].scatter(daily["tmax"], daily["peak"] / 1000, s=4, color=BLUE, alpha=0.45, linewidths=0)
    r = daily[["tmax", "peak"]].corr().iloc[0, 1]
    ax[0].set(xlabel="Daily max inland temperature (°F)", ylabel="Daily peak load (GW)", title=f"Daily peak vs temperature (r = {r:.2f})")
    counts = peaks["hour"].value_counts().reindex(range(24), fill_value=0)
    ax[1].bar(range(24), counts.values, color=BLUE, width=0.8)
    ax[1].set(xlabel="Hour of monthly peak (PST)", ylabel="Months", title="When the monthly peak happens", xticks=[0, 6, 12, 18, 23])
    _note(fig, synthetic)
    fig.savefig(path)
    plt.close(fig)


def fig_peak_week(df, te, preds, keys, path, synthetic):
    t = df.loc[te]
    tmax = t["load"].idxmax()
    day = t.loc[tmax, "day"]
    win = t[(t["day"] >= day - pd.Timedelta(days=4)) & (t["day"] <= day + pd.Timedelta(days=2))]
    x = win.index.tz_convert("Etc/GMT+8").tz_localize(None)
    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    ax.plot(x, win["load"] / 1000, color=INK, lw=1.6, label="Actual")
    for k, c in zip(keys, (ORANGE, BLUE)):
        ax.plot(x, preds[k][win.index] / 1000, color=c, lw=1.2, label=k)
    ax.plot(x, win["pmtd_issue"] / 1000, color=GRAY, lw=1, ls="--", label="PMTD at issue")
    ax.set(ylabel="Load (GW)", title=f"Week of the {day.year} test-year peak")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=6.5)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_major_locator(mdates.DayLocator())
    _note(fig, synthetic)
    fig.savefig(path)
    plt.close(fig)


def fig_monthly_peak_error(df, te, preds, keys, path, synthetic):
    t = df.loc[te]
    mp = t[t["monthly_peak"] == 1]
    months = mp["month"].to_numpy()
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    w = 0.38
    for j, (k, c) in enumerate(zip(keys, (ORANGE, BLUE))):
        err = (preds[k][mp.index] - mp["load"]) / 1000
        ax.bar(months + (j - 0.5) * w, err.to_numpy(), width=w - 0.04, color=c, label=k)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set(xlabel="Month (test year)", ylabel="Forecast − actual (GW)", title="Error at each monthly peak hour", xticks=range(1, 13))
    ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
    _note(fig, synthetic)
    fig.savefig(path)
    plt.close(fig)


def fig_alpha(alpha_df, path, synthetic):
    fig, ax = plt.subplots(1, 2, figsize=(COL_W, 1.7))
    a = alpha_df["alpha"].astype(str)
    ax[0].bar(a, alpha_df["test_new_peak_recall"], color=BLUE, width=0.6)
    ax[0].set(xlabel="α", ylabel="New-peak recall", title="Recall vs α", ylim=(0, 1))
    ax[1].bar(a, alpha_df["test_pct_of_oracle"], color=BLUE, width=0.6)
    ax[1].set(xlabel="α", ylabel="% of oracle savings", title="Savings vs α")
    fig.tight_layout()
    _note(fig, synthetic)
    fig.savefig(path)
    plt.close(fig)


def fig_loss(histories, alpha, path, synthetic):
    h = np.array(histories[(alpha, sorted(s for a, s in histories if a == alpha)[0])])
    fig, ax = plt.subplots(figsize=(COL_W, 1.7))
    ax.plot(h[:, 0] + 1, h[:, 1], color=BLUE, label="Train")
    ax.plot(h[:, 0] + 1, h[:, 2], color=ORANGE, label="Validation")
    ax.set(xlabel="Epoch", ylabel="Asymmetric loss", title=f"LSTM training curve (α = {alpha:g}, seed 0)")
    ax.legend(frameon=False)
    _note(fig, synthetic)
    fig.savefig(path)
    plt.close(fig)


def make_all(df, te, preds, mtest, alpha_df, histories, best_alpha, outdir: Path, synthetic: bool = False):
    outdir = Path(outdir)
    keys = ["XGBoost (forecast temp)", f"GridCast LSTM (alpha={best_alpha:g})"]
    fig_eda(df, outdir / "fig_eda.png", synthetic)
    fig_peak_week(df, te, preds, keys, outdir / "fig_peak_week.png", synthetic)
    fig_monthly_peak_error(df, te, preds, keys, outdir / "fig_monthly_peak_error.png", synthetic)
    fig_alpha(alpha_df, outdir / "fig_alpha.png", synthetic)
    if histories:
        fig_loss(histories, best_alpha, outdir / "fig_loss.png", synthetic)

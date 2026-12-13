"""Encoder LSTM with known future inputs and a dense multi-horizon head.

One sample = one forecast issue at 00:00 PST of day D:
  encoder  : the 168 hours before the issue time (load, observed temperature, calendar)
  future   : the 24 hours of day D: forecast temperature, calendar, and same-hour load
             history (yesterday, last week, 7-day mean) -- all known at issue
  static   : PMTD at issue time, day of month, first-day-of-month flag
  target   : the 24 hourly loads of day D (z-scored)
The head predicts a correction to a seasonal reference (mean of the same hour over the
previous 7 days), which keeps training stable with ~550 training days.

Loss (report Eq. 1): asymmetric squared error with under-forecast weight alpha, and
extra weight beta on hours whose actual load is within gamma of the PMTD at issue.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
from torch import nn

ENC_COLS = ["load_z", "load_missing", "temp_obs_z", "cdh_obs_z", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "holiday"]
FUT_COLS = [
    "temp_fc_z", "cdh_fc_z", "tmax_fc_z", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "holiday", "doy_sin", "doy_cos",
    "lag_24_z", "lag_168_z", "same_hour_7d_z",  # same-hour history, all >= 24 h old at issue time
]


class Scaler:
    """z-score statistics fit on training rows only."""

    def __init__(self, df: pd.DataFrame, train: pd.Series):
        tr = df[train]
        self.load_mu, self.load_sd = tr["load"].mean(), tr["load"].std()
        self.temp_mu, self.temp_sd = tr["temp_obs"].mean(), tr["temp_obs"].std()
        self.cdh_sd = tr["cdh_obs"].std()

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["load_z"] = ((df["load"] - self.load_mu) / self.load_sd).fillna(0.0)
        out["load_missing"] = df["load"].isna().astype(float)
        for k in ("obs", "fc"):
            out[f"temp_{k}_z"] = (df[f"temp_{k}"] - self.temp_mu) / self.temp_sd
            out[f"cdh_{k}_z"] = df[f"cdh_{k}"] / self.cdh_sd
            out[f"tmax_{k}_z"] = (df[f"tmax_{k}"] - self.temp_mu) / self.temp_sd
        for c in ("lag_24", "lag_168", "same_hour_7d"):
            out[f"{c}_z"] = (df[c] - self.load_mu) / self.load_sd
        ref = df["pmtd_issue"].fillna(df["roll24_max"])
        out["pmtd_ref"] = ref
        out["pmtd_ref_z"] = (ref - self.load_mu) / self.load_sd
        return out

    def inverse(self, z: np.ndarray) -> np.ndarray:
        return z * self.load_sd + self.load_mu


def make_samples(dfz: pd.DataFrame, enc_h: int, hor: int) -> dict:
    """Build one sample per forecast day. Returns numpy arrays plus the day starts."""
    enc = dfz[ENC_COLS].to_numpy(np.float32)
    fut = dfz[FUT_COLS].to_numpy(np.float32)
    y = dfz["load_z"].to_numpy(np.float32)
    valid = dfz["load_valid"].to_numpy(bool)
    load = dfz["load"].to_numpy(np.float32)
    ref = dfz["pmtd_ref"].to_numpy(np.float32)
    starts = np.where(dfz["hour"].to_numpy() == 0)[0]
    starts = starts[(starts >= enc_h) & (starts + hor <= len(dfz))]
    X_enc, X_fut, X_sta, Y, M, BASE, LOAD, REF, keep = [], [], [], [], [], [], [], [], []
    for s in starts:
        e = enc[s - enc_h : s]
        if not np.isfinite(e).all() or not np.isfinite(fut[s : s + hor]).all():
            continue
        past = y[s - enc_h : s].reshape(-1, 24)[-7:]
        BASE.append(past.mean(axis=0))
        X_enc.append(e)
        X_fut.append(fut[s : s + hor])
        r = dfz["pmtd_ref_z"].iat[s]
        dom = dfz["dom"].iat[s]
        X_sta.append([r if np.isfinite(r) else 0.0, dom / 31.0, float(dom == 1)])
        Y.append(y[s : s + hor])
        M.append(valid[s : s + hor])
        LOAD.append(load[s : s + hor])
        REF.append(np.full(hor, ref[s]))
        keep.append(s)
    return {
        "enc": np.stack(X_enc), "fut": np.stack(X_fut), "sta": np.asarray(X_sta, np.float32),
        "y": np.stack(Y), "mask": np.stack(M), "base": np.stack(BASE).astype(np.float32),
        "load": np.stack(LOAD), "ref": np.stack(REF), "starts": np.asarray(keep),
    }


class GridCastLSTM(nn.Module):
    def __init__(self, enc_dim: int, fut_dim: int, sta_dim: int, hor: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.encoder = nn.LSTM(enc_dim, hidden, num_layers=layers, dropout=dropout, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden + hor * fut_dim + sta_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, hor),
        )

    def forward(self, enc, fut, sta, base):
        _, (h, _) = self.encoder(enc)
        z = torch.cat([h[-1], fut.flatten(1), sta], dim=1)
        return base + self.head(z)


def asymmetric_loss(pred, y, mask, weight, alpha: float):
    err = y - pred
    sq = torch.where(err > 0, alpha * err**2, err**2)
    w = weight * mask
    return (sq * w).sum() / w.sum().clamp(min=1.0)


def peak_weight(load: np.ndarray, ref: np.ndarray, beta: float, gamma: float) -> np.ndarray:
    near = np.nan_to_num(load) >= gamma * ref
    return (1.0 + beta * near).astype(np.float32)


def _tensors(s: dict, idx: np.ndarray, beta: float, gamma: float):
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a[idx]))
    w = peak_weight(s["load"][idx], s["ref"][idx], beta, gamma)
    return t(s["enc"]), t(s["fut"]), t(s["sta"]), t(s["base"]), t(s["y"]), t(s["mask"]).float(), torch.from_numpy(w)


def train_lstm(s: dict, tr_idx: np.ndarray, va_idx: np.ndarray, cfg: dict, alpha: float, seed: int, log=None):
    p = cfg["lstm"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = GridCastLSTM(s["enc"].shape[2], s["fut"].shape[2], s["sta"].shape[1], p["horizon_h"], p["hidden"], p["layers"], p["dropout"])
    opt = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=p.get("weight_decay", 1e-4))
    tr = _tensors(s, tr_idx, p["peak_beta"], p["peak_gamma"])
    va = _tensors(s, va_idx, p["peak_beta"], p["peak_gamma"])
    gen = torch.Generator().manual_seed(seed)
    best, best_state, wait, history = np.inf, None, 0, []
    for epoch in range(p["max_epochs"]):
        model.train()
        perm = torch.randperm(len(tr_idx), generator=gen)
        tot = 0.0
        for i in range(0, len(perm), p["batch_size"]):
            b = perm[i : i + p["batch_size"]]
            enc, fut, sta, base, y, m, w = (x[b] for x in tr)
            loss = asymmetric_loss(model(enc, fut, sta, base), y, m, w, alpha)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            enc, fut, sta, base, y, m, w = va
            vloss = asymmetric_loss(model(enc, fut, sta, base), y, m, w, alpha).item()
        history.append((epoch, tot / len(tr_idx), vloss))
        if vloss < best - 1e-5:
            best, best_state, wait = vloss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= p["patience"]:
                break
    model.load_state_dict(best_state)
    if log:
        log(f"    alpha={alpha} seed={seed}: stopped at epoch {epoch + 1}, best val loss {best:.4f}")
    return model, history


def predict(model: GridCastLSTM, s: dict) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        out = model(*(torch.from_numpy(s[k]) for k in ("enc", "fut", "sta", "base")))
    return out.numpy()


def to_hourly(pred_z: np.ndarray, s: dict, index: pd.Index, scaler: Scaler) -> pd.Series:
    """Place day-level predictions back on the hourly index (MW)."""
    out = np.full(len(index), np.nan)
    hor = pred_z.shape[1]
    for row, st in enumerate(s["starts"]):
        out[st : st + hor] = scaler.inverse(pred_z[row])
    return pd.Series(out, index=index)

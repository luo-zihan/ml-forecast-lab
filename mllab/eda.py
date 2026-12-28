"""Exploratory analysis computations (F03)."""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .config import RESEARCH_SETTINGS
from .dataset import Dataset, season_position


def _robust_z(x):
    x = np.asarray(x, float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    if not np.isfinite(mad) or mad == 0:
        return np.zeros_like(x)
    return 0.6745 * (x - med) / mad


def series_frame(ds: Dataset, sid: str) -> pd.DataFrame:
    m = ds.meta.season_length
    f = ds.contiguous(sid)
    f["mom_pct"] = (f["y"] / f["y"].shift(1) - 1) * 100
    f["yoy_pct"] = (f["y"] / f["y"].shift(m) - 1) * 100
    f["rolling_cv"] = f["y"].rolling(6, min_periods=6).std() / f["y"].rolling(6, min_periods=6).mean()
    f["robust_z"] = _robust_z(f["mom_pct"])
    f["anomaly"] = np.abs(f["robust_z"]) > RESEARCH_SETTINGS["anomaly_robust_z"]
    f["split"] = [ds.split_label(p) for p in f["period"]]
    return f


def seasonal_index(ds: Dataset, sid: str, end: Optional[str] = None) -> pd.DataFrame:
    f = ds.series(sid).copy()
    if end:
        f = f[f["period"] < pd.Timestamp(end)]
    f["year"] = f["period"].dt.year
    counts = f.groupby("year")["y"].transform("size")
    f = f[counts == ds.meta.season_length]          # complete years only
    if f.empty:
        return pd.DataFrame(columns=["split", "season", "index"])
    f["season"] = season_position(f["period"], ds.freq, ds.meta.season_length) + 1
    f["idx"] = f["y"] / f.groupby("year")["y"].transform("mean") * 100
    f["split"] = [{"train": "訓練期", "validation": "驗證期", "test": "測試期"}[ds.split_label(p)] for p in f["period"]]
    return f.groupby(["split", "season"])["idx"].mean().rename("index").reset_index()


def correlations(ds: Dataset, sid: str, end: Optional[str] = None):
    if not ds.feature_cols:
        return None
    f = ds.series(sid)
    if end:
        f = f[f["period"] < pd.Timestamp(end)]
    cols = ["y"] + ds.feature_cols
    g = f[cols].copy()
    g["y_mom"] = g["y"].pct_change(fill_method=None)
    for c in ds.feature_cols:
        g[f"{c}_mom"] = g[c].pct_change(fill_method=None)
    return g.corr()


def compare_series(ds: Dataset, end: Optional[str] = None) -> pd.DataFrame:
    out = []
    m = ds.meta.season_length
    for sid in ds.series_ids():
        f = ds.series(sid)[["period", "y"]].copy()
        if end:
            f = f[f["period"] < pd.Timestamp(end)]
        f["series_id"] = sid
        f["indexed"] = f["y"] / f["y"].iloc[0] * 100 if len(f) else np.nan
        f["mom_pct"] = (f["y"] / f["y"].shift(1) - 1) * 100
        f["yoy_pct"] = (f["y"] / f["y"].shift(m) - 1) * 100
        out.append(f)
    return pd.concat(out, ignore_index=True)

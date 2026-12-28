"""Prediction intervals with the PI01 v0.1 conservative rank rule (F08).

s_i = |y_i - yhat_i| from the calibration (validation) period, sorted ascending;
k = ceil((n+1)p) computed with integer arithmetic; k > n -> INSUFFICIENT_CALIBRATION
(no finite interval). q = s_(k); L = max(0, yhat - q); U = yhat + q.
This is a prediction interval for a future single-period actual, not a confidence
interval for a parameter, and carries no coverage guarantee for time series.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .metrics import interval_metrics

LEVELS = (80, 90, 95)


def rank_k(n: int, level_pct: int) -> int:
    # ceil((n+1) * p) with p = level/100, exact integer arithmetic
    num = (n + 1) * level_pct
    return -(-num // 100)


def min_n_for(level_pct: int) -> int:
    n = 1
    while rank_k(n, level_pct) > n:
        n += 1
    return n


def calibrate(abs_residuals, levels=LEVELS) -> list[dict]:
    s = np.sort(np.asarray([r for r in abs_residuals if np.isfinite(r)], float))
    n = len(s)
    out = []
    for lv in levels:
        k = rank_k(n, lv)
        if n == 0 or k > n:
            out.append({"target_coverage_pct": lv, "n": n, "rank": k, "half_width": None, "status": "INSUFFICIENT_CALIBRATION",
                        "message": f"校準樣本 {n} 筆，{lv}% 需要至少 {min_n_for(lv)} 筆才可計算有限區間；拒絕產生，不以最大殘差冒充。"})
        else:
            out.append({"target_coverage_pct": lv, "n": n, "rank": k, "half_width": float(s[k - 1]), "status": "CALIBRATED", "message": ""})
    return out


def build(pred, half_width: Optional[float], allow_negative: bool = False):
    pred = np.asarray(pred, float)
    if half_width is None:
        return np.full_like(pred, np.nan), np.full_like(pred, np.nan)
    lo = pred - half_width
    if not allow_negative:
        lo = np.maximum(0.0, lo)
    return lo, pred + half_width


def evaluate(actual, pred, calib: list[dict], allow_negative: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (summary per level, detail rows)."""
    summary, detail = [], []
    for c in calib:
        lv = c["target_coverage_pct"]
        if c["status"] != "CALIBRATED":
            summary.append({"target_coverage_pct": lv, "status": c["status"], "message": c["message"], "n": len(actual)})
            continue
        lo, hi = build(pred, c["half_width"], allow_negative)
        m = interval_metrics(actual, lo, hi, lv)
        m["half_width"] = c["half_width"]
        m["calibration_n"] = c["n"]
        summary.append(m)
        for a, p, l, u in zip(actual, pred, lo, hi):
            detail.append({"target_coverage_pct": lv, "actual": a, "prediction": p, "lower": l, "upper": u,
                           "hit": bool(l <= a <= u), "miss_side": "lower" if a < l else ("upper" if a > u else "")})
    return pd.DataFrame(summary), pd.DataFrame(detail)

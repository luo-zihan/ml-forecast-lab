"""Point-forecast and interval metrics (F07/F08)."""
from __future__ import annotations

import math

import numpy as np

METRIC_LABELS = {
    "mae": "MAE 平均絕對誤差", "rmse": "RMSE 均方根誤差", "wape_pct": "WAPE % 加權絕對百分比誤差",
    "mape_pct": "MAPE % 平均絕對百分比誤差", "bias": "Bias 平均偏差（預測−實際）", "bias_pct": "Bias % 相對偏差",
    "direction_acc_pct": "方向判斷正確率 %", "n": "評估樣本數",
}


def direction(a: float, b: float) -> str:
    """Direction of a relative to reference b."""
    return "up" if a > b else ("down" if a < b else "flat")


def point_metrics(actual, pred, prev_actual=None) -> dict:
    a = np.asarray(actual, float)
    p = np.asarray(pred, float)
    ok = np.isfinite(a) & np.isfinite(p)
    a, p = a[ok], p[ok]
    n = int(len(a))
    if n == 0:
        return {"n": 0, "mae": None, "rmse": None, "wape_pct": None, "mape_pct": None, "bias": None,
                "bias_pct": None, "direction_acc_pct": None, "direction_correct": None, "direction_n": 0}
    err = p - a
    sa = float(np.abs(a).sum())
    out = {
        "n": n,
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(math.sqrt(np.mean(err ** 2))),
        "wape_pct": float(np.abs(err).sum() / sa * 100) if sa > 0 else None,
        # MAPE only when every actual is strictly positive (denominator applicable)
        "mape_pct": float(np.mean(np.abs(err) / np.abs(a)) * 100) if np.all(np.abs(a) > 0) else None,
        "bias": float(np.mean(err)),
        "bias_pct": float(err.sum() / sa * 100) if sa > 0 else None,
    }
    if prev_actual is not None:
        pv = np.asarray(prev_actual, float)[ok]
        valid = np.isfinite(pv)
        ad = [direction(x, y) for x, y in zip(a[valid], pv[valid])]
        pd_ = [direction(x, y) for x, y in zip(p[valid], pv[valid])]
        correct = sum(1 for x, y in zip(ad, pd_) if x == y)
        out.update({
            "direction_correct": int(correct), "direction_n": int(valid.sum()),
            "direction_acc_pct": float(correct / valid.sum() * 100) if valid.sum() else None,
            "actual_up": ad.count("up"), "actual_down": ad.count("down"), "actual_flat": ad.count("flat"),
            "pred_up": pd_.count("up"), "pred_down": pd_.count("down"), "pred_flat": pd_.count("flat"),
        })
    else:
        out.update({"direction_correct": None, "direction_n": 0, "direction_acc_pct": None})
    return out


def interval_score(y, lo, hi, alpha):
    y, lo, hi = (np.asarray(v, float) for v in (y, lo, hi))
    return (hi - lo) + (2 / alpha) * np.maximum(lo - y, 0) + (2 / alpha) * np.maximum(y - hi, 0)


def interval_metrics(y, lo, hi, level_pct: float) -> dict:
    y, lo, hi = (np.asarray(v, float) for v in (y, lo, hi))
    n = len(y)
    if n == 0:
        return {"n": 0}
    hit = (lo <= y) & (y <= hi)
    alpha = 1 - level_pct / 100
    width = hi - lo
    sy = y.sum()
    cov = float(hit.mean() * 100)
    return {
        "n": int(n), "hits": int(hit.sum()), "coverage_pct": cov,
        "lower_misses": int((y < lo).sum()), "upper_misses": int((y > hi).sum()),
        "mean_width": float(width.mean()),
        "relative_width_pct": float(width.sum() / sy * 100) if sy > 0 else None,
        "mean_interval_score": float(interval_score(y, lo, hi, alpha).mean()),
        "target_coverage_pct": level_pct,
        "status": "AT_OR_ABOVE_TARGET" if cov >= level_pct else "UNDER_TARGET",
    }

"""Adaptive learning & error correction (F09, ML-RESEARCH-AD01).

Every method is a strictly sequential loop: the adjusted forecast for period t is
computed from state built with actuals < t; only afterwards is actual[t] revealed
and the state updated. The unadjusted baseline is always kept.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .metrics import point_metrics


def ew_bias(actual, base, alpha: float = 0.3, mode: str = "multiplicative") -> pd.DataFrame:
    a, p = np.asarray(actual, float), np.asarray(base, float)
    b = 0.0
    rows = []
    for t in range(len(p)):
        adj = p[t] * (1 + b) if mode == "multiplicative" else p[t] + b
        rows.append({"t": t, "prediction": adj, "coef_before": b})
        e = (a[t] / p[t] - 1) if mode == "multiplicative" and p[t] != 0 else (a[t] - p[t])   # revealed after forecast
        b = (1 - alpha) * b + alpha * e
        rows[-1]["coef_after"] = b
    return pd.DataFrame(rows)


def residual_correction(actual, base, k: int = 3, mode: str = "multiplicative") -> pd.DataFrame:
    a, p = np.asarray(actual, float), np.asarray(base, float)
    hist = []
    rows = []
    for t in range(len(p)):
        c = float(np.mean(hist[-k:])) if len(hist) >= k else 0.0
        adj = p[t] * (1 + c) if mode == "multiplicative" else p[t] + c
        rows.append({"t": t, "prediction": adj, "coef_before": c, "active": len(hist) >= k})
        hist.append((a[t] / p[t] - 1) if mode == "multiplicative" and p[t] != 0 else (a[t] - p[t]))
    return pd.DataFrame(rows)


def rls_online(actual, base, prev_actual, lam: float = 0.95, delta: float = 100.0) -> pd.DataFrame:
    """Online learning: recursive least squares with forgetting factor λ on
    y_t/y_{t-1} ≈ w0 + w1 · ŷ_t/y_{t-1}. Starts at identity mapping (w=[0,1])."""
    a, p, pv = (np.asarray(v, float) for v in (actual, base, prev_actual))
    w = np.array([0.0, 1.0])
    P = np.eye(2) * delta
    rows = []
    for t in range(len(p)):
        x = np.array([1.0, p[t] / pv[t]])
        adj = pv[t] * float(w @ x)
        rows.append({"t": t, "prediction": adj, "w0_before": w[0], "w1_before": w[1]})
        z = a[t] / pv[t]                                   # revealed after forecast
        Px = P @ x
        g = Px / (lam + x @ Px)
        w = w + g * (z - w @ x)
        P = (P - np.outer(g, Px)) / lam
        rows[-1].update({"w0_after": w[0], "w1_after": w[1]})
    return pd.DataFrame(rows)


def adaptive_ensemble(actual, candidates: dict, k: int = 6, power: float = 1.0) -> pd.DataFrame:
    """Dynamic weights ∝ 1 / (rolling MAE over last k revealed periods)^power; equal at start."""
    names = list(candidates)
    P = np.column_stack([np.asarray(candidates[n], float) for n in names])
    a = np.asarray(actual, float)
    errs = []
    rows = []
    for t in range(len(a)):
        if errs:
            mae = np.mean(np.abs(np.array(errs[-k:])), axis=0)
            inv = 1 / np.maximum(mae, 1e-12) ** power
            wts = inv / inv.sum()
        else:
            wts = np.repeat(1 / len(names), len(names))
        rows.append({"t": t, "prediction": float(P[t] @ wts), **{f"w_{n}": float(v) for n, v in zip(names, wts)}})
        errs.append(P[t] - a[t])                            # revealed after forecast
    return pd.DataFrame(rows)


def champion_challenger(actual, champion: str, candidates: dict, k: int = 6, margin: float = 0.10) -> pd.DataFrame:
    """Switch champion only if a challenger's rolling MAE (last k, all revealed) is lower by > margin."""
    names = list(candidates)
    a = np.asarray(actual, float)
    P = {n: np.asarray(v, float) for n, v in candidates.items()}
    cur = champion
    rows = []
    for t in range(len(a)):
        rows.append({"t": t, "prediction": float(P[cur][t]), "champion": cur, "switched": False})
        if t + 1 >= k:
            window = slice(t + 1 - k, t + 1)               # includes t, which is now revealed
            mae = {n: float(np.mean(np.abs(P[n][window] - a[window]))) for n in names}
            best = min(mae, key=mae.get)
            if best != cur and mae[best] < mae[cur] * (1 - margin):
                rows[-1]["switched_after"] = f"{cur}→{best}"
                cur = best
    return pd.DataFrame(rows)


def evaluate_adjusted(actual, base, adjusted, prev_actual) -> dict:
    mb = point_metrics(actual, base, prev_actual)
    ma = point_metrics(actual, adjusted, prev_actual)
    improved = (ma["mae"] is not None and mb["mae"] is not None and ma["mae"] < mb["mae"]
                and ma["wape_pct"] < mb["wape_pct"])
    return {"base": mb, "adjusted": ma, "improved": bool(improved),
            "decision": "ADOPT_CANDIDATE" if improved else "KEEP_BASELINE",
            "delta_mae": (ma["mae"] - mb["mae"]) if ma["mae"] is not None else None,
            "delta_wape_pp": (ma["wape_pct"] - mb["wape_pct"]) if ma["wape_pct"] is not None else None}


def run_all(actual, base, prev_actual, candidates: Optional[dict] = None, base_name: str = "base", settings: Optional[dict] = None) -> dict:
    s = {"alpha": 0.3, "k_resid": 3, "lam": 0.95, "k_ens": 6, "k_cc": 6, "margin": 0.10, "mode": "multiplicative", **(settings or {})}
    out = {
        "EW Bias Correction": ew_bias(actual, base, s["alpha"], s["mode"]),
        "Residual Correction": residual_correction(actual, base, s["k_resid"], s["mode"]),
        "Online Learning (RLS)": rls_online(actual, base, prev_actual, s["lam"]),
    }
    if candidates and len(candidates) >= 2:
        out["Adaptive Ensemble"] = adaptive_ensemble(actual, candidates, s["k_ens"])
        out["Champion/Challenger"] = champion_challenger(actual, base_name, candidates, s["k_cc"], s["margin"])
    evals = {name: evaluate_adjusted(actual, base, df["prediction"].to_numpy(), prev_actual) for name, df in out.items()}
    return {"paths": out, "evaluation": evals, "settings": s}

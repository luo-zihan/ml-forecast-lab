"""Data & model drift monitoring (F10). Thresholds are research settings, configurable."""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .config import RESEARCH_SETTINGS
from .dataset import Dataset, season_position


def psi(ref, cur, bins: int = 5) -> Optional[float]:
    ref = np.asarray([x for x in ref if np.isfinite(x)], float)
    cur = np.asarray([x for x in cur if np.isfinite(x)], float)
    if len(ref) < 2 * bins or len(cur) < bins:
        return None
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return None
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    eps = 1e-4
    r, c = np.maximum(r, eps), np.maximum(c, eps)
    return float(np.sum((c - r) * np.log(c / r)))


def ks(ref, cur) -> Optional[dict]:
    from scipy.stats import ks_2samp
    ref = [x for x in ref if np.isfinite(x)]
    cur = [x for x in cur if np.isfinite(x)]
    if len(ref) < 5 or len(cur) < 5:
        return None
    r = ks_2samp(ref, cur)
    return {"statistic": float(r.statistic), "p_value": float(r.pvalue)}


def _level(v, settings):
    if v is None:
        return "樣本不足"
    if v >= settings["psi_alert"]:
        return "顯著變化"
    if v >= settings["psi_warning"]:
        return "輕度變化"
    return "穩定"


def distribution_drift(ds: Dataset, sid: str, ref_end, cur_start, cur_end=None, settings: Optional[dict] = None) -> pd.DataFrame:
    s = {**RESEARCH_SETTINGS, **(settings or {})}
    f = ds.contiguous(sid)
    f["y_mom_growth"] = f["y"] / f["y"].shift(1) - 1
    ref = f[f["period"] <= pd.Timestamp(ref_end)]
    cur = f[(f["period"] >= pd.Timestamp(cur_start)) & ((f["period"] <= pd.Timestamp(cur_end)) if cur_end else True)]
    rows = []
    cols = ["y", "y_mom_growth"] + ds.feature_cols
    for c in cols:
        rv, cv = ref[c].to_numpy(float), cur[c].to_numpy(float)
        p = psi(rv, cv)
        k = ks(rv, cv)
        rows.append({"變數": {"y": "目標水準 y", "y_mom_growth": "目標月成長率"}.get(c, c), "參考期 n": int(np.isfinite(rv).sum()), "近期 n": int(np.isfinite(cv).sum()),
                     "參考期平均": float(np.nanmean(rv)) if np.isfinite(rv).any() else None, "近期平均": float(np.nanmean(cv)) if np.isfinite(cv).any() else None,
                     "PSI": p, "PSI 判讀": _level(p, s), "KS 統計量": k["statistic"] if k else None, "KS p-value": k["p_value"] if k else None,
                     "KS 判讀": ("樣本不足" if not k else ("分布不同（p<α）" if k["p_value"] < s["ks_alpha"] else "未偵測到差異"))})
    out = pd.DataFrame(rows)
    out.attrs["note"] = "水準變數有趨勢時 PSI 必然升高，不等於模型失效；成長率較適合判讀分布變化。樣本少於 10 時不計算 PSI。"
    return out


def rolling_errors(rows: pd.DataFrame, window: int = 6) -> pd.DataFrame:
    r = rows[rows["status"] == "OK"].copy() if "status" in rows else rows.copy()
    r["abs_err"] = (r["prediction"] - r["actual"]).abs()
    r["dir_ok"] = (np.sign(r["prediction"] - r["prev_actual"]) == np.sign(r["actual"] - r["prev_actual"])).astype(float)
    r["rolling_mae"] = r["abs_err"].rolling(window, min_periods=window).mean()
    r["rolling_wape_pct"] = r["abs_err"].rolling(window, min_periods=window).sum() / r["actual"].abs().rolling(window, min_periods=window).sum() * 100
    r["rolling_direction_pct"] = r["dir_ok"].rolling(window, min_periods=window).mean() * 100
    r["cum_error"] = (r["prediction"] - r["actual"]).cumsum()
    return r


def seasonal_profile(ds: Dataset, sid: str, ranges: dict) -> pd.DataFrame:
    """Seasonal index: value / same-year mean × 100, averaged by season position (descriptive)."""
    f = ds.series(sid).copy()
    f["year"] = f["period"].dt.year
    f["pos"] = season_position(f["period"], ds.freq, ds.meta.season_length) + 1
    f["idx"] = f["y"] / f.groupby("year")["y"].transform("mean") * 100
    out = []
    for name, (a, b) in ranges.items():
        sub = f[(f["period"] >= pd.Timestamp(a)) & (f["period"] <= pd.Timestamp(b))]
        g = sub.groupby("pos")["idx"].mean()
        for pos, v in g.items():
            out.append({"期間": name, "季節位置": int(pos), "季節指數": float(v)})
    return pd.DataFrame(out)


def health(rolling: pd.DataFrame, reference_wape: Optional[float], settings: Optional[dict] = None, anomalies: int = 0) -> dict:
    s = {**RESEARCH_SETTINGS, **(settings or {})}
    if reference_wape is None or rolling["rolling_wape_pct"].notna().sum() == 0:
        return {"status": "INSUFFICIENT", "status_zh": "樣本不足，無法判斷", "recommendation": "累積更多已揭露實際值後再評估。", "consecutive": 0}
    thr = reference_wape * s["degradation_ratio"]
    over = (rolling["rolling_wape_pct"] > thr).to_numpy()
    run = best = 0
    for o in over:
        run = run + 1 if o else 0
        best = max(best, run)
    current_run = 0
    for o in over[::-1]:
        if not o:
            break
        current_run += 1
    latest = float(rolling["rolling_wape_pct"].dropna().iloc[-1])
    k = s["degradation_consecutive"]
    if current_run >= k:
        st, zh = "DEGRADED", "效能持續下降"
        rec = f"最近 {current_run} 期滾動 WAPE 持續高於參考 {reference_wape:.2f}% × {s['degradation_ratio']}；建議以新資料重新訓練並重新比較候選模型（含基準），通過驗證才替換。"
    elif best >= k:
        st, zh = "RECOVERED", "曾持續下降、目前已回落"
        rec = "歷史上曾出現持續劣化；持續觀察，暫不強制更新。"
    elif over.any():
        st, zh = "WATCH", "觀察中（未達連續門檻）"
        rec = f"出現高於門檻的期間但未連續 {k} 期；單一異常不判定模型失效。"
    else:
        st, zh = "STABLE", "穩定"
        rec = "未偵測到持續劣化；維持現有模型。"
    return {"status": st, "status_zh": zh, "recommendation": rec, "threshold_wape_pct": thr, "latest_rolling_wape_pct": latest,
            "max_consecutive_over": int(best), "current_consecutive_over": int(current_run), "reference_wape_pct": reference_wape,
            "anomalies": anomalies, "settings_note": "門檻為研究設定，非正式商業標準。"}

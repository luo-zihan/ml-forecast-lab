"""Rolling-origin backtesting, model comparison, selection lock and test evaluation (F05/F07)."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Optional

import numpy as np
import pandas as pd

from .config import RESEARCH_SETTINGS
from .dataset import Dataset, period_label, shift_period
from .features import FeatureSpec
from .metrics import direction, point_metrics
from .models import SPECS, FitContext, NotApplicable, applicable, clip, learning_curve, make


class LockRequired(PermissionError):
    """Test-period evaluation attempted without a valid SelectionLock."""


@dataclass
class BacktestResult:
    series_id: str
    model_key: str
    params: dict
    phase: str
    window: Optional[int]
    horizon: int
    strategy: str
    refit: str
    status: str                       # OK / PARTIAL / REJECTED
    reason: str
    rows: pd.DataFrame
    metrics: dict
    fit_seconds: float
    diagnostics: dict = field(default_factory=dict)

    @property
    def label(self):
        w = f"·W{self.window}" if self.window else ""
        return f"{self.model_key}{w}"


def target_periods(ds: Dataset, sid: str, phase: str, start=None, end=None) -> list:
    s = ds.series(sid)
    periods = list(s["period"].drop_duplicates())
    if phase == "custom":
        return [p for p in periods if (start is None or p >= pd.Timestamp(start)) and (end is None or p <= pd.Timestamp(end))]
    out = [p for p in periods if ds.split_label(p) == phase]
    if start is not None:
        out = [p for p in out if p >= pd.Timestamp(start)]
    if end is not None:
        out = [p for p in out if p <= pd.Timestamp(end)]
    return out


def _ctx(ds, sid, spec, strategy):
    return FitContext(freq=ds.freq, m=ds.meta.season_length, series_id=sid, feature_spec=spec, strategy=strategy)


def run_backtest(ds: Dataset, sid: str, key: str, params: Optional[dict] = None, phase: str = "validation",
                 window: Optional[int] = None, horizon: int = 1, feature_spec: Optional[FeatureSpec] = None,
                 strategy: str = "recursive", refit: str = "rolling", progress: Optional[Callable] = None,
                 lock: Optional[dict] = None, start=None, end=None, research_replay: bool = False) -> BacktestResult:
    """research_replay=True is reserved for reproducing already-published research numbers or
    already-locked runs; it is never exposed for model selection in the UI."""
    params = dict(params or {})
    if phase == "test":
        _verify_lock(ds, sid, key, params, lock)
    if strategy == "direct":
        if SPECS[key].family not in ("ml", "advanced") or key == "decomposition":
            raise NotApplicable("Direct 策略僅適用機器學習模型；統計/基準模型本身即可多步預測。")
        params["_horizon"] = horizon
    targets = target_periods(ds, sid, phase, start, end)
    if phase == "custom" and not research_replay and lock is None and any(ds.split_label(t) == "test" for t in targets):
        raise LockRequired("自訂評估範圍包含測試期；測試期只能在選模鎖定後評估。")
    frame = ds.contiguous(sid)
    is_global = key.startswith("global_") or key == "bottom_up"
    panel_all = {s: ds.contiguous(s) for s in ds.series_ids()} if is_global else None
    rows, total_fit, model, diag = [], 0.0, None, {}
    first_reason = ""
    for i, t in enumerate(targets):
        origin = shift_period(t, -horizon, ds.freq)
        hist = frame[frame["period"] <= origin]
        if window:
            hist = hist.tail(int(window))
        hist = hist.reset_index(drop=True)
        assert hist.empty or hist["period"].max() < t, "leakage guard: history reaches target period"
        ctx = _ctx(ds, sid, feature_spec, strategy)
        if is_global:
            ctx.panel = {s: f[f["period"] <= origin].reset_index(drop=True) for s, f in panel_all.items()}
        actual = float(frame.loc[frame["period"] == t, "y"].iloc[0])
        rec = {"target_period": period_label(t, ds.freq), "split": ds.split_label(t), "actual": actual,
               "history_start": period_label(hist["period"].iloc[0], ds.freq) if len(hist) else None,
               "history_end": period_label(hist["period"].iloc[-1], ds.freq) if len(hist) else None,
               "train_count": int(hist["y"].notna().sum()), "prev_actual": float(hist["y"].iloc[-1]) if len(hist) else np.nan}
        try:
            if model is None or refit == "rolling":
                t0 = time.perf_counter()
                model = make(key, params).fit(hist, ctx)
                total_fit += time.perf_counter() - t0
                diag = dict(model.diag)
            path = model.predict(hist, horizon, ctx)
            path, neg = clip(path)
            pred = float(path[-1])
            rec.update({"prediction": pred, "absolute_error": abs(actual - pred), "error": pred - actual,
                        "negative_clipped": int(neg > 0), "status": "OK", "reason": ""})
            if "last_components" in getattr(model, "__dict__", {}):
                rec["components"] = json.dumps(model.last_components)
        except NotApplicable as e:
            first_reason = first_reason or str(e)
            rec.update({"prediction": np.nan, "absolute_error": np.nan, "error": np.nan, "negative_clipped": 0,
                        "status": "NOT_APPLICABLE", "reason": str(e)})
            if refit != "rolling":
                model = None
        except Exception as e:  # noqa: BLE001 — record failure evidence, do not hide
            first_reason = first_reason or f"{type(e).__name__}: {e}"
            rec.update({"prediction": np.nan, "absolute_error": np.nan, "error": np.nan, "negative_clipped": 0,
                        "status": "ERROR", "reason": f"{type(e).__name__}: {e}"[:300]})
        if not np.isnan(rec.get("prediction", np.nan)):
            rec["actual_direction"] = direction(actual, rec["prev_actual"])
            rec["predicted_direction"] = direction(rec["prediction"], rec["prev_actual"])
        rows.append(rec)
        if progress:
            progress(i + 1, len(targets), rec)
    df = pd.DataFrame(rows)
    ok = df[df["status"] == "OK"] if len(df) else df
    if len(df) == 0:
        status, reason = "REJECTED", "此階段沒有任何目標期間。"
    elif len(ok) == 0:
        status, reason = "REJECTED", first_reason or "所有期間皆無法預測。"
    elif len(ok) < len(df):
        status, reason = "PARTIAL", f"{len(df)-len(ok)} 個期間無法預測：{first_reason}"
    else:
        status, reason = "OK", ""
    met = point_metrics(ok["actual"], ok["prediction"], ok["prev_actual"]) if len(ok) else point_metrics([], [])
    met["coverage_pct"] = float(len(ok) / len(df) * 100) if len(df) else 0.0
    met["negative_clipped"] = int(ok["negative_clipped"].sum()) if len(ok) else 0
    met["fit_seconds"] = total_fit
    met["complexity"] = diag.get("complexity")
    return BacktestResult(sid, key, params, phase, window, horizon, strategy, refit, status, reason, df, met, total_fit, diag)


# ------------------------------------------------------------------ comparison
def common_periods(results: list[BacktestResult]) -> list[str]:
    sets = [set(r.rows.loc[r.rows["status"] == "OK", "target_period"]) for r in results if r.status != "REJECTED"]
    if not sets:
        return []
    return sorted(set.intersection(*sets))


def leaderboard(results: list[BacktestResult], common: Optional[list] = None) -> pd.DataFrame:
    common = common if common is not None else common_periods(results)
    out = []
    for r in results:
        sp = SPECS[r.model_key]
        row = {"model": r.model_key, "label": r.label, "name": f"{sp.name_zh}", "family": sp.family, "rank": sp.rank,
               "window": r.window or "全部", "status": r.status, "reason": r.reason,
               "n_total": int(len(r.rows)), "coverage_pct": r.metrics.get("coverage_pct"),
               "fit_seconds": r.fit_seconds, "complexity": r.metrics.get("complexity")}
        if r.status != "REJECTED" and common:
            sub = r.rows[r.rows["target_period"].isin(common) & (r.rows["status"] == "OK")]
            m = point_metrics(sub["actual"], sub["prediction"], sub["prev_actual"])
            row.update({k: m.get(k) for k in ("n", "mae", "rmse", "wape_pct", "mape_pct", "bias", "bias_pct", "direction_acc_pct", "direction_correct")})
        out.append(row)
    df = pd.DataFrame(out)
    if "wape_pct" in df.columns:
        df = df.sort_values(["wape_pct", "rank"], na_position="last", kind="mergesort").reset_index(drop=True)
    return df


def select(board: pd.DataFrame) -> dict:
    """Lowest unrounded validation WAPE on common periods; tie -> simpler model (rank)."""
    ok = board[(board["status"] != "REJECTED") & board.get("wape_pct", pd.Series(dtype=float)).notna()]
    if ok.empty:
        return {"selected": None, "reason": "沒有可比較的候選模型。"}
    ok = ok.sort_values(["wape_pct", "rank"], kind="mergesort")
    best = ok.iloc[0]
    base = ok[ok["family"] == "baseline"]
    out = {"selected": best["model"], "label": best["label"], "window": best["window"], "wape_pct": float(best["wape_pct"]),
           "rule": "共同評估期間之驗證 WAPE（未四捨五入）最低；同分取較簡單模型"}
    if not base.empty:
        b = base.iloc[0]
        out["best_baseline"] = b["model"]
        out["best_baseline_wape_pct"] = float(b["wape_pct"])
        out["improvement_vs_baseline_pct"] = float((b["wape_pct"] - best["wape_pct"]) / b["wape_pct"] * 100) if b["wape_pct"] else None
        out["beats_baseline"] = bool(best["wape_pct"] < b["wape_pct"])
    return out


def compare_models(ds: Dataset, sid: str, candidates: list, phase: str = "validation", window: Optional[int] = None,
                   feature_spec: Optional[FeatureSpec] = None, progress: Optional[Callable] = None) -> tuple[pd.DataFrame, list[BacktestResult]]:
    """candidates: list of (key, params). Each model is pre-checked for applicability."""
    results = []
    for j, (key, params) in enumerate(candidates):
        ok, why = applicable(ds, sid, key, params, window, feature_spec)
        if not ok:
            results.append(BacktestResult(sid, key, dict(params or {}), phase, window, 1, "recursive", "rolling", "REJECTED", why,
                                          pd.DataFrame(), {"coverage_pct": 0.0}, 0.0))
        else:
            results.append(run_backtest(ds, sid, key, params, phase, window, feature_spec=feature_spec))
        if progress:
            progress(j + 1, len(candidates), key)
    return leaderboard(results), results


def compare_windows(ds: Dataset, sid: str, candidates: list, windows: list, phase: str = "validation") -> pd.DataFrame:
    results = []
    for w in windows:
        for key, params in candidates:
            ok, why = applicable(ds, sid, key, params, w)
            if not ok:
                results.append(BacktestResult(sid, key, dict(params or {}), phase, w, 1, "recursive", "rolling", "REJECTED", why, pd.DataFrame(), {}, 0.0))
            else:
                results.append(run_backtest(ds, sid, key, params, phase, w))
    common = common_periods(results)
    board = leaderboard(results, common)
    board["common_periods"] = len(common)
    return board


# ------------------------------------------------------------------ selection lock
def make_lock(ds: Dataset, sid: str, key: str, params: dict, board: pd.DataFrame, window: Optional[int] = None,
              feature_spec: Optional[FeatureSpec] = None) -> dict:
    body = {
        "series_id": sid, "model_key": key, "params": {k: v for k, v in (params or {}).items() if not k.startswith("_")},
        "window": window, "feature_spec_sha256": feature_spec.sha256() if feature_spec else None,
        "feature_spec": feature_spec.to_dict() if feature_spec else None,
        "data_sha256": ds.sha256(), "dataset": ds.meta.name, "validation_start": ds.meta.validation_start,
        "test_start": ds.meta.test_start, "created_utc": datetime.now(timezone.utc).isoformat(),
        "leaderboard_sha256": hashlib.sha256(board.to_csv(index=False).encode()).hexdigest(),
        "status": "LOCKED_BEFORE_TEST",
    }
    body["lock_id"] = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()[:16]
    return body


def _verify_lock(ds, sid, key, params, lock):
    if not lock:
        raise LockRequired("測試期評估前必須先完成驗證期選模並鎖定（SelectionLock）。")
    body = {k: v for k, v in lock.items() if k != "lock_id"}
    if hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()[:16] != lock.get("lock_id"):
        raise LockRequired("SelectionLock 內容已被修改，拒絕評估。")
    if lock["data_sha256"] != ds.sha256():
        raise LockRequired("資料 SHA-256 與鎖定時不同，拒絕評估。")
    if lock["series_id"] != sid or lock["model_key"] != key:
        raise LockRequired("要評估的模型與鎖定的選模結果不同；不得在測試期更換模型。")
    clean = {k: v for k, v in (params or {}).items() if not k.startswith("_")}
    if clean != lock["params"]:
        raise LockRequired("模型參數與鎖定時不同；不得依測試期調整參數。")


def evaluate_test(ds: Dataset, lock: dict, validation_wape: Optional[float] = None, test_status: Optional[str] = None) -> dict:
    """test_status (R01 BUG-04, optional): effective status before this evaluation; defaults to the declared meta value."""
    fs = FeatureSpec.from_dict(lock["feature_spec"]) if lock.get("feature_spec") else None
    res = run_backtest(ds, lock["series_id"], lock["model_key"], lock["params"], "test", lock.get("window"), feature_spec=fs, lock=lock)
    status = test_status or ds.meta.test_status
    out = {"result": res, "metrics": res.metrics, "test_status": status, "warnings": []}
    if status == "previously_used":
        out["warnings"].append("此測試期已在既有研究使用，非全新獨立測試。" if ds.meta.test_status == "previously_used"
                               else "此資料版本的測試期已在本工作台評估過，非全新獨立測試。")
    tw = res.metrics.get("wape_pct")
    if validation_wape and tw is not None:
        ratio = tw / validation_wape
        out["generalization_ratio"] = ratio
        if ratio > RESEARCH_SETTINGS["generalization_warning_ratio"]:
            out["warnings"].append(f"泛化能力下降警示：測試 WAPE {tw:.2f}% 為驗證 WAPE {validation_wape:.2f}% 的 {ratio:.2f} 倍（研究門檻 {RESEARCH_SETTINGS['generalization_warning_ratio']}）。")
    return out


# ------------------------------------------------------------------ training center / future
def train_diagnostics(ds: Dataset, sid: str, key: str, params: dict, feature_spec: Optional[FeatureSpec] = None,
                      train_start=None, train_end=None) -> dict:
    """Fit on the training range only; return in-sample errors, diagnostics, learning curve."""
    frame = ds.contiguous(sid)
    end = pd.Timestamp(train_end) if train_end else (shift_period(ds.meta.validation_start, -1, ds.freq) if ds.meta.validation_start else frame["period"].max())
    hist = frame[frame["period"] <= end]
    if train_start:
        hist = hist[hist["period"] >= pd.Timestamp(train_start)]
    hist = hist.reset_index(drop=True)
    ctx = _ctx(ds, sid, feature_spec, "recursive")
    if key.startswith("global_") or key == "bottom_up":
        ctx.panel = {s: ds.contiguous(s).pipe(lambda f: f[f["period"] <= end]).reset_index(drop=True) for s in ds.series_ids()}
    t0 = time.perf_counter()
    mdl = make(key, params).fit(hist, ctx)
    secs = time.perf_counter() - t0
    fitted = mdl.in_sample(hist, ctx)
    ins = None
    if fitted is not None:
        ok = np.isfinite(fitted) & hist["y"].notna().to_numpy()
        ins = point_metrics(hist["y"].to_numpy(float)[ok], np.asarray(fitted)[ok])
        ins["note"] = "訓練期內配適誤差（in-sample）；基準方法為逐期一步預測誤差。通常比驗證誤差樂觀。"
    lc = learning_curve(hist, key, params, ctx)
    return {"model": mdl, "hist": hist, "fitted": fitted, "in_sample": ins, "fit_seconds": secs, "diagnostics": mdl.diag,
            "learning_curve": lc, "train_range": (period_label(hist["period"].iloc[0], ds.freq), period_label(hist["period"].iloc[-1], ds.freq))}


def forecast_future(ds: Dataset, sid: str, key: str, params: dict, horizon: int, strategy: str = "recursive",
                    feature_spec: Optional[FeatureSpec] = None) -> pd.DataFrame:
    frame = ds.contiguous(sid).reset_index(drop=True)
    ctx = _ctx(ds, sid, feature_spec, strategy)
    p = dict(params or {})
    if strategy == "direct":
        p["_horizon"] = horizon
    if key.startswith("global_") or key == "bottom_up":
        ctx.panel = {s: ds.contiguous(s).reset_index(drop=True) for s in ds.series_ids()}
    mdl = make(key, p).fit(frame, ctx)
    path, neg = clip(mdl.predict(frame, horizon, ctx))
    last = frame["period"].iloc[-1]
    return pd.DataFrame({"period": [period_label(shift_period(last, i + 1, ds.freq), ds.freq) for i in range(horizon)],
                         "prediction": path, "data_cutoff": period_label(last, ds.freq), "negative_clipped": neg})

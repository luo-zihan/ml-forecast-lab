"""Generic training engine (F12): one pipeline for any dataset/series.

profile → feature check → validation comparison → selection → lock → test → intervals
→ monitoring → future forecast → tracking. Model choice is never hard-coded by name.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import pandas as pd

from . import intervals as iv
from .backtest import compare_models, evaluate_test, forecast_future, make_lock, select
from .contract import profile
from .dataset import Dataset
from .features import FeatureSpec
from .models import SPECS, applicable
from .monitoring import health, rolling_errors
from .adapters.datasets import BUILTIN
from .tracking import code_sha256, effective_test_status

FAST_DEFAULT = ["last_value", "moving_average", "seasonal_naive", "linear_trend", "seasonal_log_trend", "ses",
                "holt_winters", "ridge", "elastic_net", "random_forest", "gbr", "global_ridge"]


def default_candidates(ds: Dataset, sid: str, include_slow: bool = False) -> list:
    keys = list(FAST_DEFAULT) + (["sarima", "hist_gb", "global_gbr"] if include_slow else [])
    cands = []
    for k in keys:
        p = {}
        cands.append((k, p))
    cols = ds.feature_cols
    cc = next((c for c in cols if "count" in c.lower()), None)
    ac = next((c for c in cols if "avg" in c.lower()), None)
    if cc and ac:
        cands.append(("decomposition", {"count_col": cc, "avg_col": ac, "base": "linear_trend", "window": 7}))
    if ds.meta.additive and len(ds.series_ids()) >= 3:
        cands.append(("bottom_up", {"base": "seasonal_naive"}))
    return cands


def dataset_source(ds: Dataset, dataset_key: Optional[str]) -> str:
    """R01 BUG-06: where the dataset can be rebuilt from — builtin / upload / in_memory."""
    if dataset_key in BUILTIN:
        return "builtin"
    if dataset_key and dataset_key.startswith("upload:") and dataset_key.split(":", 1)[1] == ds.meta.dataset_id:
        return "upload"
    return "in_memory"


def run_config(ds: Dataset, sid: str, cands: list, cands_source: str, window, feature_spec, horizon, experiment, dataset_key) -> dict:
    """R01 BUG-06: the exact configuration of a pipeline run (recorded in the output and the report)."""
    return {"dataset_key": dataset_key, "dataset_source": dataset_source(ds, dataset_key), "dataset_id": ds.meta.dataset_id or None,
            "series_id": sid, "candidates": [[k, {kk: vv for kk, vv in (p or {}).items() if not kk.startswith("_")}] for k, p in cands],
            "candidates_source": cands_source, "window": window, "feature_spec": feature_spec.to_dict() if feature_spec else None,
            "horizon": int(horizon), "experiment": experiment, "code_sha256": code_sha256()}


def run_pipeline(ds: Dataset, sid: str, candidates: Optional[list] = None, window: Optional[int] = None,
                 feature_spec: Optional[FeatureSpec] = None, horizon: int = 6, tracker=None, experiment: str = "pipeline",
                 progress: Optional[Callable] = None, dataset_key: Optional[str] = None) -> dict:
    """dataset_key (R01 BUG-06, optional): workbench key of `ds` ('tw_company', 'upload:<id>', ...);
    recorded so the report can emit a runnable reproduction script."""
    steps = []

    def step(name, status, detail=""):
        steps.append({"步驟": name, "狀態": status, "說明": detail})
        if progress:
            progress(name, status)

    eff = effective_test_status(ds, tracker)       # R01 BUG-04: status before any test evaluation in this run
    out = {"dataset": ds.meta.name, "series_id": sid, "data_sha256": ds.sha256(), "is_synthetic": ds.meta.is_synthetic,
           "test_status": eff["status"], "test_status_before": eff["status"], "test_status_basis": [eff["basis"]],
           "test_status_detail": eff, "steps": steps}
    prof = profile(ds)
    out["profile"] = prof
    if not prof["trainable"]:
        step("1 資料契約檢查", "BLOCKED", "；".join(prof["blocking_reasons"]))
        out["status"] = "BLOCKED"
        return out
    step("1 資料契約檢查", "PASS", f"{prof['n_rows']} 列、{prof['n_series']} 序列")
    m = ds.meta.season_length
    if feature_spec is not None and feature_spec.has_leakage(m):
        step("2 特徵洩漏檢查", "BLOCKED", "特徵設定含資料洩漏")
        out["status"] = "BLOCKED"
        return out
    step("2 特徵洩漏檢查", "PASS", "所有特徵僅使用預測時點前資料" if feature_spec else "使用預設滯後特徵（已驗證）")
    cands = candidates or default_candidates(ds, sid)
    out["config"] = run_config(ds, sid, cands, "caller" if candidates else "engine_default", window, feature_spec, horizon,
                               experiment, dataset_key)
    board, results = compare_models(ds, sid, cands, "validation", window, feature_spec)
    out["leaderboard"], out["validation_results"] = board, results
    n_ok = int((board["status"] != "REJECTED").sum())
    step("3 驗證期模型比較", "PASS" if n_ok else "FAIL", f"{n_ok}/{len(board)} 個模型適用；其餘標示 REJECTED 與原因")
    sel = select(board)
    out["selection"] = sel
    if not sel.get("selected"):
        step("4 選模", "FAIL", sel.get("reason", ""))
        out["status"] = "FAILED"
        return out
    key = sel["selected"]
    params = next(p for k, p in cands if k == key)
    best_res = next(r for r in results if r.model_key == key)
    lock = make_lock(ds, sid, key, params, board, window, feature_spec)
    out["lock"] = lock
    if tracker:
        tracker.save_lock(lock)
    step("4 選模並鎖定", "PASS", f"{SPECS[key].name_zh}（驗證 WAPE {sel['wape_pct']:.2f}%）；lock {lock['lock_id']}")

    test_rows = pd.DataFrame()
    if ds.meta.test_start and any(ds.split_label(p) == "test" for p in ds.series(sid)["period"]):
        te = evaluate_test(ds, lock, sel["wape_pct"], test_status=out["test_status_before"])
        out["test"] = te
        out["test_status"] = "previously_used"         # R01 BUG-04: the test period is disclosed by this run
        out["test_status_basis"].append("this_run")
        test_rows = te["result"].rows
        w = "；".join(te["warnings"])
        step("5 測試期評估（鎖定後一次）", "PASS" if te["result"].status != "REJECTED" else "FAIL",
             f"WAPE {te['metrics'].get('wape_pct') or float('nan'):.2f}%" + (f"；{w}" if w else ""))
    else:
        step("5 測試期評估", "N/A", "資料未設定測試期")

    ok_val = best_res.rows[best_res.rows["status"] == "OK"]
    calib = iv.calibrate((ok_val["actual"] - ok_val["prediction"]).abs().to_numpy())
    out["calibration"] = calib
    if len(test_rows):
        okt = test_rows[test_rows["status"] == "OK"]
        summ, det = iv.evaluate(okt["actual"].to_numpy(), okt["prediction"].to_numpy(), calib, ds.meta.allow_negative)
        out["interval_eval"], out["interval_detail"] = summ, det
    n_cal = sum(1 for c in calib if c["status"] == "CALIBRATED")
    step("6 預測區間校準", "PASS" if n_cal else "INSUFFICIENT", f"{n_cal}/3 個目標覆蓋率可產生有限區間（校準 n={len(ok_val)}）")

    seq = pd.concat([best_res.rows, test_rows], ignore_index=True) if len(test_rows) else best_res.rows
    roll = rolling_errors(seq)
    hl = health(roll, sel["wape_pct"])
    out["rolling"], out["health"] = roll, hl
    step("7 監控", hl["status"], hl["recommendation"])

    try:
        fut = forecast_future(ds, sid, key, params, horizon, feature_spec=feature_spec)
        for c in calib:
            lo, hi = iv.build(fut["prediction"].to_numpy(), c["half_width"], ds.meta.allow_negative)
            fut[f"lower_{c['target_coverage_pct']}"] = lo
            fut[f"upper_{c['target_coverage_pct']}"] = hi
        out["future"] = fut
        step("8 未來預測", "PASS", f"{horizon} 期，資料截止 {fut['data_cutoff'].iloc[0]}；區間半寬固定（未隨期數放大，多步誤差可能更大）")
    except Exception as e:  # noqa: BLE001
        step("8 未來預測", "FAIL", str(e))
    if tracker:
        rid = tracker.log_run(ds, sid, key, params, best_res, None, feature_spec, experiment, lock_id=lock["lock_id"],
                              notes="pipeline validation run")
        out["run_id"] = rid
        if "test" in out:
            rt = tracker.log_run(ds, sid, key, params, out["test"]["result"], None, feature_spec, experiment, lock_id=lock["lock_id"], notes="pipeline test run")
            out["test_run_id"] = rt
        step("9 實驗紀錄", "PASS", f"run {rid}")
    out["status"] = "COMPLETED"
    return out

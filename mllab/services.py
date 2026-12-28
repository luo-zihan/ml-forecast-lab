"""MCP-ready service functions (F15). Pure functions returning JSON-serializable dicts.

Not connected to any MCP server or LLM in this work package. An LLM should only
interpret these verified outputs; it must not invent forecast numbers.
Every response carries: tool, service_version, generated_utc, status, model_version,
target_unit, data_cutoff, metrics (when relevant) and limitations.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from . import intervals as iv
from .adapters.datasets import load_builtin
from .adapters.research import catalog
from .backtest import compare_models, forecast_future, run_backtest, select
from .config import DISCLAIMERS, LAB_VERSION
from .contract import profile
from .dataset import Dataset, period_label
from .models import FAMILY_ZH, SPECS, applicable
from .monitoring import health, rolling_errors
from .reporting import _jsonable
from .tracking import Tracker

SERVICE_VERSION = "ml-lab-services/1.0"
BASE_LIMITS = [DISCLAIMERS["retro"], DISCLAIMERS["not_official"], DISCLAIMERS["scope"]]


def _envelope(tool: str, ds: Optional[Dataset], payload: dict, status: str = "OK", model_version: Optional[str] = None,
              extra_limits: Optional[list] = None) -> dict:
    meta = ds.meta if ds is not None else None
    cutoff = period_label(ds.df["period"].max(), ds.freq) if ds is not None and len(ds.df) else None
    lim = list(BASE_LIMITS) + list(extra_limits or [])
    if meta is not None and meta.test_status == "previously_used":
        lim.append(DISCLAIMERS["previously_used"])
    if meta is not None and meta.is_synthetic:
        lim.append(DISCLAIMERS["synthetic"])
    out = {"tool": tool, "service_version": SERVICE_VERSION, "lab_version": LAB_VERSION, "generated_utc": datetime.now(timezone.utc).isoformat(),
           "status": status, "model_version": model_version, "dataset": meta.name if meta else None,
           "data_sha256": ds.sha256() if ds is not None else None,
           "target_unit": f"{meta.currency} {meta.unit}".strip() if meta else None,
           "metric_definition": meta.metric_definition if meta else None, "data_cutoff": cutoff, **payload, "limitations": lim}
    out = _jsonable(out)
    json.dumps(out, allow_nan=False)        # guarantee serializable
    return out


def _ds(dataset):
    return dataset if isinstance(dataset, Dataset) else load_builtin(dataset)


def _model_version(key, params, ds):
    p = {k: v for k, v in (params or {}).items() if not k.startswith("_")}
    return f"{key}:{json.dumps(p, sort_keys=True)}@data:{ds.sha256()[:12]}"


def get_dataset_profile(dataset) -> dict:
    ds = _ds(dataset)
    p = profile(ds)
    return _envelope("get_dataset_profile", ds, {"profile": {k: p[k] for k in ("n_rows", "n_series", "frequency", "feature_cols", "series", "issues", "trainable", "blocking_reasons")}},
                     "OK" if p["trainable"] else "BLOCKED")


def list_models(dataset=None, series_id: Optional[str] = None) -> dict:
    ds = _ds(dataset) if dataset is not None else None
    rows = []
    for k, s in SPECS.items():
        r = {"model": k, "name_zh": s.name_zh, "name_en": s.name_en, "family": FAMILY_ZH[s.family], "tunable": bool(s.space), "description": s.explain}
        if ds is not None and series_id:
            r["applicable"], r["reason"] = applicable(ds, series_id, k)
        rows.append(r)
    return _envelope("list_models", ds, {"models": rows})


def get_model_metrics(dataset, series_id: str, model: str, params: Optional[dict] = None, phase: str = "validation") -> dict:
    ds = _ds(dataset)
    if phase == "test":
        return _envelope("get_model_metrics", ds, {"error": "測試期指標需透過鎖定流程（compare_models → lock）取得，服務介面不直接開放。"}, "REFUSED")
    ok, why = applicable(ds, series_id, model, params)
    if not ok:
        return _envelope("get_model_metrics", ds, {"series_id": series_id, "model": model, "reason": why}, "REJECTED")
    r = run_backtest(ds, series_id, model, params, phase)
    return _envelope("get_model_metrics", ds, {"series_id": series_id, "model": model, "phase": phase, "metrics": r.metrics, "backtest_status": r.status,
                                               "evaluation_periods": list(r.rows["target_period"])}, r.status, _model_version(model, params, ds),
                     [DISCLAIMERS["wape"]])


def run_forecast(dataset, series_id: str, model: str, params: Optional[dict] = None, horizon: int = 3) -> dict:
    ds = _ds(dataset)
    ok, why = applicable(ds, series_id, model, params)
    if not ok:
        return _envelope("run_forecast", ds, {"series_id": series_id, "model": model, "reason": why}, "REJECTED")
    fut = forecast_future(ds, series_id, model, params or {}, int(horizon))
    val = run_backtest(ds, series_id, model, params, "validation") if ds.meta.validation_start else None
    return _envelope("run_forecast", ds, {"series_id": series_id, "model": model, "forecast_time_utc": datetime.now(timezone.utc).isoformat(),
                                          "forecasts": fut.to_dict(orient="records"),
                                          "validation_metrics": val.metrics if val else None}, "OK", _model_version(model, params, ds), [DISCLAIMERS["wape"]])


def get_prediction_interval(dataset, series_id: str, model: str, params: Optional[dict] = None, horizon: int = 3, levels=(80, 90, 95)) -> dict:
    ds = _ds(dataset)
    ok, why = applicable(ds, series_id, model, params)
    if not ok:
        return _envelope("get_prediction_interval", ds, {"reason": why}, "REJECTED")
    val = run_backtest(ds, series_id, model, params, "validation")
    okr = val.rows[val.rows["status"] == "OK"]
    calib = iv.calibrate((okr["actual"] - okr["prediction"]).abs().to_numpy(), tuple(levels))
    fut = forecast_future(ds, series_id, model, params or {}, int(horizon))
    rows = []
    for _, f in fut.iterrows():
        r = {"period": f["period"], "prediction": float(f["prediction"])}
        for c in calib:
            lo, hi = iv.build([f["prediction"]], c["half_width"], ds.meta.allow_negative)
            r[f"interval_{c['target_coverage_pct']}"] = None if c["half_width"] is None else [float(lo[0]), float(hi[0])]
        rows.append(r)
    st = "OK" if all(c["status"] == "CALIBRATED" for c in calib) else "PARTIAL"
    return _envelope("get_prediction_interval", ds, {"series_id": series_id, "model": model, "method": "PI01 秩規則：驗證期絕對殘差經驗分位數",
                                                     "calibration": calib, "intervals": rows}, st, _model_version(model, params, ds),
                     [DISCLAIMERS["interval"], "區間半寬未隨預測步數放大；多步誤差可能更大。"])


def get_model_health(dataset, series_id: str, model: str, params: Optional[dict] = None) -> dict:
    ds = _ds(dataset)
    val = run_backtest(ds, series_id, model, params, "validation")
    if val.status == "REJECTED":
        return _envelope("get_model_health", ds, {"reason": val.reason}, "REJECTED")
    roll = rolling_errors(val.rows)
    h = health(roll, val.metrics.get("wape_pct"))
    return _envelope("get_model_health", ds, {"series_id": series_id, "model": model, "health": h, "scope": "驗證期回溯監控（測試期需鎖定後於 UI 評估）"},
                     "OK", _model_version(model, params, ds))


def compare_models_service(dataset, series_id: str, models: Optional[list] = None) -> dict:
    ds = _ds(dataset)
    keys = models or ["last_value", "moving_average", "seasonal_naive", "linear_trend", "seasonal_log_trend"]
    board, _ = compare_models(ds, series_id, [(k, {}) for k in keys], "validation")
    sel = select(board)
    return _envelope("compare_models", ds, {"series_id": series_id, "phase": "validation", "leaderboard": board, "selection": sel}, "OK", None, [DISCLAIMERS["wape"]])


def get_experiment_summary(tracker: Optional[Tracker] = None, limit: int = 20) -> dict:
    tr = tracker or Tracker()
    runs = tr.runs().head(limit)
    cols = [c for c in ("run_id", "experiment", "created_utc", "dataset", "series_id", "model_key", "eval_phase", "eval_range", "status", "lock_id", "is_synthetic") if c in runs.columns]
    research = [{"id": c["id"], "title": c["title"], "status": c["status"], "status_zh": c["status_zh"]} for c in catalog(load=False)]
    return _envelope("get_experiment_summary", None, {"runs": runs[cols], "research_packages": research, "active_events": tr.events().tail(limit)})


SERVICES = {
    "get_dataset_profile": get_dataset_profile, "list_models": list_models, "get_model_metrics": get_model_metrics,
    "run_forecast": run_forecast, "get_prediction_interval": get_prediction_interval, "get_model_health": get_model_health,
    "compare_models": compare_models_service, "get_experiment_summary": get_experiment_summary,
}

"""Optuna hyper-parameter search on inner rolling folds of the TRAINING period only (F06).

Validation is used afterwards to compare default vs tuned; the test period is never
visible (the dataset passed to the objective is physically truncated before
validation_start and asserted).
"""
from __future__ import annotations

import platform
import sys
import time
from typing import Callable, Optional

import numpy as np
import pandas as pd

from .backtest import run_backtest
from .config import RESEARCH_SETTINGS
from .dataset import Dataset, DatasetMeta
from .features import FeatureSpec
from .models import SPECS


class TuningError(ValueError):
    pass


def trial_cap(n_train: int) -> int:
    """Upper bound on trials by sample size, to avoid unreasonable searches on tiny data."""
    if n_train < 36:
        return 10
    if n_train < 72:
        return 25
    return 50


def training_only(ds: Dataset) -> Dataset:
    if not ds.meta.validation_start:
        raise TuningError("調參需要先設定驗證期起點，以確保驗證/測試期不參與搜尋。")
    cut = pd.Timestamp(ds.meta.validation_start)
    df = ds.df[ds.df["period"] < cut].copy()
    meta = DatasetMeta(**{**ds.meta.to_dict(), "validation_start": None, "test_start": None})
    tr = Dataset(df=df, meta=meta)
    assert tr.df["period"].max() < cut, "tuning data reaches validation period"
    return tr


def inner_targets(tr: Dataset, sid: str) -> list:
    periods = list(tr.series(sid)["period"])
    k = min(12, max(3, len(periods) // 5))
    return periods[-k:]


def _suggest(trial, name, spec):
    kind = spec[0]
    if kind == "int":
        return trial.suggest_int(name, int(spec[1]), int(spec[2]))
    if kind == "float":
        return trial.suggest_float(name, float(spec[1]), float(spec[2]), log=bool(spec[3]) if len(spec) > 3 else False)
    if kind == "cat":
        return trial.suggest_categorical(name, list(spec[1]))
    raise TuningError(f"未知參數型態 {kind}")


def tune(ds: Dataset, sid: str, key: str, space: Optional[dict] = None, n_trials: int = 20, timeout: int = 60,
         metric: str = "wape_pct", seed: int = RESEARCH_SETTINGS["seed"], feature_spec: Optional[FeatureSpec] = None,
         progress: Optional[Callable] = None, compare_on_validation: bool = True) -> dict:
    import optuna

    space = dict(space if space is not None else SPECS[key].space)
    if not space:
        raise TuningError(f"{key} 沒有可調整的超參數（固定方法），不需自動調參。")
    if metric not in ("wape_pct", "mae", "rmse"):
        raise TuningError("最佳化目標僅支援 wape_pct / mae / rmse。")
    tr = training_only(ds)
    n_train = len(tr.series(sid))
    cap = trial_cap(n_train)
    capped = n_trials > cap
    n_trials = min(int(n_trials), cap)
    timeout = min(int(timeout), RESEARCH_SETTINGS["tuning_timeout_max"])
    targets = inner_targets(tr, sid)
    if len(targets) < 3:
        raise TuningError("訓練期太短，無法建立內層驗證折。")
    start, end = targets[0], targets[-1]
    defaults = dict(SPECS[key].defaults)

    def objective(trial):
        params = dict(defaults)
        for name, spec in space.items():
            params[name] = _suggest(trial, name, spec)
        res = run_backtest(tr, sid, key, params, "custom", start=start, end=end, feature_spec=feature_spec)
        trial.set_user_attr("status", res.status)
        trial.set_user_attr("inner_n", int(res.metrics.get("n") or 0))
        if res.status != "OK" or res.metrics.get(metric) is None:
            trial.set_user_attr("reason", res.reason[:200])
            raise optuna.TrialPruned(res.reason[:200])
        return float(res.metrics[metric])

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    cb = []
    if progress:
        cb.append(lambda st, t: progress(len(st.trials), n_trials, t))
    t0 = time.perf_counter()
    study.optimize(objective, n_trials=n_trials, timeout=timeout, callbacks=cb, catch=(Exception,))
    elapsed = time.perf_counter() - t0
    rows = []
    for t in study.trials:
        rows.append({"trial": t.number, "state": t.state.name, metric: t.value, **{f"param_{k}": v for k, v in t.params.items()},
                     "duration_s": t.duration.total_seconds() if t.duration else None, "note": t.user_attrs.get("reason", "")})
    trials = pd.DataFrame(rows)
    complete = [t for t in study.trials if t.state.name == "COMPLETE"]
    if not complete:
        raise TuningError("沒有任何試驗成功完成（可能所有參數組合皆不適用此資料）。")
    best = {**defaults, **study.best_params}
    importance, imp_note = None, ""
    if len(complete) >= 5 and len(space) >= 2:
        try:
            importance = {k: float(v) for k, v in optuna.importance.get_param_importances(study).items()}
        except Exception as e:  # noqa: BLE001
            imp_note = f"參數重要性無法計算：{e}"
    else:
        imp_note = "完成試驗少於 5 次或只有 1 個參數，參數重要性不具意義，不計算。"
    out = {
        "model": key, "series_id": sid, "metric": metric, "seed": seed, "n_trials_requested_capped": capped, "trial_cap": cap,
        "n_trials_run": len(study.trials), "n_complete": len(complete), "timeout_s": timeout, "elapsed_s": elapsed,
        "inner_folds": [str(p.date()) for p in targets], "train_n": n_train, "space": {k: list(v) if isinstance(v, tuple) else v for k, v in space.items()},
        "best_params": best, "best_inner_value": float(study.best_value), "trials": trials, "importance": importance, "importance_note": imp_note,
        "environment": {"python": sys.version.split()[0], "optuna": optuna.__version__, "platform": platform.platform(), "seed": seed},
        "disclaimer": "最佳化只在訓練期內層折上降低誤差，不保證提升真實未來預測能力；驗證期比較為調參後的第一次檢查，測試期未參與。",
    }
    if compare_on_validation and ds.meta.validation_start:
        d = run_backtest(ds, sid, key, defaults, "validation", feature_spec=feature_spec)
        b = run_backtest(ds, sid, key, best, "validation", feature_spec=feature_spec)
        out["validation_compare"] = pd.DataFrame([
            {"版本": "預設參數", **{k: d.metrics.get(k) for k in ("n", "mae", "rmse", "wape_pct", "direction_acc_pct")}, "status": d.status},
            {"版本": "調參後", **{k: b.metrics.get(k) for k in ("n", "mae", "rmse", "wape_pct", "direction_acc_pct")}, "status": b.status},
        ])
        out["validation_results"] = (d, b)
    return out

"""Lightweight local experiment tracking (F11): SQLite (insert-only) + immutable run folders.

MLflow alternative chosen for minimal dependencies. History is never overwritten:
UPDATE/DELETE are blocked by triggers, run folders use exclusive creation, and
activation/rollback are appended events.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import platform
import sqlite3
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .config import LAB_ROOT, SPEC_PATH, SPEC_VERSION, STORE_ROOT

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(
  run_id TEXT PRIMARY KEY, experiment TEXT, created_utc TEXT, dataset TEXT, dataset_id TEXT, data_sha256 TEXT,
  is_synthetic INTEGER, series_id TEXT, model_key TEXT, params_json TEXT, seed INTEGER, window INTEGER,
  feature_spec_sha256 TEXT, feature_spec_json TEXT, spec_version TEXT, spec_sha256 TEXT, code_sha256 TEXT,
  train_range TEXT, eval_phase TEXT, eval_range TEXT, status TEXT, applicability TEXT, error TEXT,
  fit_seconds REAL, artifact_dir TEXT, model_sha256 TEXT, predictions_sha256 TEXT, env_json TEXT, lock_id TEXT, notes TEXT);
CREATE TABLE IF NOT EXISTS run_metrics(run_id TEXT, phase TEXT, name TEXT, value REAL);
CREATE TABLE IF NOT EXISTS activation_events(event_id INTEGER PRIMARY KEY AUTOINCREMENT, created_utc TEXT,
  series_key TEXT, run_id TEXT, action TEXT, reason TEXT);
CREATE TABLE IF NOT EXISTS selection_locks(lock_id TEXT PRIMARY KEY, created_utc TEXT, json TEXT);
"""
TRIGGERS = [f"CREATE TRIGGER IF NOT EXISTS no_{op.lower()}_{t} BEFORE {op} ON {t} BEGIN SELECT RAISE(ABORT, '歷史紀錄不可修改或刪除（immutable）'); END;"
            for t in ("runs", "run_metrics", "activation_events", "selection_locks") for op in ("UPDATE", "DELETE")]


def code_sha256() -> str:
    h = hashlib.sha256()
    for p in sorted((LAB_ROOT / "mllab").rglob("*.py")):
        h.update(p.relative_to(LAB_ROOT).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------ R01 BUG-04: effective test status
STATUS_BASIS_ZH = {
    "declared": "資料集宣告",
    "lab_test_runs": "實驗庫已有此資料版本的測試期評估紀錄",
    "declared_no_lab_record": "資料集宣告；實驗庫查無此資料版本的測試期評估紀錄",
    "declared_only_unverified": "資料集宣告（未查核實驗庫）",
    "this_run": "本次執行已評估測試期",
}


def effective_test_status(ds, tracker: Optional["Tracker"] = None) -> dict:
    """Effective test-period status (Fix Spec v1.0 §1.1). Never rewrites dataset meta.

    declared previously_used / sealed -> unchanged; declared fresh -> previously_used when the
    experiment store holds any test-phase run for the same data version (data SHA-256)."""
    declared = ds.meta.test_status
    out = {"status": declared, "declared": declared, "basis": "declared", "data_sha256": None,
           "n_test_runs": 0, "first_run_id": None, "first_created_utc": None, "series": []}
    if declared != "fresh":
        return out
    if tracker is None:
        out["basis"] = "declared_only_unverified"
        return out
    out["data_sha256"] = ds.sha256()
    d = tracker.test_disclosures(out["data_sha256"])
    if d.empty:
        out["basis"] = "declared_no_lab_record"
        return out
    out.update(status="previously_used", basis="lab_test_runs", n_test_runs=int(len(d)), first_run_id=str(d["run_id"].iloc[0]),
               first_created_utc=str(d["created_utc"].iloc[0]), series=sorted(set(map(str, d["series_id"]))))
    return out


def describe_test_status(eff: dict) -> str:
    """One-line Traditional Chinese explanation of an effective_test_status() result."""
    txt = STATUS_BASIS_ZH.get(eff.get("basis"), eff.get("basis", ""))
    if eff.get("basis") == "lab_test_runs":
        txt += f"（{eff['n_test_runs']} 筆，首筆 {eff['first_run_id']}，序列 {', '.join(eff['series'])}）"
    return txt


def environment() -> dict:
    import importlib
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "executable": sys.executable}
    for m in ("numpy", "pandas", "sklearn", "statsmodels", "optuna", "scipy"):
        try:
            env[m] = importlib.import_module(m).__version__
        except Exception:  # noqa: BLE001
            env[m] = None
    return env


class Tracker:
    def __init__(self, root: Optional[Path] = None):
        self.root = Path(root or STORE_ROOT)
        (self.root / "runs").mkdir(parents=True, exist_ok=True)
        self.db = self.root / "experiments.db"
        with self._conn() as c:
            c.executescript(SCHEMA)
            for t in TRIGGERS:
                c.execute(t)

    def _conn(self):
        return sqlite3.connect(self.db)

    # ------------------------------------------------------------ write
    def save_lock(self, lock: dict):
        with self._conn() as c:
            c.execute("INSERT INTO selection_locks VALUES (?,?,?)", (lock["lock_id"], lock["created_utc"], json.dumps(lock, ensure_ascii=False, default=str)))

    def log_run(self, ds, sid: str, key: str, params: dict, result=None, model=None, feature_spec=None, experiment: str = "workbench",
                metrics: Optional[dict] = None, lock_id: Optional[str] = None, error: Optional[str] = None, notes: str = "",
                train_range: str = "", seed: Optional[int] = None) -> str:
        from .config import RESEARCH_SETTINGS
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid.uuid4().hex[:6]
        d = self.root / "runs" / run_id
        d.mkdir(parents=False, exist_ok=False)
        files = {}

        def put(name, data: bytes):
            with open(d / name, "xb") as f:
                f.write(data)
            files[name] = _sha(data)

        clean = {k: v for k, v in (params or {}).items() if not k.startswith("_")}
        put("params.json", json.dumps({"model": key, "params": clean, "feature_spec": feature_spec.to_dict() if feature_spec else None}, ensure_ascii=False, indent=2, default=str).encode())
        pred_sha = model_sha = None
        if result is not None and len(result.rows):
            b = result.rows.to_csv(index=False).encode("utf-8")
            put("predictions.csv", b)
            pred_sha = files["predictions.csv"]
        if model is not None:
            put("model.pkl", pickle.dumps(model))
            model_sha = files["model.pkl"]
        mets = dict(metrics or (result.metrics if result is not None else {}))
        phase = result.phase if result is not None else "fit"
        eval_range = ""
        if result is not None and len(result.rows):
            eval_range = f"{result.rows['target_period'].iloc[0]}..{result.rows['target_period'].iloc[-1]}"
        manifest = {"run_id": run_id, "files": files, "data_sha256": ds.sha256(), "code_sha256": code_sha256(), "spec": SPEC_VERSION}
        put("manifest.json", json.dumps(manifest, indent=2).encode())
        spec_sha = _sha(SPEC_PATH.read_bytes()) if SPEC_PATH.exists() else None
        with self._conn() as c:
            c.execute("INSERT INTO runs VALUES (" + ",".join("?" * 30) + ")", (
                run_id, experiment, datetime.now(timezone.utc).isoformat(), ds.meta.name, ds.meta.dataset_id, ds.sha256(), int(ds.meta.is_synthetic),
                sid, key, json.dumps(clean, default=str), seed if seed is not None else RESEARCH_SETTINGS["seed"],
                result.window if result is not None else None, feature_spec.sha256() if feature_spec else None,
                json.dumps(feature_spec.to_dict()) if feature_spec else None, SPEC_VERSION, spec_sha, manifest["code_sha256"],
                train_range, phase, eval_range, result.status if result is not None else ("ERROR" if error else "OK"),
                result.reason if result is not None else "", error, result.fit_seconds if result is not None else None,
                str(d), model_sha, pred_sha, json.dumps(environment()), lock_id, notes))
            for k, v in mets.items():
                if isinstance(v, (int, float, np.floating, np.integer)) and v is not None and np.isfinite(v):
                    c.execute("INSERT INTO run_metrics VALUES (?,?,?,?)", (run_id, phase, k, float(v)))
        return run_id

    def activate(self, run_id: str, series_key: str, reason: str = "", action: str = "activate"):
        if self.get_run(run_id) is None:
            raise KeyError(run_id)
        with self._conn() as c:
            c.execute("INSERT INTO activation_events(created_utc, series_key, run_id, action, reason) VALUES (?,?,?,?,?)",
                      (datetime.now(timezone.utc).isoformat(), series_key, run_id, action, reason))

    def rollback(self, series_key: str, reason: str = "rollback") -> Optional[str]:
        """Re-activate the version that was active before the current one (appends an event)."""
        ev = self.events(series_key)
        if len(ev) < 2:
            return None
        chain = list(ev["run_id"])
        current = chain[-1]
        prev = next((r for r in reversed(chain[:-1]) if r != current), None)
        if prev:
            self.activate(prev, series_key, reason, action="rollback")
        return prev

    # ------------------------------------------------------------ read
    def runs(self) -> pd.DataFrame:
        with self._conn() as c:
            return pd.read_sql_query("SELECT * FROM runs ORDER BY created_utc DESC", c)

    def get_run(self, run_id: str) -> Optional[dict]:
        with self._conn() as c:
            c.row_factory = sqlite3.Row
            r = c.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
            return dict(r) if r else None

    def metrics(self, run_id: str) -> pd.DataFrame:
        with self._conn() as c:
            return pd.read_sql_query("SELECT phase, name, value FROM run_metrics WHERE run_id=?", c, params=(run_id,))

    def events(self, series_key: Optional[str] = None) -> pd.DataFrame:
        with self._conn() as c:
            if series_key:
                return pd.read_sql_query("SELECT * FROM activation_events WHERE series_key=? ORDER BY event_id", c, params=(series_key,))
            return pd.read_sql_query("SELECT * FROM activation_events ORDER BY event_id", c)

    def active(self, series_key: str) -> Optional[str]:
        ev = self.events(series_key)
        return None if ev.empty else ev["run_id"].iloc[-1]

    def test_disclosures(self, data_sha256: str) -> pd.DataFrame:
        """Read-only (R01 BUG-04): test-phase runs already recorded for this data version."""
        with self._conn() as c:
            return pd.read_sql_query("SELECT run_id, created_utc, experiment, series_id, model_key, lock_id FROM runs "
                                     "WHERE eval_phase='test' AND data_sha256=? ORDER BY created_utc, run_id", c, params=(data_sha256,))

    def locks(self) -> pd.DataFrame:
        with self._conn() as c:
            return pd.read_sql_query("SELECT * FROM selection_locks ORDER BY created_utc DESC", c)

    def get_lock(self, lock_id: str) -> Optional[dict]:
        with self._conn() as c:
            r = c.execute("SELECT json FROM selection_locks WHERE lock_id=?", (lock_id,)).fetchone()
            return json.loads(r[0]) if r else None

    def load_model(self, run_id: str):
        r = self.get_run(run_id)
        if not r or not r["model_sha256"]:
            raise FileNotFoundError("此執行沒有儲存模型檔。")
        b = (Path(r["artifact_dir"]) / "model.pkl").read_bytes()
        if _sha(b) != r["model_sha256"]:
            raise ValueError("模型檔 SHA-256 與紀錄不符（檔案可能被修改），拒絕載入。")
        return pickle.loads(b)  # noqa: S301 — only files written by this tracker after SHA verification

    def predictions(self, run_id: str) -> pd.DataFrame:
        r = self.get_run(run_id)
        p = Path(r["artifact_dir"]) / "predictions.csv"
        b = p.read_bytes()
        if r["predictions_sha256"] and _sha(b) != r["predictions_sha256"]:
            raise ValueError("predictions.csv SHA-256 不符。")
        return pd.read_csv(p)

    def reproduce(self, run_id: str, ds) -> dict:
        """Re-run the recorded configuration on the same data and compare predictions."""
        from .backtest import run_backtest
        from .features import FeatureSpec
        r = self.get_run(run_id)
        if r["data_sha256"] != ds.sha256():
            return {"reproducible": False, "reason": "資料 SHA-256 與紀錄不同。"}
        if r["code_sha256"] != code_sha256():
            note = "程式版本已變更（code SHA 不同）；比較結果僅供參考。"
        else:
            note = "程式版本相同。"
        old = self.predictions(run_id)
        fs = FeatureSpec.from_dict(json.loads(r["feature_spec_json"])) if r["feature_spec_json"] else None
        a, b = r["eval_range"].split("..")
        phase = r["eval_phase"] if r["eval_phase"] != "test" else "custom"
        res = run_backtest(ds, r["series_id"], r["model_key"], json.loads(r["params_json"]), phase,
                           r["window"], feature_spec=fs, start=pd.Timestamp(a + ("-01" if len(a) == 7 else "")),
                           end=pd.Timestamp(b + ("-01" if len(b) == 7 else "")), research_replay=bool(r["lock_id"]) or phase != "custom")
        new = res.rows
        ok = old["status"] == "OK"
        diff = float(np.nanmax(np.abs(new.loc[ok.values, "prediction"].to_numpy() - old.loc[ok, "prediction"].to_numpy()))) if ok.any() else 0.0
        return {"reproducible": diff <= 1e-6 * max(1.0, float(old.loc[ok, "actual"].abs().max())), "max_abs_diff": diff, "rows": int(ok.sum()), "note": note}

"""F11 tracking: save/reload, SHA tamper, immutability, rollback, reproduce (AC-F11-1)."""
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from mllab.backtest import forecast_future, run_backtest, train_diagnostics


def _log(tracker, ds, key="ridge"):
    res = run_backtest(ds, "s1", key, {}, "validation")
    mdl = train_diagnostics(ds, "s1", key, {})["model"]
    return tracker.log_run(ds, "s1", key, {}, res, mdl, None, "test"), res, mdl


def test_save_reload_predict_same(tracker, synth):
    rid, res, mdl = _log(tracker, synth)
    loaded = tracker.load_model(rid)
    from mllab.models import FitContext
    hist = synth.contiguous("s1")
    hist = hist[hist["period"] < synth.meta.validation_start].reset_index(drop=True)
    ctx = FitContext(freq="M", m=12)
    assert np.allclose(loaded.predict(hist, 3, ctx), mdl.predict(hist, 3, ctx))
    r = tracker.get_run(rid)
    assert r["data_sha256"] == synth.sha256() and r["code_sha256"] and r["spec_sha256"] and r["seed"] is not None


def test_tampered_model_refused(tracker, synth):
    rid, _, _ = _log(tracker, synth)
    p = Path(tracker.get_run(rid)["artifact_dir"]) / "model.pkl"
    p.chmod(0o666)
    with open(p, "ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError):
        tracker.load_model(rid)


def test_no_overwrite_and_db_immutable(tracker, synth):
    rid, _, _ = _log(tracker, synth)
    d = Path(tracker.get_run(rid)["artifact_dir"])
    with pytest.raises(FileExistsError):
        d.mkdir(exist_ok=False)
    with pytest.raises(FileExistsError):
        open(d / "params.json", "x")
    with sqlite3.connect(tracker.db) as c:
        with pytest.raises(sqlite3.DatabaseError):
            c.execute("UPDATE runs SET status='X' WHERE run_id=?", (rid,))
        with pytest.raises(sqlite3.DatabaseError):
            c.execute("DELETE FROM runs")
        with pytest.raises(sqlite3.DatabaseError):
            c.execute("DELETE FROM run_metrics")


def test_activate_switch_rollback(tracker, synth):
    r1, _, _ = _log(tracker, synth, "ridge")
    r2, _, _ = _log(tracker, synth, "elastic_net")
    tracker.activate(r1, "k")
    tracker.activate(r2, "k")
    assert tracker.active("k") == r2
    assert tracker.rollback("k") == r1
    assert tracker.active("k") == r1
    assert len(tracker.events("k")) == 3       # history preserved


def test_reproduce(tracker, synth):
    rid, _, _ = _log(tracker, synth, "random_forest")
    rep = tracker.reproduce(rid, synth)
    assert rep["reproducible"] and rep["max_abs_diff"] == 0.0
    df = synth.df.copy()
    df.loc[0, "y"] += 1
    assert not tracker.reproduce(rid, synth.with_df(df))["reproducible"]


def test_lock_persisted(tracker, synth):
    from mllab.backtest import compare_models, make_lock
    board, _ = compare_models(synth, "s1", [("last_value", {})])
    lock = make_lock(synth, "s1", "last_value", {}, board)
    tracker.save_lock(lock)
    assert tracker.get_lock(lock["lock_id"])["model_key"] == "last_value"
    with pytest.raises(sqlite3.IntegrityError):
        tracker.save_lock(lock)

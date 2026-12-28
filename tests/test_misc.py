"""F01 adapters, F03 EDA, F13 explain, F14 reporting, F15 services, NFR-03 integrity."""
import json
import re

import numpy as np
import pandas as pd
import pytest

from conftest import make_synth


# ---------------- F01
def test_catalog_statuses_and_metrics():
    from mllab.adapters.research import STATUS_ZH, catalog
    cat = catalog()
    ids = [c["id"] for c in cat]
    assert len(cat) == 10 and "DAILY-SALES" in ids and "ML-RESEARCH-AD01" in ids
    assert all(c["status"] in STATUS_ZH for c in cat)
    assert not any(c["status"] == "DEPLOYMENT_APPROVED" for c in cat)
    tw = next(c for c in cat if c["id"] == "ML-RESEARCH-TW01")
    assert "load_error" not in tw and all(ch["result"] == "PASS" for ch in tw["checks"])
    assert "A2" in tw["best"] and "B3" in tw["best"]
    for c in cat:
        if c["exists"]:
            assert "load_error" not in c, (c["id"], c.get("load_error"))
            assert all(ch["result"] == "PASS" for ch in c.get("checks", [])), c["id"]


def test_pi01_02_batch_evidence():
    from mllab.adapters.research import PI01, cread, jread, latest_batch
    b = latest_batch(PI01 / "pi01_02_output")
    assert b is not None
    m = jread(b / "manifest.json")
    assert m["detail_rows"] == 288 and m["summary_rows"] == 12 and m["recalibrated"] is False and m["reselected"] is False
    assert len(cread(b / "interval_detail.csv")) == 288


def test_ad01_batch_evidence():
    from mllab.adapters.research import AD01, cread, jread, latest_batch
    b = latest_batch(AD01 / "ad01_output")
    assert b is not None
    dec = json.loads((b / "decisions_frozen.json").read_text(encoding="utf-8"))
    assert dec["data_max_period"] == "2023-12" and len(dec["decisions"]) == 4
    assert (b / "decisions_frozen.json").stat().st_mtime <= (b / "summary.csv").stat().st_mtime


def test_sealed_file_refused():
    from mllab.adapters.datasets import TW_NORM, _read
    with pytest.raises(PermissionError):
        _read(TW_NORM / "market_holdout.csv")


# ---------------- F03
def test_eda_mom_yoy(tw):
    from mllab.eda import seasonal_index, series_frame
    f = series_frame(tw, "momo")
    y = f["y"].to_numpy()
    assert f["mom_pct"].iloc[5] == pytest.approx((y[5] / y[4] - 1) * 100)
    assert f["yoy_pct"].iloc[20] == pytest.approx((y[20] / y[8] - 1) * 100)
    si = seasonal_index(tw, "momo", end="2024-01-01")
    assert set(si["split"]) == {"訓練期", "驗證期"}


# ---------------- F13
def test_explain_topics():
    from mllab.explain import TOPICS
    need = {"what_model_learns", "x_and_y", "why_features", "params", "metrics", "why_fail", "overfitting", "tuning_vs_retraining", "intervals", "no_future_data"}
    assert need <= set(TOPICS)
    for t, body in TOPICS.values():
        assert re.search(r"[A-Za-z]{3,}", t + body) and re.search(r"[一-鿿]", body)


# ---------------- F14
@pytest.fixture(scope="module")
def pipe():
    from mllab.adapters.datasets import load_tw_company
    from mllab.engine import run_pipeline
    return run_pipeline(load_tw_company(False), "pchome", [("last_value", {}), ("seasonal_naive", {}), ("seasonal_log_trend", {})], horizon=3)


def test_report_formats(pipe, tmp_path):
    from mllab import reporting
    rep = reporting.build_report(pipe)
    md = reporting.to_markdown(rep)
    for sec in ("資料摘要", "預測任務", "模型比較", "特徵工程", "預測表現", "預測區間", "自適應", "限制", "驗收證據", "可重現步驟"):
        assert sec in md, sec
    assert not re.search(r"準確率\s*[=＝:：]\s*100", md)
    js = json.loads(reporting.to_json(rep))
    assert js["data_summary"]["data_sha256"] == pipe["data_sha256"]
    html = reporting.to_html(rep)
    assert html.startswith("<!DOCTYPE html>") and "<table>" in html
    z = reporting.to_csv_zip(rep)
    import io
    import zipfile
    assert "model_comparison.csv" in zipfile.ZipFile(io.BytesIO(z)).namelist()
    out = reporting.export_all(rep, tmp_path)
    assert len(out["files"]) == 4


# ---------------- F15
def test_services_contract(tracker):
    from mllab import services
    ds = make_synth()
    calls = {
        "get_dataset_profile": lambda: services.get_dataset_profile(ds),
        "list_models": lambda: services.list_models(ds, "s1"),
        "get_model_metrics": lambda: services.get_model_metrics(ds, "s1", "seasonal_naive"),
        "run_forecast": lambda: services.run_forecast(ds, "s1", "seasonal_naive", {}, 3),
        "get_prediction_interval": lambda: services.get_prediction_interval(ds, "s1", "seasonal_naive", {}, 3),
        "get_model_health": lambda: services.get_model_health(ds, "s1", "seasonal_naive"),
        "compare_models": lambda: services.compare_models_service(ds, "s1"),
        "get_experiment_summary": lambda: services.get_experiment_summary(tracker),
    }
    assert set(calls) == set(services.SERVICES)
    for name, fn in calls.items():
        r = fn()
        json.dumps(r, allow_nan=False)
        for k in ("tool", "service_version", "generated_utc", "status", "model_version", "target_unit", "data_cutoff", "limitations"):
            assert k in r, (name, k)
        assert r["limitations"]
    f = calls["run_forecast"]()
    assert f["data_cutoff"] == "2022-12" and len(f["forecasts"]) == 3 and f["model_version"].startswith("seasonal_naive")
    assert any("SYNTHETIC" in x for x in f["limitations"])
    assert services.get_model_metrics(ds, "s1", "seasonal_naive", phase="test")["status"] == "REFUSED"


# ---------------- NFR-03
def test_existing_research_unchanged():
    from mllab import integrity
    s = integrity.summary()
    assert s["files"] == 113 and s["pass"], (s["modified"], s["missing"])

"""F05 model applicability, honest diagnostics (AC-F05-1, AC-F05-2)."""
import numpy as np
import pytest

from conftest import make_synth
from mllab.backtest import forecast_future, run_backtest, train_diagnostics
from mllab.models import SPECS, applicable, applicability_table


def test_short_series_rejections(uci):
    sid = "uci_online_retail_store"
    for k in ("holt_winters", "sarima", "seasonal_naive", "seasonal_log_trend", "ridge", "random_forest", "gbr", "global_ridge"):
        ok, why = applicable(uci, sid, k)
        assert not ok and why, k
    for k in ("last_value", "moving_average", "linear_trend"):
        assert applicable(uci, sid, k)[0], k


def test_rejected_model_never_produces_numbers(uci):
    r = run_backtest(uci, "uci_online_retail_store", "holt_winters", {}, "validation")
    assert r.status == "REJECTED" and r.rows["prediction"].isna().all()


def test_every_model_runs_on_long_synthetic():
    ds = make_synth(n=96)
    for k in SPECS:
        if k in ("decomposition", "bottom_up"):      # need driver columns / additive data: own tests
            continue
        r = run_backtest(ds, "s1", k, {}, "validation", start="2020-01-01", end="2020-03-01")
        assert r.status == "OK", (k, r.reason)
        assert np.isfinite(r.rows["prediction"]).all()


def test_loss_curve_only_when_real(synth):
    g = train_diagnostics(synth, "s1", "gbr", {})
    assert g["diagnostics"]["loss_curve"] and len(g["diagnostics"]["loss_curve"]["values"]) == SPECS["gbr"].defaults["n_estimators"]
    for k in ("ridge", "random_forest", "hist_gb", "last_value", "seasonal_log_trend", "holt_winters"):
        assert train_diagnostics(synth, "s1", k, {})["diagnostics"]["loss_curve"] is None, k


def test_learning_curve_only_ml(synth):
    assert train_diagnostics(synth, "s1", "ridge", {})["learning_curve"] is not None
    assert train_diagnostics(synth, "s1", "linear_trend", {})["learning_curve"] is None


def test_statsmodels_convergence_flag(synth):
    d = train_diagnostics(synth, "s1", "sarima", {})["diagnostics"]
    assert d["converged"] in (True, False)
    assert train_diagnostics(synth, "s1", "ridge", {})["diagnostics"]["converged"] is None


def test_feature_importance(synth):
    assert train_diagnostics(synth, "s1", "random_forest", {})["diagnostics"]["feature_importance"]
    assert train_diagnostics(synth, "s1", "last_value", {})["diagnostics"]["feature_importance"] is None


def test_global_requires_two_series():
    one = make_synth(series=("only",))
    ok, why = applicable(one, "only", "global_ridge")
    assert not ok and "2" in why
    two = make_synth()
    assert run_backtest(two, "s1", "global_ridge", {}, "validation").status == "OK"


def test_decomposition(uci):
    p = {"count_col": "invoice_count", "avg_col": "avg_invoice_gbp", "base": "last_value", "window": 7}
    r = run_backtest(uci, "uci_online_retail_store", "decomposition", p, "validation")
    lv = run_backtest(uci, "uci_online_retail_store", "last_value", {}, "validation")
    assert r.status == "OK"
    # last_value decomposition is algebraically identical to direct last value (DRV01)
    assert np.allclose(r.rows["prediction"], lv.rows["prediction"], rtol=1e-9)


def test_decomposition_rejects_inconsistent(uci):
    p = {"count_col": "invoice_count", "avg_col": "units"}
    r = run_backtest(uci, "uci_online_retail_store", "decomposition", p, "validation")
    assert r.status == "REJECTED"


def test_direct_vs_recursive(synth):
    rec = run_backtest(synth, "s1", "ridge", {}, "validation", horizon=3, strategy="recursive")
    dire = run_backtest(synth, "s1", "ridge", {}, "validation", horizon=3, strategy="direct")
    assert rec.status == "OK" and dire.status == "OK"
    assert not np.allclose(rec.rows["prediction"], dire.rows["prediction"])
    f = forecast_future(synth, "s1", "ridge", {}, 4, "direct")
    assert len(f) == 4 and (f["prediction"] > 0).all()


def test_fixed_vs_rolling_retraining(synth):
    fx = run_backtest(synth, "s1", "seasonal_log_trend", {}, "validation", refit="fixed")
    ro = run_backtest(synth, "s1", "seasonal_log_trend", {}, "validation", refit="rolling")
    assert fx.status == ro.status == "OK"
    assert np.isclose(fx.rows["prediction"].iloc[0], ro.rows["prediction"].iloc[0])
    assert not np.allclose(fx.rows["prediction"], ro.rows["prediction"])
    assert run_backtest(synth, "s1", "holt_winters", {}, "validation", refit="fixed").status != "OK"


def test_negative_clip_counted():
    ds = make_synth()
    df = ds.df.copy()
    m = (df.series_id == "s1") & (df.period >= "2019-07-01") & (df.period < "2020-01-01")
    df.loc[m, "y"] = np.linspace(500, 1, m.sum())
    r = run_backtest(ds.with_df(df), "s1", "linear_trend", {}, "validation", window=4, start="2020-01-01", end="2020-01-01")
    assert r.rows["prediction"].iloc[0] == 0.0 and r.metrics["negative_clipped"] == 1


def test_applicability_table_lists_all(tw):
    t = applicability_table(tw, "momo")
    assert {r["model"] for r in t} == set(SPECS)


def _additive():
    import pandas as pd
    from mllab.dataset import Dataset, DatasetMeta
    a, b = make_synth(series=("A",), seed=3).df, make_synth(series=("B",), seed=4).df
    tot = a.assign(series_id="TOTAL", y=a["y"].to_numpy() + b["y"].to_numpy())
    df = pd.concat([a, b, tot], ignore_index=True)
    meta = DatasetMeta(name="synthetic additive", validation_start="2020-01-01", test_start="2022-01-01", is_synthetic=True, additive=True)
    return Dataset(df, meta)


def test_bottom_up_equals_sum_of_components():
    ds = _additive()
    bu = run_backtest(ds, "TOTAL", "bottom_up", {"base": "seasonal_naive"}, "validation")
    pa = run_backtest(ds, "A", "seasonal_naive", {}, "validation")
    pb = run_backtest(ds, "B", "seasonal_naive", {}, "validation")
    assert bu.status == "OK"
    assert np.allclose(bu.rows["prediction"].to_numpy(), pa.rows["prediction"].to_numpy() + pb.rows["prediction"].to_numpy())
    f = forecast_future(ds, "TOTAL", "bottom_up", {"base": "last_value"}, 3)
    assert len(f) == 3


def test_bottom_up_rejections():
    ds = _additive()
    ok, why = applicable(_non_additive(ds), "TOTAL", "bottom_up")
    assert not ok and "additive" in why
    # declared additive but sums do not reconcile -> rejected at fit, no numbers
    df = ds.df.copy()
    df.loc[df.series_id == "TOTAL", "y"] *= 1.1
    r = run_backtest(ds.with_df(df), "TOTAL", "bottom_up", {}, "validation")
    assert r.status == "REJECTED" and r.rows["prediction"].isna().all()


def _non_additive(ds):
    import dataclasses
    from mllab.dataset import Dataset
    return Dataset(ds.df, dataclasses.replace(ds.meta, additive=False))


def test_bottom_up_in_pipeline_candidates():
    from mllab.engine import default_candidates, run_pipeline
    ds = _additive()
    cands = default_candidates(ds, "TOTAL")
    assert ("bottom_up", {"base": "seasonal_naive"}) in cands
    out = run_pipeline(ds, "TOTAL", [("seasonal_naive", {}), ("bottom_up", {"base": "seasonal_naive"})], horizon=2)
    assert out["status"] == "COMPLETED" and out["is_synthetic"]
    assert (out["leaderboard"].set_index("model").loc["bottom_up", "status"]) != "REJECTED"
    tw_cands = [k for k, _ in default_candidates(__import__("mllab.adapters.datasets", fromlist=["x"]).load_tw_company(False), "momo")]
    assert "bottom_up" not in tw_cands          # companies are not additive components

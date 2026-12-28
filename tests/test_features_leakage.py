"""F04 leakage tests (AC-F04-1, AC-F04-2) + backtest leakage guards."""
import numpy as np
import pandas as pd
import pytest

from conftest import make_synth
from mllab.backtest import LockRequired, run_backtest
from mllab.features import FeatureDef, FeatureSpec, alignment_table, build_features, default_spec, leakage_probe
from mllab.models import NotApplicable


def test_lag0_exog_is_leakage():
    spec = FeatureSpec([FeatureDef("lag", 1), FeatureDef("exog", 0, 1, "ex1")], "relative", {"ex1": 1})
    v = {r["feature"]: r["status"] for r in spec.validate(12)}
    assert v["ex1_lag0"] == "LEAKAGE" and spec.has_leakage(12)


def test_exog_below_publication_lag_is_leakage():
    spec = FeatureSpec([FeatureDef("exog", 2, 1, "ex1")], "relative", {"ex1": 3})
    assert spec.has_leakage(12)
    assert not FeatureSpec([FeatureDef("exog", 3, 1, "ex1")], "relative", {"ex1": 3}).has_leakage(12)


def test_unshifted_rolling_is_leakage():
    spec = FeatureSpec([FeatureDef("rolling_mean", 0, 3)])
    assert spec.has_leakage(12)


def test_known_in_advance_is_flagged_not_blocked():
    spec = FeatureSpec([FeatureDef("exog", 0, 1, "holiday", known_in_advance=True)])
    st = spec.validate(12)[0]["status"]
    assert st == "WARNING_ASSUMED_KNOWN" and not spec.has_leakage(12)


def test_default_spec_clean_and_probe_passes():
    ds = make_synth(with_exog=True)
    frame = ds.contiguous("s1")
    spec = default_spec(len(frame), 12, ["ex1"], {"ex1": 1})
    assert not spec.has_leakage(12)
    for t in (30, 50, 80):
        assert leakage_probe(frame, spec, "M", 12, t)


def test_probe_detects_leaky_feature():
    ds = make_synth(with_exog=True)
    frame = ds.contiguous("s1")
    leaky = FeatureSpec([FeatureDef("exog", 0, 1, "ex1")], "none", {"ex1": 1})
    assert not leakage_probe(frame, leaky, "M", 12, 40)


def test_future_change_does_not_change_past_features():
    ds = make_synth()
    frame = ds.contiguous("s1")
    spec = default_spec(len(frame), 12)
    X1 = build_features(frame, spec, "M", 12)
    f2 = frame.copy()
    f2.loc[60:, "y"] *= 3
    X2 = build_features(f2, spec, "M", 12)
    pd.testing.assert_frame_equal(X1.iloc[:61], X2.iloc[:61])


def test_ml_refuses_leaky_spec():
    ds = make_synth(with_exog=True)
    leaky = FeatureSpec([FeatureDef("lag", 1), FeatureDef("exog", 0, 1, "ex1")], "relative", {"ex1": 1})
    r = run_backtest(ds, "s1", "ridge", {}, "validation", feature_spec=leaky)
    assert r.status == "REJECTED" and "洩漏" in r.reason


def test_backtest_history_ends_before_target(synth):
    r = run_backtest(synth, "s1", "seasonal_log_trend", {}, "validation")
    for row in r.rows.itertuples():
        assert row.history_end < row.target_period


def test_prediction_unaffected_by_target_value(synth):
    """Changing y[t] must not change the forecast for t (only later ones)."""
    r1 = run_backtest(synth, "s1", "ridge", {}, "validation")
    df = synth.df.copy()
    t = pd.Timestamp("2020-06-01")
    df.loc[(df.series_id == "s1") & (df.period == t), "y"] *= 5
    r2 = run_backtest(synth.with_df(df), "s1", "ridge", {}, "validation")
    i = list(r1.rows["target_period"]).index("2020-06")
    assert np.allclose(r1.rows["prediction"].iloc[: i + 1], r2.rows["prediction"].iloc[: i + 1])
    assert not np.isclose(r1.rows["prediction"].iloc[i + 1], r2.rows["prediction"].iloc[i + 1])


def test_custom_range_into_test_requires_lock(synth):
    with pytest.raises(LockRequired):
        run_backtest(synth, "s1", "last_value", {}, "custom", start="2021-06-01", end="2022-06-01")


def test_alignment_table_columns():
    t = alignment_table(default_spec(100, 12), "y[t]", 12)
    assert {"特徵 X", "使用期間", "狀態"} <= set(t.columns) and (t["狀態"] == "OK").all()

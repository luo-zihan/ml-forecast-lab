"""F06 tuning safeguards (AC-F06-1)."""
import pandas as pd
import pytest

from conftest import make_synth
from mllab.tuning import TuningError, training_only, trial_cap, tune


def test_training_only_truncates(synth):
    tr = training_only(synth)
    assert tr.df["period"].max() < pd.Timestamp(synth.meta.validation_start)
    assert tr.meta.validation_start is None and tr.meta.test_start is None


def test_requires_validation_split():
    ds = make_synth(val=None, test=None)
    with pytest.raises(TuningError):
        tune(ds, "s1", "ridge", n_trials=2)


def test_cap_by_sample_size():
    assert trial_cap(20) == 10 and trial_cap(60) == 25 and trial_cap(100) == 50
    ds = make_synth(n=60, val="2018-01-01", test="2019-01-01")     # 36 train months -> cap 25
    out = tune(ds, "s1", "ridge", n_trials=999, timeout=60, compare_on_validation=False)
    assert out["n_trials_requested_capped"] and out["n_trials_run"] <= out["trial_cap"] == 25


def test_seed_reproducible_and_no_test_leak(synth):
    a = tune(synth, "s1", "ridge", n_trials=6, timeout=60)
    b = tune(synth, "s1", "ridge", n_trials=6, timeout=60)
    assert a["best_params"] == b["best_params"]
    assert all(pd.Timestamp(f) < pd.Timestamp(synth.meta.validation_start) for f in a["inner_folds"])
    assert "validation_compare" in a and len(a["validation_compare"]) == 2
    assert "不保證" in a["disclaimer"]


def test_test_period_values_do_not_affect_tuning(synth):
    a = tune(synth, "s1", "elastic_net", n_trials=5, timeout=60, compare_on_validation=False)
    df = synth.df.copy()
    df.loc[df.period >= synth.meta.validation_start, "y"] *= 10
    b = tune(synth.with_df(df), "s1", "elastic_net", n_trials=5, timeout=60, compare_on_validation=False)
    assert a["best_params"] == b["best_params"] and a["best_inner_value"] == b["best_inner_value"]


def test_fixed_method_not_tunable(synth):
    with pytest.raises(TuningError):
        tune(synth, "s1", "last_value")


def test_importance_when_enough_trials(synth):
    out = tune(synth, "s1", "gbr", n_trials=8, timeout=120, compare_on_validation=False)
    assert out["importance"] is None or set(out["importance"]) <= {"n_estimators", "learning_rate", "max_depth"}

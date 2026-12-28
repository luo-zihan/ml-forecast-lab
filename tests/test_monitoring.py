"""F10 monitoring (AC-F10-1)."""
import numpy as np
import pandas as pd

from mllab.monitoring import distribution_drift, health, psi, rolling_errors, seasonal_profile


def _rows(errs, actual=100.0):
    n = len(errs)
    return pd.DataFrame({"target_period": [f"2020-{i+1:02d}" if i < 12 else f"2021-{i-11:02d}" for i in range(n)],
                         "actual": actual, "prediction": actual * (1 + np.asarray(errs)), "prev_actual": actual * 0.99, "status": "OK"})


def test_single_outlier_does_not_trigger_update():
    errs = [0.05] * 20
    errs[10] = 2.0
    h = health(rolling_errors(_rows(errs), window=1), reference_wape=5.0, settings={"degradation_consecutive": 3})
    assert h["status"] in ("WATCH", "STABLE") and h["status"] != "DEGRADED"


def test_persistent_degradation_triggers():
    errs = [0.05] * 12 + [0.20] * 8
    h = health(rolling_errors(_rows(errs), window=3), reference_wape=5.0)
    assert h["status"] == "DEGRADED" and "重新訓練" in h["recommendation"]


def test_recovered_state():
    errs = [0.05] * 6 + [0.3] * 6 + [0.05] * 12
    h = health(rolling_errors(_rows(errs), window=3), reference_wape=5.0)
    assert h["status"] == "RECOVERED"


def test_insufficient():
    h = health(rolling_errors(_rows([0.1, 0.1]), window=6), reference_wape=5.0)
    assert h["status"] == "INSUFFICIENT"


def test_psi_behaviour():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 200)
    assert psi(a, rng.normal(0, 1, 200)) < 0.1
    assert psi(a, rng.normal(2, 1, 200)) > 0.25
    assert psi(a[:5], a[:5]) is None          # sample too small


def test_drift_and_seasonal_on_real(tw):
    d = distribution_drift(tw, "momo", "2020-12-01", "2024-01-01")
    assert {"PSI", "KS p-value"} <= set(d.columns) and len(d) == 2
    sp = seasonal_profile(tw, "momo", {"a": ("2016-01-01", "2020-12-01"), "b": ("2021-01-01", "2023-12-01")})
    assert set(sp["期間"]) == {"a", "b"} and len(sp) == 24

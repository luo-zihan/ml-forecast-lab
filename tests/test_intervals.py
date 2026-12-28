"""F08 PI01 rank rule (AC-F08-1)."""
import numpy as np

from mllab import intervals as iv
from mllab.metrics import interval_score


def test_rank_rule_n36():
    c = iv.calibrate(list(range(1, 37)))
    assert [(x["rank"], x["half_width"]) for x in c] == [(30, 30), (34, 34), (36, 36)]


def test_low_sample_refusal():
    c = iv.calibrate([1, 2, 3])
    assert all(x["status"] == "INSUFFICIENT_CALIBRATION" and x["half_width"] is None for x in c)
    assert iv.min_n_for(80) == 4 and iv.min_n_for(90) == 9 and iv.min_n_for(95) == 19
    c19 = iv.calibrate([0] * 18 + [5])
    assert c19[2]["status"] == "CALIBRATED"
    assert iv.calibrate([0] * 18)[2]["status"] == "INSUFFICIENT_CALIBRATION"


def test_zero_clip_and_bounds():
    lo, hi = iv.build([10, 100], 50)
    assert lo.tolist() == [0.0, 50.0] and hi.tolist() == [60.0, 150.0]
    lo2, _ = iv.build([10], 50, allow_negative=True)
    assert lo2[0] == -40


def test_interval_score_formula():
    s = interval_score([5, 50, 200], [10, 10, 10], [100, 100, 100], 0.2)
    assert np.allclose(s, [90 + 10 * 5, 90, 90 + 10 * 100])


def test_evaluate_coverage_and_misses():
    calib = iv.calibrate([10] * 36)
    summ, det = iv.evaluate(np.array([100, 115, 85, 100]), np.array([100, 100, 100, 100]), calib)
    r = summ.iloc[0]
    assert r["hits"] == 2 and r["upper_misses"] == 1 and r["lower_misses"] == 1 and r["coverage_pct"] == 50
    assert r["status"] == "UNDER_TARGET"


def test_insufficient_not_replaced_by_max():
    summ, det = iv.evaluate(np.array([1.0]), np.array([1.0]), iv.calibrate([1, 2]))
    assert (summ["status"] == "INSUFFICIENT_CALIBRATION").all() and det.empty

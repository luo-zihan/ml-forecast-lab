"""F07 metrics, lock gate, window comparison (AC-F07-1..3)."""
import json
import math

import numpy as np
import pytest

from mllab.backtest import LockRequired, compare_models, compare_windows, evaluate_test, make_lock, run_backtest, select
from mllab.metrics import interval_metrics, point_metrics


def test_point_metrics_hand_computed():
    a, p, prev = [100, 200, 300], [110, 190, 330], [90, 210, 280]
    m = point_metrics(a, p, prev)
    assert m["mae"] == pytest.approx(50 / 3)
    assert m["rmse"] == pytest.approx(math.sqrt((100 + 100 + 900) / 3))
    assert m["wape_pct"] == pytest.approx(50 / 600 * 100)
    assert m["mape_pct"] == pytest.approx((0.1 + 0.05 + 0.1) / 3 * 100)
    assert m["bias"] == pytest.approx(10)
    # directions: actual up,down,up ; pred up,down,up -> 3/3
    assert m["direction_correct"] == 3 and m["direction_acc_pct"] == 100


def test_mape_none_with_zero_actual():
    assert point_metrics([0, 10], [1, 9])["mape_pct"] is None


def test_flat_direction_exact():
    m = point_metrics([10], [10], [10])
    assert m["actual_flat"] == 1 and m["pred_flat"] == 1 and m["direction_correct"] == 1


def test_no_accuracy_wording_in_metrics():
    from mllab.metrics import METRIC_LABELS
    assert not any("準確率" in v and "WAPE" in v for v in METRIC_LABELS.values())


def test_selection_and_lock_gate(synth):
    board, res = compare_models(synth, "s1", [("last_value", {}), ("seasonal_naive", {}), ("seasonal_log_trend", {})])
    sel = select(board)
    assert sel["selected"] in ("last_value", "seasonal_naive", "seasonal_log_trend")
    assert "best_baseline" in sel
    # test evaluation without lock refused
    with pytest.raises(LockRequired):
        run_backtest(synth, "s1", sel["selected"], {}, "test")
    lock = make_lock(synth, "s1", sel["selected"], {}, board)
    out = evaluate_test(synth, lock, sel["wape_pct"])
    assert out["result"].status == "OK" and out["metrics"]["n"] == 12      # 2022-01..2022-12
    # tampered lock / changed data / different model refused
    bad = dict(lock, model_key="last_value" if sel["selected"] != "last_value" else "seasonal_naive")
    with pytest.raises(LockRequired):
        evaluate_test(synth, bad)
    df = synth.df.copy()
    df.loc[0, "y"] += 1
    with pytest.raises(LockRequired):
        evaluate_test(synth.with_df(df), lock)
    with pytest.raises(LockRequired):
        run_backtest(synth, "s1", lock["model_key"], {"k": 9}, "test", lock=lock)


def test_generalization_warning(synth):
    board, _ = compare_models(synth, "s1", [("last_value", {})])
    lock = make_lock(synth, "s1", "last_value", {}, board)
    out = evaluate_test(synth, lock, validation_wape=0.001)
    assert any("泛化" in w for w in out["warnings"])


def test_common_periods_in_window_comparison(uci):
    wb = compare_windows(uci, "uci_online_retail_store", [("last_value", {}), ("linear_trend", {})], [3, 5, 7, None], "validation")
    ok = wb[wb["status"] != "REJECTED"]
    assert (ok["n"] == wb["common_periods"].iloc[0]).all()


def test_rejected_listed_with_reason(uci):
    board, _ = compare_models(uci, "uci_online_retail_store", [("last_value", {}), ("sarima", {})])
    r = board[board["model"] == "sarima"].iloc[0]
    assert r["status"] == "REJECTED" and len(r["reason"]) > 0


def test_independent_series_selection(tw):
    sels = {}
    for sid in ("momo", "pchome"):
        board, _ = compare_models(tw, sid, [("last_value", {}), ("moving_average", {"k": 3}), ("seasonal_naive", {}), ("seasonal_log_trend", {})])
        sels[sid] = select(board)["selected"]
    # TW01: momo B-group winner seasonal_log_trend, pchome seasonal_naive — chosen by data, not by name
    assert sels == {"momo": "seasonal_log_trend", "pchome": "seasonal_naive"}

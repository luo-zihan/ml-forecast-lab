"""Reproducibility vs. frozen research outputs (AC-F05-3)."""
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from mllab.adapters.research import TW05, TW06
from mllab.backtest import run_backtest
from mllab.config import PROTOTYPE_ROOT, RESEARCH_ROOT

TW_METHODS = {"A1": ("last_value", {}, 7), "A2": ("moving_average", {"k": 3}, 7), "A3": ("linear_trend", {}, 7),
              "B1": ("linear_trend", {}, None), "B2": ("seasonal_naive", {}, None), "B3": ("seasonal_log_trend", {}, None)}


@pytest.mark.parametrize("company", ["momo", "pchome"])
@pytest.mark.parametrize("code", list(TW_METHODS))
def test_tw01_validation_predictions(tw, company, code):
    vp = pd.read_csv(TW05 / "validation_predictions.csv", encoding="utf-8-sig")
    k, p, w = TW_METHODS[code]
    r = run_backtest(tw, company, k, p, "validation", w)
    ref = vp[(vp.company == company) & (vp.method == code)].sort_values("target_month")
    assert list(r.rows["target_period"]) == list(ref["target_month"])
    assert list(r.rows["history_start"]) == list(ref["history_start"])
    assert list(r.rows["train_count"]) == list(ref["train_count"])
    assert np.allclose(r.rows["prediction"], ref["prediction"], rtol=1e-8, atol=0)
    vm = pd.read_csv(TW05 / "validation_metrics.csv", encoding="utf-8-sig")
    ref_w = vm[(vm.company == company) & (vm.method == code)]["wape_pct"].iloc[0]
    assert abs(r.metrics["wape_pct"] - ref_w) < 1e-8


def test_tw01_holdout_predictions_replay(tw):
    hp = pd.read_csv(TW06 / "holdout_predictions.csv", encoding="utf-8-sig")
    for (c, m), ref in hp.groupby(["company", "method"]):
        k, p, w = TW_METHODS[m]
        r = run_backtest(tw, c, k, p, "custom", w, start="2024-01-01", end="2025-12-01", research_replay=True)
        assert np.allclose(r.rows["prediction"], ref.sort_values("target_month")["prediction"], rtol=1e-8)


def test_p02_validation_mae(uci):
    sel = pd.read_json(PROTOTYPE_ROOT / "ML-PROTOTYPE-02" / "p02_04_validation" / "selection.json", typ="series")
    r = run_backtest(uci, "uci_online_retail_store", "moving_average", {"k": 3}, "custom", start="2011-04-01", end="2011-06-01")
    assert abs(Decimal(str(r.metrics["mae"])) - Decimal(sel["scores_exact_decimal"]["mean_last_3"])) < Decimal("1e-6")


def test_r01_window_mae(uci):
    mc = pd.read_csv(RESEARCH_ROOT / "ML-RESEARCH-01" / "r01_output" / "mae_comparison.csv")
    for w in (3, 5, 7):
        r = run_backtest(uci, "uci_online_retail_store", "linear_trend", {}, "custom", window=w, start="2011-08-01", end="2011-11-01", research_replay=True)
        ref = float(mc[(mc.method == "linear_trend") & (mc.history_months == w)]["mae"].iloc[0])
        assert abs(r.metrics["mae"] - ref) < 1e-6


def test_drv01_decomposed_linear_trend(uci):
    s = pd.read_csv(RESEARCH_ROOT / "ML-RESEARCH-DRV01" / "drv01_02_validation" / "summary.csv")
    ref = float(s[(s.method == "linear_trend_7") & (s.approach == "decomposed")]["mae_gbp"].iloc[0])
    p = {"count_col": "invoice_count", "avg_col": "avg_invoice_gbp", "base": "linear_trend", "window": 7}
    r = run_backtest(uci, "uci_online_retail_store", "decomposition", p, "custom", window=7, start="2011-08-01", end="2011-11-01", research_replay=True)
    assert abs(r.metrics["mae"] - ref) < 1e-4


def test_deterministic_rerun(tw):
    a = run_backtest(tw, "momo", "random_forest", {}, "validation")
    b = run_backtest(tw, "momo", "random_forest", {}, "validation")
    assert np.array_equal(a.rows["prediction"].to_numpy(), b.rows["prediction"].to_numpy())

"""F12 generic engine on two real series + synthetic + blocked data (AC-F12-1)."""
import pandas as pd
import pytest

from conftest import make_synth
from mllab.dataset import Dataset, DatasetMeta
from mllab.engine import run_pipeline

FAST = [("last_value", {}), ("moving_average", {}), ("seasonal_naive", {}), ("linear_trend", {}), ("seasonal_log_trend", {}), ("ridge", {})]


@pytest.mark.parametrize("sid", ["momo", "pchome"])
def test_pipeline_real_series(tw, sid, tracker):
    out = run_pipeline(tw, sid, FAST, horizon=3, tracker=tracker)
    assert out["status"] == "COMPLETED", out["steps"]
    assert out["test_status"] == "previously_used"
    assert any("非全新獨立測試" in w for w in out["test"]["warnings"])
    assert len(out["future"]) == 3 and out["future"]["data_cutoff"].iloc[0] == "2025-12"
    assert out["lock"]["data_sha256"] == tw.sha256()
    assert tracker.get_run(out["run_id"])["series_id"] == sid


def test_independent_models_per_company(tw):
    a = run_pipeline(tw, "momo", FAST, horizon=1)
    b = run_pipeline(tw, "pchome", FAST, horizon=1)
    for out in (a, b):
        lb = out["leaderboard"].dropna(subset=["wape_pct"])
        assert out["selection"]["selected"] == lb.sort_values(["wape_pct", "rank"]).iloc[0]["model"]   # argmin of own data
    assert a["lock"]["series_id"] == "momo" and b["lock"]["series_id"] == "pchome" and a["lock"]["lock_id"] != b["lock"]["lock_id"]
    assert not a["leaderboard"]["wape_pct"].equals(b["leaderboard"]["wape_pct"])


def test_pipeline_nccc_and_uci():
    from mllab.adapters.datasets import load_nccc_market, load_uci_store
    n = load_nccc_market()
    assert n.df["period"].max() == pd.Timestamp("2023-12-01")      # sealed 2024+ not read
    assert run_pipeline(n, "nccc_ec_card_amount", FAST, horizon=2)["status"] == "COMPLETED"
    u = load_uci_store()
    out = run_pipeline(u, "uci_online_retail_store", FAST, horizon=1)
    assert out["status"] == "COMPLETED"
    rej = out["leaderboard"].set_index("model")["status"]
    assert rej["seasonal_naive"] == "REJECTED" and rej["ridge"] == "REJECTED"
    assert any(c["status"] == "INSUFFICIENT_CALIBRATION" for c in out["calibration"])     # only 4 residuals


def test_synthetic_marked():
    out = run_pipeline(make_synth(), "s1", FAST, horizon=2)
    assert out["is_synthetic"] is True


def test_blocked_on_contract_error():
    df = pd.DataFrame({"series_id": "a", "period": pd.date_range("2020-01-01", periods=30, freq="MS"), "y": [1.0] * 29 + [None]})
    out = run_pipeline(Dataset(df, DatasetMeta(name="bad", validation_start="2021-06-01")), "a", FAST)
    assert out["status"] == "BLOCKED" and "leaderboard" not in out

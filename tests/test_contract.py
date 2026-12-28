"""F02 data contract: negative tests and import formats (AC-F02-1, AC-F02-2)."""
import io

import numpy as np
import pandas as pd
import pytest

from mllab.contract import ColumnMapping, ingest, profile, read_table
from mllab.dataset import DatasetMeta
from conftest import make_synth


def _raw(n=30):
    return pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n, freq="MS").strftime("%Y-%m-%d"),
                         "rev": [100.0 + i for i in range(n)], "co": "A"})


def _ingest(raw, **kw):
    meta = DatasetMeta(name="t", validation_start="2021-06-01")
    return ingest(raw, ColumnMapping("date", "rev", kw.pop("series", "co"), kw.pop("feats", []), "M", kw.pop("agg", False)), meta)


def codes(prof):
    return {i["code"] for i in prof["issues"]}


def test_clean_data_trainable():
    ds, iss = _ingest(_raw())
    p = profile(ds, iss)
    assert p["trainable"], p["blocking_reasons"]
    assert p["series"][0]["n_periods"] == 30


def test_missing_target_blocks():
    raw = _raw()
    raw.loc[5, "rev"] = None
    ds, iss = _ingest(raw)
    p = profile(ds, iss)
    assert not p["trainable"] and "TARGET_MISSING" in codes(p)


def test_conflicting_duplicate_blocks():
    raw = pd.concat([_raw(), _raw().iloc[[3]].assign(rev=999.0)])
    ds, iss = _ingest(raw)
    # same month, different raw date? no: same date string -> conflicting duplicate
    p = profile(ds, iss)
    assert not p["trainable"] and "CONFLICTING_DUPLICATES" in codes(p)


def test_negative_target_blocks():
    raw = _raw()
    raw.loc[2, "rev"] = -5
    p = profile(*_ingest(raw))
    assert not p["trainable"] and "NEGATIVE_TARGET" in codes(p)


def test_bad_date_blocks():
    raw = _raw()
    raw.loc[1, "date"] = "not-a-date"
    p = profile(*_ingest(raw))
    assert not p["trainable"] and "BAD_DATE" in codes(p)


def test_non_numeric_target_blocks():
    raw = _raw().astype({"rev": object})
    raw.loc[4, "rev"] = "abc"
    p = profile(*_ingest(raw))
    assert "TARGET_NOT_NUMERIC" in codes(p) and not p["trainable"]


def test_gap_warns_and_is_not_filled():
    raw = _raw().drop(index=[10, 11])
    ds, iss = _ingest(raw)
    p = profile(ds, iss)
    assert "GAPS" in codes(p)
    assert len(ds.df) == 28                    # nothing filled
    assert ds.contiguous("A")["y"].isna().sum() == 2


def test_granularity_error_and_explicit_aggregation():
    raw = pd.DataFrame({"date": ["2020-01-01", "2020-01-15"] * 1 + [f"2020-{m:02d}-01" for m in range(2, 13)],
                        "rev": [1.0] * 13, "co": "A"})
    ds, iss = _ingest(raw)
    assert any(i.code == "GRANULARITY" and i.severity == "ERROR" for i in iss)
    ds2, iss2 = _ingest(raw, agg=True)
    assert any(i.code == "AGGREGATED" for i in iss2)
    assert ds2.series("A")["y"].iloc[0] == 2.0


def test_missing_mapping_column():
    ds, iss = ingest(_raw(), ColumnMapping("date", "nope"), DatasetMeta(name="x"))
    assert ds is None and any(i.code == "MISSING_REQUIRED" for i in iss)


def test_too_short_blocks():
    p = profile(*_ingest(_raw(3)))
    assert not p["trainable"]


def test_csv_and_xlsx_same_sha(tmp_path):
    raw = _raw()
    csv_b = raw.to_csv(index=False).encode("utf-8")
    x = tmp_path / "a.xlsx"
    raw.to_excel(x, index=False)
    d1, _ = _ingest(read_table(csv_b, "a.csv"))
    d2, _ = _ingest(read_table(x.read_bytes(), "a.xlsx"))
    assert d1.sha256() == d2.sha256()


def test_big5_csv():
    raw = pd.DataFrame({"日期": ["2020-01-01", "2020-02-01"], "營收": [1, 2]})
    b = raw.to_csv(index=False).encode("big5")
    assert list(read_table(b, "x.csv").columns) == ["日期", "營收"]


def test_builtin_profiles_trainable(tw, uci):
    assert profile(tw)["trainable"]
    pu = profile(uci)
    assert pu["trainable"]
    app = {r["model"]: r["applicable"] for r in pu["applicability"]["uci_online_retail_store"]}
    assert app["last_value"] and not app["sarima"]


def test_add_total_series_enables_bottom_up():
    from mllab.contract import add_total_series
    from mllab.models import applicable
    ds = make_synth(series=("A", "B"))
    out, msg = add_total_series(ds)
    assert out.meta.additive and out.meta.dataset_id.endswith("-additive")
    a = ds.df[ds.df.series_id == "A"]["y"].to_numpy()
    b = ds.df[ds.df.series_id == "B"]["y"].to_numpy()
    assert np.allclose(out.df[out.df.series_id == "TOTAL"]["y"].to_numpy(), a + b)
    assert applicable(out, "TOTAL", "bottom_up")[0]
    assert not applicable(ds, "A", "bottom_up")[0]
    again, msg2 = add_total_series(out)
    assert again is None and "TOTAL" in msg2

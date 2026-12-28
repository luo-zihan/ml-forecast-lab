"""R01-WP01 G2 regression tests (Spec clarification G2: A1, BUG-01, BUG-03, BUG-05).

All writes go to the isolated test store set up by conftest (ML_LAB_STORE -> temp dir)."""
import hashlib
import json
from pathlib import Path

import pytest

from conftest import make_synth
from mllab import reporting
from mllab.engine import run_pipeline

FAST = [("last_value", {}), ("seasonal_naive", {}), ("seasonal_log_trend", {})]
PAGES = Path(__file__).resolve().parents[1] / "app" / "pages"


def _ds(seed=11, dsid="r01g2a1"):
    ds = make_synth(n=96, series=("A",), seed=seed)
    ds.meta.dataset_id = dsid
    ds.meta.name = f"R01-G2-SYNTHETIC-{dsid}"
    return ds


def _sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ================================================================ A1: G1 addendum (OI-4)
def test_a1_md_status_line_marks_before_and_after(tracker):                 # AC-A1-1
    rep = reporting.build_report(run_pipeline(_ds(), "A", FAST, horizon=1, tracker=tracker))
    line = next(x for x in reporting.to_markdown(rep).splitlines() if "測試期狀態" in x)
    assert "測試期狀態：previously_used（本次執行後）" in line and "評估前：fresh（本次執行前）" in line
    assert "首次評估" in line


def test_a1_json_semantics(tracker):                                         # AC-A1-2
    rep = reporting.build_report(run_pipeline(_ds(seed=12, dsid="r01g2a1b"), "A", FAST, horizon=1, tracker=tracker))
    js = json.loads(reporting.to_json(rep))["data_summary"]
    assert js["test_status"] == js["test_status_after"] == "previously_used"
    assert js["test_status_before"] == "fresh"
    assert js["test_status_semantics"] == {"test_status": "after_run", "test_status_after": "after_run", "test_status_before": "before_run"}


def test_a1_builtin_values_unchanged(tw):                                    # AC-A1-3 (values of existing fields unchanged)
    rep = reporting.build_report(run_pipeline(tw, "pchome", FAST, horizon=1))
    d = rep["data_summary"]
    assert d["test_status"] == d["test_status_before"] == d["test_status_after"] == "previously_used"


# ================================================================ BUG-01: widget key collision (C2-01)
from mllab.config import STORE_ROOT  # noqa: E402


def _write_upload(seed, name=None):
    """Write a SYNTHETIC upload into the isolated test store exactly as p02 does (dataset_id = SHA-256 of the
    uploaded bytes, first 16 hex); returns (key, csv_bytes)."""
    ds = make_synth(n=96, series=("A",), seed=seed)
    data = ds.df.assign(period=ds.df["period"].dt.strftime("%Y-%m-%d")).to_csv(index=False).encode("utf-8")
    dsid = hashlib.sha256(data).hexdigest()[:16]
    ds.meta.dataset_id, ds.meta.name = dsid, name or f"R01-G2-SYNTHETIC-{seed}"
    d = STORE_ROOT / "uploads"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{dsid}.csv", "xb") as fh:
        fh.write(data)
    with open(d / f"{dsid}.meta.json", "xb") as fh:
        fh.write(json.dumps(ds.meta.to_dict(), ensure_ascii=False, indent=2).encode("utf-8"))
    return f"upload:{dsid}", data


def _uploads_snapshot():
    return {p.name: _sha_file(p) for p in sorted((STORE_ROOT / "uploads").iterdir())}


def _p02(key):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(PAGES / "p02_data.py"), default_timeout=300)
    at.session_state["ds_key"] = key
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _upload(at, data, fname="r01-g2-synthetic.csv", name=None):
    at.file_uploader[0].set_value((fname, data, "text/csv")).run()
    for label, v in (("日期欄位", "period"), ("預測目標欄位（Y）", "y"), ("公司／平台／類別欄位（可無）", "series_id")):
        next(s for s in at.selectbox if s.label == label).set_value(v).run()
    next(t for t in at.text_input if t.label.startswith("金額口徑")).set_value("合成資料（工程測試）")
    next(t for t in at.text_input if t.label.startswith("驗證期起點")).set_value("2020-01-01")
    next(t for t in at.text_input if t.label.startswith("測試期起點")).set_value("2022-01-01")
    if name is not None:
        next(t for t in at.text_input if t.label.startswith("資料集名稱")).set_value(name)
    return at.run()


def _add_button(at):
    next(b for b in at.button if b.label.startswith("加入工作台")).click()
    return at.run()


@pytest.fixture(scope="module")
def cur_upload():
    return _write_upload(21)


def test_bug01_reupload_current_dataset_no_duplicate_key(cur_upload):        # AC-01-1
    key, data = cur_upload
    at = _upload(_p02(key), data)
    assert not at.exception, [e.value for e in at.exception]
    app_keys = sorted(s.key for s in at.selectbox if s.key and s.key.startswith("app_"))
    assert len(app_keys) == 2 and {k.split("_")[1] for k in app_keys} == {"current", "upload"}
    assert len({k.split("_")[2] for k in app_keys}) == 1                      # same data SHA shown in both scopes
    assert sum("可訓練" in s.value for s in at.success) == 2


def test_bug01_add_same_content_does_not_rewrite(cur_upload):                # AC-01-2
    key, data = cur_upload
    before = _uploads_snapshot()
    at = _add_button(_upload(_p02(key), data))
    assert not at.exception
    assert any("已匯入過" in i.value for i in at.info)
    assert _uploads_snapshot() == before
    assert next(s.value for s in at.selectbox if s.key == "sb_dataset") == key


def test_bug01_different_content_adds_new_files_only(cur_upload):            # AC-01-3
    key, data = cur_upload
    lines = data.decode("utf-8").splitlines()
    lines[1] = lines[1].rsplit(",", 1)[0] + ",1234.5"
    other = ("\n".join(lines) + "\n").encode("utf-8")
    before = _uploads_snapshot()
    at = _add_button(_upload(_p02(key), other, fname="r01-g2-other.csv"))
    assert not at.exception, [e.value for e in at.exception]
    after = _uploads_snapshot()
    assert all(after[k] == v for k, v in before.items())                      # nothing overwritten
    new = set(after) - set(before)
    oid = hashlib.sha256(other).hexdigest()[:16]
    assert new == {f"{oid}.csv", f"{oid}.meta.json"}


def test_bug01_reruns_and_switching(cur_upload):                             # AC-01-5
    key, _ = cur_upload
    at = _p02(key)
    for k in ("tw_company", key, "uci_store", key):
        next(s for s in at.selectbox if s.key == "sb_dataset").set_value(k).run()
        at.run()
        assert not at.exception, (k, [e.value for e in at.exception])
        assert next(s.value for s in at.selectbox if s.key == "sb_dataset") == k
        assert at.session_state["ds_key"] == k


def test_bug01_profile_scope_is_validated():
    import ui_common as ui
    with pytest.raises(ValueError):
        ui.show_profile({"trainable": True}, "other")

# ================================================================ BUG-01b: same display name, different dataset_id (C2-01b)
@pytest.fixture(scope="module")
def same_name_uploads():
    return [_write_upload(31, name="R01-G2-SAME-NAME")[0], _write_upload(32, name="R01-G2-SAME-NAME")[0]]


def test_bug01b_dataset_labels_unique(same_name_uploads):                    # AC-01-7
    import ui_common as ui
    labels = ui.all_datasets()
    assert len(set(labels.values())) == len(labels)
    assert all(k in labels for k in same_name_uploads)
    for k in same_name_uploads:
        assert k.split(":")[1][:8] in labels[k] and "R01-G2-SAME-NAME" in labels[k]


def test_bug01b_selecting_same_name_loads_that_dataset(same_name_uploads):   # AC-01-8
    import ui_common as ui
    at = _p02("tw_company")
    for k in same_name_uploads + list(reversed(same_name_uploads)):
        next(s for s in at.selectbox if s.key == "sb_dataset").set_value(k).run()
        assert not at.exception
        assert next(s.value for s in at.selectbox if s.key == "sb_dataset") == k
        expected = ui.saved_uploads()[k].sha256()[:16]
        shown = [s.value for s in at.success if "SHA-256" in s.value]
        assert shown and expected in shown[0], (k, expected, shown)

# ================================================================ BUG-03: selection persistence (C2-02)
APP = Path(__file__).resolve().parents[1] / "app" / "app.py"
EVIL = "<script>alert(1)</script>"


def _session(page="p03_eda.py", qp=None, state=None):
    """A brand-new browser session (= F5 / new tab): empty session_state, optional URL query params."""
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(PAGES / page), default_timeout=300)
    for k, v in (qp or {}).items():
        at.query_params[k] = v
    for k, v in (state or {}).items():
        at.session_state[k] = v
    return at.run()


def _sel(at, key):
    return next((s.value for s in at.selectbox if s.key == key), None)


def _warnings(at):
    """BUG-03 selection warnings only (the SYNTHETIC disclaimer is also a sidebar warning)."""
    return [w.value for w in at.sidebar.warning if "網址" in w.value or "先前選擇" in w.value]


def _qparams(at):
    return {k: at.query_params[k] for k in ("ds", "sid") if k in at.query_params}


def test_bug03_rerun_keeps_selection():                                      # AC-03-1
    at = _session()
    next(s for s in at.selectbox if s.key == "sb_dataset").set_value("uci_store").run()
    for _ in range(3):
        at.run()
    assert _sel(at, "sb_dataset") == "uci_store" and not at.exception


def test_bug03_selection_written_to_url_and_restored_in_new_session():      # AC-03-2 (AppTest support for browser F5)
    at = _session()
    next(s for s in at.selectbox if s.key == "sb_series").set_value("pchome").run()
    assert _qparams(at) == {"ds": "tw_company", "sid": "pchome"}
    f5 = _session(qp=_qparams(at))                                           # new session, same URL
    assert (_sel(f5, "sb_dataset"), _sel(f5, "sb_series")) == ("tw_company", "pchome")
    assert not _warnings(f5) and not f5.exception
    f5 = _session(qp={"ds": "uci_store"})
    assert _sel(f5, "sb_dataset") == "uci_store" and _qparams(f5)["ds"] == "uci_store"


def test_bug03_page_switch_keeps_selection_and_url():                       # AC-03-3
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP), default_timeout=300).run()
    at.switch_page(str(PAGES / "p03_eda.py")).run()
    next(s for s in at.selectbox if s.key == "sb_dataset").set_value("nccc_market").run()
    at.switch_page(str(PAGES / "p04_features.py")).run()
    assert _sel(at, "sb_dataset") == "nccc_market" and not at.exception
    assert _qparams(at).get("ds") == "nccc_market"


def test_bug03_sessions_are_independent():                                   # AC-03-4 (no shared server state)
    a = _session()
    next(s for s in a.selectbox if s.key == "sb_dataset").set_value("uci_store").run()
    b = _session()                                                           # another tab without params
    assert _sel(b, "sb_dataset") == "tw_company"
    next(s for s in b.selectbox if s.key == "sb_dataset").set_value("nccc_market").run()
    a.run()
    assert _sel(a, "sb_dataset") == "uci_store"


@pytest.mark.parametrize("value", ["upload:doesnotexist", "../../etc/passwd", EVIL, "A" * 5000, "", "tw_company ", "TW_COMPANY"])
def test_bug03_invalid_or_tampered_ds(value):                                # AC-03-6
    at = _session(qp={"ds": value})
    assert not at.exception
    assert _sel(at, "sb_dataset") == "tw_company"
    w = _warnings(at)
    assert len(w) == 1 and "無效" in w[0]
    page_text = " ".join(str(getattr(e, "value", "")) for e in at.main) + " ".join(w)
    if value.strip():
        assert value not in page_text                                        # never echoed
    assert _qparams(at)["ds"] == "tw_company"                                 # URL rewritten to the value in use


def test_bug03_invalid_sid():                                                # AC-03-6
    at = _session(qp={"ds": "tw_company", "sid": "<img src=x onerror=alert(3)>"})
    assert not at.exception and _sel(at, "sb_series") == "momo"
    assert _warnings(at) == ["網址中的序列識別碼無效，已改用第一個序列。"]
    assert _qparams(at) == {"ds": "tw_company", "sid": "momo"}


def test_bug03_deleted_dataset():                                            # AC-03-5
    key, _ = _write_upload(41, name="R01-G2-TO-DELETE")
    at = _session(qp={"ds": key})
    assert _sel(at, "sb_dataset") == key and not _warnings(at)
    dsid = key.split(":")[1]
    for suffix in (".csv", ".meta.json"):
        (STORE_ROOT / "uploads" / f"{dsid}{suffix}").unlink()
    at.run()                                                                 # same session, dataset gone
    assert not at.exception and _sel(at, "sb_dataset") == "tw_company"
    assert any("已不存在或無法讀取" in w for w in _warnings(at))
    f5 = _session(qp={"ds": key, "sid": "A"})                                # F5 with the stale URL (ds + its sid)
    assert not f5.exception and _sel(f5, "sb_dataset") == "tw_company"
    assert _warnings(f5) == ["先前選擇的資料集已不存在或無法讀取，已改用預設資料集。"]  # no extra sid warning
    assert _qparams(f5) == {"ds": "tw_company", "sid": "momo"}


def test_bug03_session_state_wins_over_url():                                # precedence ① > ②
    at = _session(qp={"ds": "uci_store"}, state={"ds_key": "nccc_market"})
    assert _sel(at, "sb_dataset") == "nccc_market" and _qparams(at)["ds"] == "nccc_market"
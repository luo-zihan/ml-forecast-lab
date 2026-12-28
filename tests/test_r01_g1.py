"""R01-WP01 G1 regression tests (Fix Spec v1.0 §1 BUG-04, §2 BUG-06).

All writes go to the isolated test store set up by conftest (ML_LAB_STORE -> temp dir)."""
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from conftest import make_synth
from mllab.config import DISCLAIMERS, STORE_ROOT
from mllab.dataset import Dataset, DatasetMeta
from mllab.engine import run_pipeline
from mllab.tracking import Tracker, effective_test_status

FAST = [("last_value", {}), ("seasonal_naive", {}), ("seasonal_log_trend", {})]
PAGES = Path(__file__).resolve().parents[1] / "app" / "pages"


def _fresh_ds(seed=1, dsid="r01g1"):
    ds = make_synth(n=96, series=("A",), seed=seed)
    ds.meta.dataset_id = dsid
    ds.meta.name = f"R01-G1-SYNTHETIC-{dsid}"
    assert ds.meta.test_status == "fresh"
    return ds


def _sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- BUG-04: status rule (§1.1)
def test_effective_status_fresh_without_records(tracker):                    # AC-04-1
    eff = effective_test_status(_fresh_ds(), tracker)
    assert eff["status"] == "fresh" and eff["basis"] == "declared_no_lab_record" and eff["n_test_runs"] == 0


def test_effective_status_after_test_run(tracker):                          # AC-04-2
    ds = _fresh_ds()
    out = run_pipeline(ds, "A", FAST, horizon=1, tracker=tracker)
    eff = effective_test_status(ds, tracker)
    assert eff["status"] == "previously_used" and eff["basis"] == "lab_test_runs"
    assert eff["n_test_runs"] == 1 and eff["first_run_id"] == out["test_run_id"] and eff["series"] == ["A"]
    assert ds.meta.test_status == "fresh"                                    # meta never rewritten


def test_effective_status_other_data_version_not_counted(tracker):          # AC-04-3
    ds = _fresh_ds()
    run_pipeline(ds, "A", FAST, horizon=1, tracker=tracker)
    df = ds.df.copy()
    df.loc[df.index[0], "y"] = df.loc[df.index[0], "y"] + 1.0
    other = ds.with_df(df)
    assert other.sha256() != ds.sha256()
    eff = effective_test_status(other, tracker)
    assert eff["status"] == "fresh" and eff["basis"] == "declared_no_lab_record"


@pytest.mark.parametrize("declared", ["previously_used", "sealed"])
def test_declared_status_not_reinterpreted(tracker, declared):              # AC-04-4
    ds = _fresh_ds()
    run_pipeline(ds, "A", FAST, horizon=1, tracker=tracker)
    ds.meta.test_status = declared
    eff = effective_test_status(ds, tracker)
    assert eff["status"] == declared and eff["basis"] == "declared"


# ---------------------------------------------------------------- BUG-04: pipeline + report (§1.2, §1.3)
def test_pipeline_status_before_after_and_report(tracker):                  # AC-04-5
    from mllab import reporting
    ds = _fresh_ds()
    first = run_pipeline(ds, "A", FAST, horizon=1, tracker=tracker)
    assert first["test_status_before"] == "fresh" and first["test_status"] == "previously_used"
    assert first["test_status_basis"] == ["declared_no_lab_record", "this_run"]
    rep = reporting.build_report(first)
    md = reporting.to_markdown(rep)
    line = next(x for x in md.splitlines() if "測試期狀態" in x)
    assert "測試期狀態：previously_used" in line and "評估前：fresh" in line and "首次評估" in line
    assert DISCLAIMERS["disclosed_in_lab"] in rep["limitations"]
    assert json.loads(reporting.to_json(rep))["data_summary"]["test_status_before"] == "fresh"
    second = run_pipeline(ds, "A", FAST, horizon=1, tracker=tracker)
    assert second["test_status_before"] == "previously_used" and second["test_status_basis"][0] == "lab_test_runs"
    assert any("非全新獨立測試" in w for w in second["test"]["warnings"])
    md2 = reporting.to_markdown(reporting.build_report(second))
    assert "首次評估" not in md2


def test_pipeline_without_tracker():                                        # AC-04-6
    out = run_pipeline(_fresh_ds(), "A", FAST, horizon=1)
    assert out["test_status_before"] == "fresh" and out["test_status_basis"] == ["declared_only_unverified", "this_run"]
    assert out["test_status"] == "previously_used"


def test_builtin_status_unchanged(tw):                                      # AC-04-8
    eff = effective_test_status(tw, None)
    assert eff["status"] == "previously_used" and eff["basis"] == "declared"
    out = run_pipeline(tw, "pchome", FAST, horizon=1)
    assert out["test_status"] == "previously_used" and out["test_status_before"] == "previously_used"
    assert any("非全新獨立測試" in w for w in out["test"]["warnings"])


# ---------------------------------------------------------------- BUG-04: UI with an uploaded dataset (§1.3)
@pytest.fixture(scope="module")
def uploaded():
    """Write a SYNTHETIC upload into the isolated test store exactly as p02 does."""
    ds = _fresh_ds(seed=7, dsid="r01g1upload00001")
    d = STORE_ROOT / "uploads"
    d.mkdir(parents=True, exist_ok=True)
    csv, meta = d / f"{ds.meta.dataset_id}.csv", d / f"{ds.meta.dataset_id}.meta.json"
    with open(csv, "xb") as fh:
        fh.write(ds.df.assign(period=ds.df["period"].dt.strftime("%Y-%m-%d")).to_csv(index=False).encode("utf-8"))
    with open(meta, "xb") as fh:
        fh.write(json.dumps(ds.meta.to_dict(), ensure_ascii=False, indent=2).encode("utf-8"))
    loaded = Dataset(df=pd.read_csv(csv), meta=DatasetMeta(**json.loads(meta.read_text(encoding="utf-8"))))
    return {"key": f"upload:{ds.meta.dataset_id}", "ds": loaded, "csv": csv, "meta": meta}


def _page(name, key, timeout=300):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(PAGES / name), default_timeout=timeout)
    at.session_state["ds_key"] = key
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_ui_effective_status(uploaded):                                     # AC-04-7, AC-04-9
    sha_csv, sha_meta = _sha_file(uploaded["csv"]), _sha_file(uploaded["meta"])
    at = _page("p02_data.py", uploaded["key"])
    assert [m.value for m in at.metric if m.label == "測試期狀態"] == ["全新"]
    assert any("測試期狀態：fresh" in c.value for c in at.sidebar.caption)
    tr = Tracker()                                                           # isolated test store
    before_rows = len(tr.runs())
    run_pipeline(uploaded["ds"], "A", FAST, horizon=1, tracker=tr)
    assert len(tr.runs()) == before_rows + 2                                 # append-only: validation + test run
    at = _page("p02_data.py", uploaded["key"])
    assert [m.value for m in at.metric if m.label == "測試期狀態"] == ["已使用"]
    assert any("測試期狀態：previously_used" in c.value and "實驗庫已有" in c.value for c in at.sidebar.caption)
    at = _page("p07_compare.py", uploaded["key"])
    assert any(DISCLAIMERS["disclosed_in_lab"] in c.value for c in at.caption)
    assert (_sha_file(uploaded["csv"]), _sha_file(uploaded["meta"])) == (sha_csv, sha_meta)


def test_db_history_is_append_only(tracker):                                # AC-04-9
    ds = _fresh_ds()
    run_pipeline(ds, "A", FAST, horizon=1, tracker=tracker)
    before = tracker.runs().sort_values("run_id").reset_index(drop=True)
    effective_test_status(ds, tracker)                                       # read-only
    run_pipeline(ds, "A", FAST, horizon=1, tracker=tracker)
    after = tracker.runs().sort_values("run_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(after[after["run_id"].isin(before["run_id"])].reset_index(drop=True), before)


# ================================================================ BUG-06: reproduction (§2)
import os  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

from mllab import reporting  # noqa: E402
from mllab.features import FeatureDef, FeatureSpec  # noqa: E402

LAB = Path(__file__).resolve().parents[1]
PLACEHOLDER = re.compile(r"<[a-z_]+>")


@pytest.fixture(scope="module")
def twb():
    """The workbench's own builtin dataset for key 'tw_company' (data version must match the key)."""
    from mllab.adapters.datasets import load_builtin
    return load_builtin("tw_company")

def _run_script(rep, tmp_path, store=None, text=None):
    p = tmp_path / "reproduce.py"
    p.write_text(text if text is not None else rep["reproduce_script"], encoding="utf-8")
    env = {**os.environ, "ML_LAB_ROOT": str(LAB), "ML_LAB_STORE": str(store or STORE_ROOT), "PYTHONIOENCODING": "utf-8"}
    r = subprocess.run([sys.executable, "-B", str(p)], cwd=str(LAB), env=env, capture_output=True, text=True, encoding="utf-8", timeout=900)
    return r


def test_no_placeholders_and_config_recorded(twb, tracker):                  # AC-06-1, AC-06-2
    out = run_pipeline(twb, "pchome", FAST, None, None, 3, tracker, "r01_test", dataset_key="tw_company")
    rep = reporting.build_report(out)
    md, js = reporting.to_markdown(rep), reporting.to_json(rep)
    assert not PLACEHOLDER.search(md) and not PLACEHOLDER.search(js), PLACEHOLDER.findall(md)
    cfg = out["config"]
    assert cfg["dataset_source"] == "builtin" and cfg["dataset_key"] == "tw_company" and cfg["series_id"] == "pchome"
    assert [k for k, _ in cfg["candidates"]] == [k for k, _ in FAST] == rep["candidate_pool"]
    assert sorted(out["leaderboard"]["model"]) == sorted(rep["candidate_pool"])
    assert cfg["horizon"] == 3 and cfg["window"] is None and cfg["feature_spec"] is None and cfg["candidates_source"] == "caller"
    assert f"候選模型池（本次實際使用，{len(FAST)} 個" in md


def test_engine_default_pool_recorded(uci):                                 # AC-06-2 (engine default pool disclosed)
    from mllab.engine import FAST_DEFAULT
    out = run_pipeline(uci, "uci_online_retail_store", None, None, None, 1, dataset_key="uci_store")
    assert out["config"]["candidates_source"] == "engine_default"
    assert [k for k, _ in out["config"]["candidates"]][:len(FAST_DEFAULT)] == FAST_DEFAULT
    assert "random_forest" in reporting.build_report(out)["candidate_pool"]


def test_script_reproduces_builtin(twb, tracker, tmp_path):                  # AC-06-3
    out = run_pipeline(twb, "pchome", FAST, None, None, 3, tracker, "r01_test", dataset_key="tw_company")
    r = _run_script(reporting.build_report(out), tmp_path)
    assert r.returncode == 0 and '"result": "REPRODUCED"' in r.stdout, (r.stdout[-800:], r.stderr[-800:])
    assert "WARNING: code SHA-256 differs" not in r.stdout


def test_script_reproduces_upload(uploaded, tmp_path):                      # AC-06-4
    out = run_pipeline(uploaded["ds"], "A", FAST, None, None, 1, None, "r01_test", dataset_key=uploaded["key"])
    rep = reporting.build_report(out)
    assert out["config"]["dataset_source"] == "upload" and rep["reproduce_script"]
    r = _run_script(rep, tmp_path)
    assert r.returncode == 0 and '"result": "REPRODUCED"' in r.stdout, (r.stdout[-800:], r.stderr[-800:])


def test_script_reproduces_feature_spec(twb, tmp_path):                      # AC-06-5
    spec = FeatureSpec([FeatureDef("lag", 1), FeatureDef("lag", 2), FeatureDef("lag", 12), FeatureDef("growth", 1),
                        FeatureDef("month_sin"), FeatureDef("month_cos")], "relative", {})
    out = run_pipeline(twb, "momo", [("ridge", {}), ("last_value", {})], None, spec, 2, None, "r01_test", dataset_key="tw_company")
    rep = reporting.build_report(out)
    assert rep["config"]["feature_spec"] == spec.to_dict()
    r = _run_script(rep, tmp_path)
    assert r.returncode == 0 and '"result": "REPRODUCED"' in r.stdout, (r.stdout[-800:], r.stderr[-800:])


def test_script_detects_data_mismatch_and_missing(uploaded, tmp_path):      # AC-06-6
    rep = reporting.build_report(run_pipeline(uploaded["ds"], "A", FAST, None, None, 1, None, "r01_test", dataset_key=uploaded["key"]))
    store = tmp_path / "tampered_store"
    (store / "uploads").mkdir(parents=True)
    df = pd.read_csv(uploaded["csv"])
    df.loc[0, "y"] = df.loc[0, "y"] * 1.01
    df.to_csv(store / "uploads" / uploaded["csv"].name, index=False)
    (store / "uploads" / uploaded["meta"].name).write_bytes(uploaded["meta"].read_bytes())
    r = _run_script(rep, tmp_path, store=store)
    assert r.returncode == 2 and "DATA_MISMATCH" in r.stdout and "REPRODUCED" not in r.stdout
    empty = tmp_path / "empty_store"
    empty.mkdir()
    r = _run_script(rep, tmp_path, store=empty)
    assert r.returncode == 2 and "DATA_MISSING" in r.stdout


def test_script_detects_result_mismatch(twb, tmp_path):                      # AC-06-6 (no false success)
    rep = reporting.build_report(run_pipeline(twb, "pchome", FAST, None, None, 1, None, "r01_test", dataset_key="tw_company"))
    sel = rep["reproduce_expected"]["selected"]
    wrong = next(k for k, _ in FAST if k != sel)
    text = rep["reproduce_script"].replace(f'"selected": "{sel}"', f'"selected": "{wrong}"')
    assert text != rep["reproduce_script"]
    r = _run_script(rep, tmp_path, text=text)
    assert r.returncode == 1 and '"result": "MISMATCH"' in r.stdout


def test_in_memory_no_script():                                             # AC-06-7
    out = run_pipeline(_fresh_ds(), "A", FAST, horizon=1)
    rep = reporting.build_report(out)
    assert out["config"]["dataset_source"] == "in_memory" and rep["reproduce_script"] is None
    md = reporting.to_markdown(rep)
    assert "無法由檔案重建" in md and "不宣稱可重現" in md and "```python" not in md


def test_run_ids_listed(twb, tracker):                                       # AC-06-8
    out = run_pipeline(twb, "pchome", FAST, None, None, 1, tracker, "r01_test", dataset_key="tw_company")
    md = reporting.to_markdown(reporting.build_report(out))
    assert out["run_id"] in md and out["test_run_id"] in md
    assert tracker.get_run(out["run_id"])["eval_phase"] == "validation" and tracker.get_run(out["test_run_id"])["eval_phase"] == "test"


def test_html_pre_block(twb):                                                # AC-06-9
    rep = reporting.build_report(run_pipeline(twb, "pchome", FAST, None, None, 1, dataset_key="tw_company"))
    h = reporting.to_html(rep)
    assert h.count("<pre><code>") == 1 and h.count("</code></pre>") == 1
    block = h.split("<pre><code>")[1].split("</code></pre>")[0]
    assert "&quot;" in block and "<h1>" not in block and "import json" in block


def test_backward_compatible_call(tw):                                      # AC-06-10
    out = run_pipeline(tw, "pchome", FAST, None, None, 1)                   # v1.0.0 call shape, no dataset_key
    for k in ("dataset", "series_id", "data_sha256", "is_synthetic", "test_status", "steps", "profile", "leaderboard",
              "selection", "lock", "test", "calibration", "health", "future", "status"):
        assert k in out, k
    assert out["status"] == "COMPLETED" and out["config"]["dataset_source"] == "in_memory"

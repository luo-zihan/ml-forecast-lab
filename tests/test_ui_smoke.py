"""UI smoke tests with streamlit AppTest: every page renders without exception and key
interactions work (AC-UI-1)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PAGES = Path(__file__).resolve().parents[1] / "app" / "pages"
ALL = sorted(p.name for p in PAGES.glob("p*.py"))


def _run(name, ds="tw_company", sid="momo", timeout=180, state=None):
    at = AppTest.from_file(str(PAGES / name), default_timeout=timeout)
    at.session_state["ds_key"] = ds
    at.session_state["sid"] = sid
    for k, v in (state or {}).items():
        at.session_state[k] = v
    at.run()
    return at


def test_twelve_pages_exist():
    assert len(ALL) == 12


@pytest.mark.parametrize("name", ALL)
def test_page_renders_tw(name):
    at = _run(name)
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("name", ["p02_data.py", "p03_eda.py", "p05_train.py", "p07_compare.py", "p08_forecast.py"])
def test_page_renders_uci(name):
    at = _run(name, "uci_store", "uci_online_retail_store")
    assert not at.exception, [e.value for e in at.exception]


def _click(at, label):
    for b in at.button:
        if b.label.startswith(label):
            b.click()
            return at.run()
    raise AssertionError(f"button not found: {label} in {[b.label for b in at.button]}")


def test_train_page_flow():
    at = _run("p05_train.py")
    at = _click(at, "開始訓練與滾動驗證")
    assert not at.exception, [e.value for e in at.exception]
    assert any("驗證 WAPE" in m.label for m in at.metric)


def test_compare_lock_and_test_flow():
    at = _run("p07_compare.py")
    at = _click(at, "執行驗證期比較")
    assert not at.exception, [e.value for e in at.exception]
    at = _click(at, "🔒 鎖定")
    assert not at.exception, [e.value for e in at.exception]
    at = _click(at, "評估測試期")
    assert not at.exception, [e.value for e in at.exception]
    assert any(m.label == "測試 WAPE" for m in at.metric)
    assert any("非全新獨立測試" in w.value for w in at.warning)


def test_overview_integrity_button():
    at = _run("p01_overview.py")
    at = _click(at, "執行完整性檢查")
    assert not at.exception
    assert any("113/113" in s.value for s in at.success)


def test_adaptive_page_flow():
    at = _run("p09_adaptive.py", sid="pchome")
    at = _click(at, "執行自適應比較")
    assert not at.exception, [e.value for e in at.exception]


def test_forecast_page_flow():
    at = _run("p08_forecast.py", sid="pchome")
    at = _click(at, "產生預測與區間")
    assert not at.exception, [e.value for e in at.exception]


def test_tune_page_flow():
    at = _run("p06_tune.py", sid="pchome")
    at.number_input[0].set_value(4)
    at.run()
    at = _click(at, "開始自動調參")
    assert not at.exception, [e.value for e in at.exception]


def test_entrypoint_navigation_all_pages():
    """Run the real entry point (st.navigation) and switch to every page."""
    at = AppTest.from_file(str(PAGES.parent / "app.py"), default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    titles = []
    for name in ALL:
        at.switch_page(str(PAGES / name))
        at.run()
        assert not at.exception, (name, [e.value for e in at.exception])
        titles.append(at.title[0].value)
    assert len(set(titles)) == 12          # every switch really rendered a different page


def test_report_center_pipeline_and_downloads():
    at = _run("p12_reports.py", sid="pchome", timeout=600)
    at = _click(at, "執行通用管線並產生報告")
    assert not at.exception, [e.value for e in at.exception]
    md = "\n".join(m.value for m in at.markdown)
    assert "模型比較" in md and "限制" in md


def test_experiments_reload_and_reproduce():
    at = _run("p05_train.py", sid="pchome")
    at = _click(at, "開始訓練與滾動驗證")       # logs a run with model file
    at = _run("p11_experiments.py")
    assert not at.exception, [e.value for e in at.exception]
    at = _click(at, "重新載入模型")
    assert any("SHA 驗證通過" in s.value for s in at.success), [e.value for e in at.error]
    at = _click(at, "重現結果")
    assert any("可重現：True" in s.value for s in at.success), [e.value for e in at.error]
    at = _click(at, "設為啟用版本")
    assert not at.exception

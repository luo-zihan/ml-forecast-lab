import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # noqa: E702
import json

import streamlit as st

import ui_common as ui
from mllab import reporting, services
from mllab.engine import run_pipeline
from mllab.explain import TOPICS

key, ds, sid = ui.context("📑 報告中心", "reports")
tab1, tab2, tab3 = st.tabs(["研究報告匯出", "服務介面預覽（MCP 準備）", "學習中心"])

with tab1:
    p = st.session_state.get("pipeline")
    have = p and p[0] == key and p[1] == sid
    st.markdown("報告內容來自通用管線的實際執行結果（資料摘要、任務、模型比較、特徵、表現、區間、監控、限制、驗收證據、版本與重現步驟）。")
    if not have:
        st.info("目前序列尚未執行通用管線。")
    horizon = st.number_input("未來預測期數", 1, 24, 6)
    if st.button("執行通用管線並產生報告", type="primary"):
        with st.status("管線執行中…", expanded=False) as stt:
            out = run_pipeline(ds, sid, None, None, ui.current_spec(), int(horizon), ui.tracker(), "report_center",
                               progress=lambda n, s: stt.write(f"{n}：{s}"), dataset_key=key)
            stt.update(label=f"完成：{out['status']}", state="complete" if out["status"] == "COMPLETED" else "error")
        st.session_state["pipeline"] = (key, sid, out)
        have = True
        p = st.session_state["pipeline"]
    if have:
        if p[2]["status"] != "COMPLETED":
            st.error("管線未完成，報告將如實顯示停止原因。")
            st.dataframe(p[2]["steps"], hide_index=True)
        else:
            rep = reporting.build_report(p[2], reproduction=["既有研究重現：TW01 432 筆驗證預測、P02 MAE、R01 視窗 MAE 與原始輸出一致（見 docs/TEST_REPORT.md）"])
            md = reporting.to_markdown(rep)
            c = st.columns(4)
            c[0].download_button("⬇ Markdown", md.encode("utf-8"), f"report_{sid}.md", "text/markdown")
            c[1].download_button("⬇ HTML", reporting.to_html(rep).encode("utf-8"), f"report_{sid}.html", "text/html")
            c[2].download_button("⬇ JSON", reporting.to_json(rep).encode("utf-8"), f"report_{sid}.json", "application/json")
            c[3].download_button("⬇ CSV（zip）", reporting.to_csv_zip(rep), f"report_{sid}_tables.zip", "application/zip")
            if st.button("同時儲存到 lab_store/exports（不可覆寫批次）"):
                r = reporting.export_all(rep)
                st.success(f"已儲存：{r['folder']}")
            with st.expander("報告預覽", expanded=True):
                st.markdown(md)

with tab2:
    st.markdown("以下函式為未來後端／MCP 工具的服務介面（尚未串接 MCP Server 或 LLM）。輸出皆含模型版本、目標單位、資料截止、指標與限制。**LLM 只負責解讀這些已驗證的輸出，不自行產生預測數字。**")
    svc = st.selectbox("服務", list(services.SERVICES))
    model = st.selectbox("模型（若服務需要）", ["seasonal_naive", "last_value", "moving_average", "linear_trend", "seasonal_log_trend", "holt_winters", "ridge"])
    ds_arg = key if not key.startswith("upload:") else ds
    if st.button("呼叫服務"):
        fn = services.SERVICES[svc]
        try:
            if svc == "get_dataset_profile":
                res = fn(ds_arg)
            elif svc == "list_models":
                res = fn(ds_arg, sid)
            elif svc == "compare_models":
                res = fn(ds_arg, sid)
            elif svc == "get_experiment_summary":
                res = fn(ui.tracker())
            elif svc in ("run_forecast", "get_prediction_interval"):
                res = fn(ds_arg, sid, model, {}, 3)
            else:
                res = fn(ds_arg, sid, model)
            st.json(res)
            st.download_button("⬇ 下載 JSON", json.dumps(res, ensure_ascii=False, indent=2).encode("utf-8"), f"{svc}.json")
        except Exception as e:  # noqa: BLE001
            st.exception(e)

with tab3:
    for k, (t, body) in TOPICS.items():
        with st.expander(t):
            st.markdown(body)
ui.disclaim("not_official")

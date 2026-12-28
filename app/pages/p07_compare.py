import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # noqa: E702
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ui_common as ui
from mllab.backtest import LockRequired, compare_models, compare_windows, evaluate_test, make_lock, select
from mllab.engine import run_pipeline
from mllab.models import SPECS

key, ds, sid = ui.context("🏆 模型競賽與自動選擇", "compare")
opts = ui.model_options(ds, sid)
default = [o[0] for o in opts if o[2] and o[0] not in ("sarima", "hist_gb", "global_gbr", "random_forest")]
cands = st.multiselect("候選模型（不適用者會標示 REJECTED 及原因）", [o[0] for o in opts], default=default,
                       format_func=lambda k: next(o[1] for o in opts if o[0] == k))
window = st.selectbox("歷史視窗", [None, 3, 5, 7, 12, 24], format_func=lambda w: "全部歷史" if w is None else f"最近 {w} 期")
spec = ui.current_spec()
tab1, tab2, tab3 = st.tabs(["驗證期競賽 → 鎖定 → 測試期", "歷史視窗比較（3/5/7/12/24/全部）", "一鍵通用管線（F12）"])

with tab1:
    if st.button("執行驗證期比較", type="primary"):
        bar = st.progress(0.0)
        params_for = lambda k: (ui.decomposition_params(ds) if k == "decomposition" else st.session_state.get(f"tuned::{k}", {}))  # noqa: E731
        board, results = compare_models(ds, sid, [(k, params_for(k)) for k in cands], "validation", window, spec,
                                        progress=lambda i, n, k: bar.progress(i / n, text=f"{SPECS[k].name_zh}（{i}/{n}）"))
        st.session_state["cmp"] = {"ds": key, "sid": sid, "board": board, "results": results, "params": {k: params_for(k) for k in cands}, "window": window}
    cmp = st.session_state.get("cmp")
    if cmp and cmp["ds"] == key and cmp["sid"] == sid:
        board = cmp["board"]
        sel = select(board)
        show = board[[c for c in ("model", "name", "family", "status", "n", "mae", "rmse", "wape_pct", "mape_pct", "bias", "bias_pct", "direction_acc_pct", "coverage_pct", "fit_seconds", "complexity", "reason") if c in board.columns]]
        st.dataframe(ui.fmt_df(show), hide_index=True, column_config={"wape_pct": st.column_config.NumberColumn("WAPE %", format="%.3f"),
                                                                       "mape_pct": st.column_config.NumberColumn("MAPE %", format="%.3f"),
                                                                       "direction_acc_pct": st.column_config.NumberColumn("方向正確率 %", format="%.1f")})
        st.caption("所有指標以共同評估期間計算（同一目標月份）；MAPE 只在實際值全部為正時計算；WAPE 不是準確率。")
        if sel.get("selected"):
            c = st.columns(3)
            c[0].metric("驗證期最佳", SPECS[sel["selected"]].name_zh, f"WAPE {sel['wape_pct']:.2f}%", delta_color="off")
            if sel.get("best_baseline"):
                c[1].metric("最佳基準", SPECS[sel["best_baseline"]].name_zh, f"WAPE {sel['best_baseline_wape_pct']:.2f}%", delta_color="off")
                c[2].metric("相對基準改善", f"{sel['improvement_vs_baseline_pct']:.1f}%")
                if not sel["beats_baseline"]:
                    st.info("最佳模型就是基準方法：較複雜的模型沒有勝過簡單基準，因此不採用。")
            ok = board[board["status"] != "REJECTED"].dropna(subset=["wape_pct"])
            st.plotly_chart(px.bar(ok, x="model", y="wape_pct", color="family", labels={"wape_pct": "驗證 WAPE %"}).update_layout(height=320))
            res = {r.model_key: r for r in cmp["results"]}
            st.plotly_chart(ui.actual_vs_pred(res[sel["selected"]].rows, ds, f"驗證期：{SPECS[sel['selected']].name_zh}"))
            lk = ui.lock_key(key, sid)
            st.markdown("---")
            st.markdown("**鎖定選模（SelectionLock）**：鎖定後才可評估測試期；鎖定記錄資料 SHA、模型、參數與時間，無法事後更改。")
            if st.button("🔒 鎖定目前驗證期最佳模型"):
                lock = make_lock(ds, sid, sel["selected"], cmp["params"][sel["selected"]], board, cmp["window"], spec)
                ui.tracker().save_lock(lock)
                st.session_state[lk] = {"lock": lock, "val_wape": sel["wape_pct"], "val_result": res[sel["selected"]]}
                ui.tracker().log_run(ds, sid, sel["selected"], cmp["params"][sel["selected"]], res[sel["selected"]], None, spec, "model_competition", lock_id=lock["lock_id"])
            if st.session_state.get(lk):
                L = st.session_state[lk]
                st.success(f"已鎖定：{SPECS[L['lock']['model_key']].name_zh}｜lock_id `{L['lock']['lock_id']}`｜{L['lock']['created_utc']}")
                if ds.meta.test_start:
                    eff = ui.test_status_info(ds)
                    if eff["status"] == "previously_used":
                        st.warning("此資料集的測試期已在既有研究中使用，評估結果不可宣稱為全新獨立測試。" if eff["declared"] == "previously_used"
                                   else f"此資料版本的測試期已在本工作台評估過（{ui.describe_test_status(eff)}），評估結果不可宣稱為全新獨立測試。")
                    if st.button("評估測試期（鎖定後一次）"):
                        try:
                            te = evaluate_test(ds, L["lock"], L["val_wape"], test_status=eff["status"])
                            L["test"] = te
                            ui.tracker().log_run(ds, sid, L["lock"]["model_key"], L["lock"]["params"], te["result"], None, spec, "model_competition", lock_id=L["lock"]["lock_id"])
                        except LockRequired as e:
                            st.error(str(e))
                    if L.get("test"):
                        te = L["test"]
                        m = te["metrics"]
                        cc = st.columns(4)
                        cc[0].metric("驗證 WAPE", ui.pct(L["val_wape"]))
                        cc[1].metric("測試 WAPE", ui.pct(m.get("wape_pct")))
                        cc[2].metric("測試 MAE", ui.money(m.get("mae"), ds.meta.currency))
                        cc[3].metric("測試方向正確率", ui.pct(m.get("direction_acc_pct"), 1))
                        for w in te["warnings"]:
                            st.warning(w)
                        st.plotly_chart(ui.actual_vs_pred(te["result"].rows, ds, "測試期：實際 vs 預測"))
                else:
                    st.caption("此資料集未設定測試期。")

with tab2:
    wins = st.multiselect("歷史視窗", [3, 5, 7, 12, 24, None], default=[3, 5, 7, 12, None], format_func=lambda w: "全部" if w is None else str(w))
    wm = st.multiselect("比較模型", [o[0] for o in opts], default=[k for k in ("last_value", "moving_average", "linear_trend") if k in [o[0] for o in opts]])
    if st.button("執行視窗比較"):
        st.session_state["win"] = (key, sid, compare_windows(ds, sid, [(k, {}) for k in wm], wins))
    w = st.session_state.get("win")
    if w and w[0] == key and w[1] == sid:
        wb = w[2]
        st.caption(f"共同評估期間：{int(wb['common_periods'].iloc[0])} 期（所有可用組合共有的目標月份）")
        st.dataframe(ui.fmt_df(wb[["model", "window", "status", "n", "mae", "wape_pct", "direction_acc_pct", "reason"]]), hide_index=True)
        okw = wb[wb["status"] != "REJECTED"].dropna(subset=["wape_pct"])
        if len(okw):
            okw = okw.assign(window=okw["window"].astype(str))
            st.plotly_chart(px.bar(okw, x="window", y="wape_pct", color="model", barmode="group", labels={"window": "歷史視窗（期）", "wape_pct": "WAPE %"}))

with tab3:
    st.markdown("同一核心流程：資料檢查 → 特徵 → 模型比較 → 選模 → 鎖定 → 測試 → 區間 → 監控 → 預測 → 紀錄。各序列獨立執行，不依名稱硬編碼。")
    horizon = st.number_input("未來預測期數", 1, 24, 6)
    if st.button("執行通用管線（目前序列）"):
        with st.status("管線執行中…", expanded=True) as stt:
            out = run_pipeline(ds, sid, [(k, ui.decomposition_params(ds) if k == "decomposition" else {}) for k in cands] or None, window, spec, int(horizon),
                               ui.tracker(), "pipeline_ui", progress=lambda n, s: stt.write(f"{n}：{s}"), dataset_key=key)
            stt.update(label=f"管線完成：{out['status']}", state="complete" if out["status"] == "COMPLETED" else "error")
        st.session_state["pipeline"] = (key, sid, out)
    p = st.session_state.get("pipeline")
    if p and p[0] == key and p[1] == sid:
        st.dataframe(pd.DataFrame(p[2]["steps"]), hide_index=True)
ui.disclaim("wape", ui.test_status_disclaimer_key(ui.test_status_info(ds)) or "retro")
ui.learn("metrics", "overfitting", "no_future_data")

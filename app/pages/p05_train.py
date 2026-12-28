import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # noqa: E702
import time

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ui_common as ui
from mllab.backtest import run_backtest, train_diagnostics
from mllab.dataset import period_label
from mllab.models import SPECS, NotApplicable, applicable

key, ds, sid = ui.context("🏋️ 模型訓練中心", "train")
opts = ui.model_options(ds, sid)
spec = ui.current_spec()
c1, c2 = st.columns([2, 1])
with c1:
    mk = st.selectbox("選擇模型（⛔＝此資料不適用）", [o[0] for o in opts], format_func=lambda k: next(o[1] for o in opts if o[0] == k), index=3)
    ok, why = next((o[2], o[3]) for o in opts if o[0] == mk)
    st.caption(SPECS[mk].explain)
    if not ok:
        st.error(f"⛔ 不適用：{why}")
with c2:
    st.markdown("**超參數**")
    params = ui.param_widgets(mk, ds, "train")
s = ds.series(sid)
train_periods = [period_label(p, ds.freq) for p in s["period"] if ds.split_label(p) == "train"]
c3, c4, c5 = st.columns(3)
train_start = c3.selectbox("訓練起點", train_periods, index=0) if train_periods else None
window = c4.selectbox("滾動驗證歷史視窗（期）", [None, 3, 5, 7, 12, 24, 36], format_func=lambda w: "全部歷史" if w is None else f"最近 {w} 期")
log_it = c5.checkbox("記錄到實驗庫（含模型檔）", True)
if SPECS[mk].family in ("ml", "advanced") and mk != "decomposition":
    st.caption("特徵：" + ("使用「特徵工程」頁套用的自訂設定" if spec else "預設滯後特徵（可到特徵工程頁調整）"))
with st.expander("進階：多步預測策略比較（Direct vs Recursive）"):
    horizon = st.number_input("預測步數 h（以 t−h 之前資料預測 t）", 1, 12, 1)
    strategy = st.radio("策略", ["recursive", "direct"], horizontal=True, format_func=lambda x: {"recursive": "Recursive 遞迴", "direct": "Direct 直接（僅 ML）"}[x])

if st.button("開始訓練與滾動驗證", type="primary", disabled=not ok):
    if window is not None:
        okw, whyw = applicable(ds, sid, mk, params, window, spec)
        if not okw:
            st.error(f"⛔ 在歷史視窗 {window} 期下不適用：{whyw}")
            st.stop()
    status = st.status("執行中…", expanded=True)
    t0 = time.perf_counter()
    try:
        status.write("步驟 1／3：在訓練期擬合模型")
        tdiag = train_diagnostics(ds, sid, mk, params, spec, train_start=pd.Timestamp(train_start + "-01") if train_start and len(train_start) == 7 else train_start)
        status.write(f"完成（{tdiag['fit_seconds']:.2f} 秒，訓練範圍 {tdiag['train_range'][0]} ~ {tdiag['train_range'][1]}）")
        status.write("步驟 2／3：逐期滾動驗證（每期只用該期之前資料重新訓練）")
        bar = st.progress(0.0, text="滾動驗證")
        res = run_backtest(ds, sid, mk, params, "validation", window, horizon=int(horizon), feature_spec=spec, strategy=strategy,
                           progress=lambda i, n, r: bar.progress(i / n, text=f"{r['target_period']}（{i}/{n}）"))
        status.write(f"完成：{res.status} {res.reason}")
        status.write("步驟 3／3：記錄結果")
        if log_it:
            rid = ui.tracker().log_run(ds, sid, mk, params, res, tdiag["model"], spec, "training_center",
                                       train_range=f"{tdiag['train_range'][0]}..{tdiag['train_range'][1]}")
            status.write(f"已記錄 run_id：{rid}")
        status.update(label=f"完成，總時間 {time.perf_counter()-t0:.1f} 秒", state="complete")
        st.session_state["train_result"] = (mk, params, tdiag, res)
    except NotApplicable as e:
        status.update(label="模型不適用", state="error")
        st.error(str(e))
    except Exception as e:  # noqa: BLE001
        status.update(label="訓練錯誤", state="error")
        st.exception(e)

if st.session_state.get("train_result") and st.session_state["train_result"][0] == mk:
    mk, params, tdiag, res = st.session_state["train_result"]
    d = tdiag["diagnostics"]
    st.subheader("訓練結果")
    m1, m2, m3, m4, m5 = st.columns(5)
    ins = tdiag["in_sample"] or {}
    m1.metric("訓練 WAPE（in-sample）", ui.pct(ins.get("wape_pct")))
    m2.metric("驗證 WAPE", ui.pct(res.metrics.get("wape_pct")))
    m3.metric("驗證 MAE", ui.money(res.metrics.get("mae"), ds.meta.currency))
    m4.metric("驗證方向正確率", ui.pct(res.metrics.get("direction_acc_pct"), 1))
    m5.metric("訓練樣本數", d.get("n_train"))
    if ins.get("wape_pct") and res.metrics.get("wape_pct") and res.metrics["wape_pct"] > 2 * ins["wape_pct"]:
        st.warning("驗證誤差超過訓練誤差 2 倍：可能過度擬合或資料分布改變。")
    st.plotly_chart(ui.actual_vs_pred(res.rows, ds, "驗證期：實際 vs 滾動預測"))
    a, b = st.columns(2)
    with a:
        st.markdown("**模型參數與診斷**")
        st.json({"hyper_parameters": {k: v for k, v in params.items() if not k.startswith("_")}, "converged": d.get("converged"),
                 "complexity": d.get("complexity"), "aic": d.get("aic"), "coefficients": d.get("coefficients")}, expanded=False)
        if d.get("converged") is None:
            st.caption("收斂狀態：此模型為封閉解或無迭代最佳化，不適用。")
        else:
            (st.success if d["converged"] else st.warning)(f"收斂狀態：{'已收斂' if d['converged'] else '未收斂（結果需謹慎）'}")
        if d.get("warnings"):
            st.warning("訓練警告：\n" + "\n".join(f"- {w}" for w in d["warnings"][:8]))
        bad = res.rows[res.rows["status"] != "OK"]
        if len(bad):
            st.error(f"{len(bad)} 個驗證期間無法預測：")
            st.dataframe(bad[["target_period", "status", "reason"]], hide_index=True)
    with b:
        if d.get("feature_importance"):
            fi = pd.Series(d["feature_importance"]).sort_values()
            st.plotly_chart(px.bar(fi, orientation="h", labels={"value": "重要性（樹＝不純度下降；線性＝標準化係數絕對值）", "index": ""}).update_layout(showlegend=False, height=320))
        else:
            st.info("特徵重要性：此模型不使用特徵或不提供（不適用）。")
        if d.get("loss_curve"):
            lc = d["loss_curve"]
            st.plotly_chart(px.line(y=lc["values"], labels={"x": "迭代（樹的數量）", "y": "loss"}, title=lc["label"]).update_layout(height=300))
        else:
            st.info("Loss Curve：此模型沒有逐輪訓練損失紀錄（無 epoch），因此不顯示，不捏造曲線。")
    if tdiag["learning_curve"] is not None:
        lc = tdiag["learning_curve"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=lc["train_size"], y=lc["train_mae_growth_pp"], name="訓練誤差", mode="lines+markers"))
        fig.add_trace(go.Scatter(x=lc["train_size"], y=lc["holdout_block_mae_growth_pp"], name="訓練期末段保留塊誤差", mode="lines+markers"))
        fig.update_layout(title="Learning Curve（時間順序；單位：成長率百分點；只使用訓練期）", xaxis_title="訓練樣本數", yaxis_title="MAE (pp)", height=320)
        st.plotly_chart(fig)
    else:
        st.caption("Learning Curve：僅適用 ML 模型且訓練樣本足夠時顯示。")
    with st.expander("逐期驗證明細"):
        st.dataframe(res.rows, hide_index=True)
ui.disclaim("retro", "wape")
ui.learn("what_model_learns", "params", "overfitting", "metrics")

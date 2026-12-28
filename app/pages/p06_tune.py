import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # noqa: E702
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ui_common as ui
from mllab.config import RESEARCH_SETTINGS
from mllab.models import SPECS
from mllab.tuning import TuningError, inner_targets, training_only, trial_cap, tune

key, ds, sid = ui.context("🎛️ 自動超參數最佳化（Optuna）", "tune")
opts = [o for o in ui.model_options(ds, sid) if SPECS[o[0]].space]
mk = st.selectbox("選擇可調參模型", [o[0] for o in opts], format_func=lambda k: next(o[1] for o in opts if o[0] == k))
ok, why = next((o[2], o[3]) for o in opts if o[0] == mk)
if not ok:
    st.error(f"⛔ 此資料不適用：{why}")
try:
    tr = training_only(ds)
    n_train = len(tr.series(sid))
    folds = inner_targets(tr, sid)
    st.info(f"調參資料：只用訓練期 {n_train} 期（截至驗證期起點前）；內層滾動折 {len(folds)} 個目標期（{folds[0].strftime('%Y-%m')} ~ {folds[-1].strftime('%Y-%m')}）。驗證期只用於調參前後比較，測試期完全不參與。")
except TuningError as e:
    st.error(str(e))
    st.stop()
cap = trial_cap(n_train)
st.markdown("**搜尋空間**（可調整範圍）")
space = {}
for name, spec in SPECS[mk].space.items():
    c = st.columns([1, 2])
    if spec[0] in ("int", "float"):
        lo, hi = c[1].slider(name, float(spec[1]) if spec[0] == "float" else int(spec[1]), float(spec[2]) if spec[0] == "float" else int(spec[2]),
                             (float(spec[1]), float(spec[2])) if spec[0] == "float" else (int(spec[1]), int(spec[2])), key=f"sp_{mk}_{name}")
        space[name] = (spec[0], lo, hi, spec[3] if len(spec) > 3 else False)
        c[0].caption(f"{name}：{'對數尺度' if len(spec) > 3 and spec[3] else '線性尺度'}")
    else:
        sel = c[1].multiselect(name, list(spec[1]), default=list(spec[1]), key=f"sp_{mk}_{name}")
        space[name] = ("cat", sel or list(spec[1]))
c1, c2, c3, c4 = st.columns(4)
n_trials = c1.number_input(f"試驗次數（上限 {cap}，依樣本數）", 1, 200, min(20, cap))
timeout = c2.number_input("時間上限（秒）", 10, RESEARCH_SETTINGS["tuning_timeout_max"], RESEARCH_SETTINGS["tuning_timeout_default"])
metric = c3.selectbox("最佳化目標", ["wape_pct", "mae", "rmse"], format_func=lambda m: {"wape_pct": "WAPE", "mae": "MAE", "rmse": "RMSE"}[m])
seed = c4.number_input("隨機種子", 0, 2**31 - 1, RESEARCH_SETTINGS["seed"])
if n_trials > cap:
    st.warning(f"小型資料不宜大規模搜尋：試驗次數將截斷為 {cap}。")

if st.button("開始自動調參", type="primary", disabled=not ok):
    bar = st.progress(0.0, text="Optuna 搜尋中")
    try:
        out = tune(ds, sid, mk, space, int(n_trials), int(timeout), metric, int(seed), ui.current_spec(),
                   progress=lambda i, n, t: bar.progress(min(1.0, i / max(n, 1)), text=f"Trial {i}/{n}"))
        st.session_state["tune_out"] = out
    except TuningError as e:
        st.error(str(e))

out = st.session_state.get("tune_out")
if out and out["model"] == mk and out["series_id"] == sid:
    st.success(f"完成 {out['n_complete']}/{out['n_trials_run']} 個試驗（{out['elapsed_s']:.1f} 秒）；最佳內層 {out['metric']} = {out['best_inner_value']:.4f}")
    st.warning(out["disclaimer"])
    tri = out["trials"]
    comp = tri[tri["state"] == "COMPLETE"].copy()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=comp["trial"], y=comp[out["metric"]], mode="markers", name="各試驗"))
    fig.add_trace(go.Scatter(x=comp["trial"], y=comp[out["metric"]].cummin(), mode="lines", name="目前最佳"))
    fig.update_layout(title="最佳化過程（內層折）", xaxis_title="Trial", yaxis_title=out["metric"], height=340)
    st.plotly_chart(fig)
    a, b = st.columns(2)
    with a:
        st.markdown("**最佳參數**")
        st.json(out["best_params"])
        if out["importance"]:
            st.plotly_chart(px.bar(pd.Series(out["importance"]).sort_values(), orientation="h", labels={"value": "參數重要性（fANOVA）", "index": ""}).update_layout(showlegend=False, height=260))
        else:
            st.caption(out["importance_note"])
    with b:
        st.markdown("**調參前後比較（驗證期，第一次檢查）**")
        if "validation_compare" in out:
            st.dataframe(out["validation_compare"], hide_index=True)
            d, t = out["validation_results"]
            if d.metrics.get("wape_pct") and t.metrics.get("wape_pct"):
                (st.success if t.metrics["wape_pct"] < d.metrics["wape_pct"] else st.warning)(
                    "調參後驗證 WAPE " + ("較低" if t.metrics["wape_pct"] < d.metrics["wape_pct"] else "沒有改善（保留預設參數較合理）"))
        st.json(out["environment"], expanded=False)
    st.markdown("**Trial 歷史**")
    st.dataframe(tri, hide_index=True)
    if st.button("將最佳參數套用到「模型訓練／競賽」"):
        st.session_state[f"tuned::{mk}"] = {k: v for k, v in out["best_params"].items() if k in SPECS[mk].space}
        st.success("已套用。")
ui.learn("tuning_vs_retraining", "params", "overfitting")

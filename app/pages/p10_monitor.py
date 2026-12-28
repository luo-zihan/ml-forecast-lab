import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # noqa: E702
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ui_common as ui
from mllab.adapters.research import TW05, TW06, cread
from mllab.config import RESEARCH_SETTINGS
from mllab.monitoring import distribution_drift, health, rolling_errors, seasonal_profile

key, ds, sid = ui.context("🩺 模型與資料漂移監控", "monitor")
st.markdown("**門檻（研究設定，可調整，非正式商業標準）**")
c = st.columns(5)
settings = {
    "rolling_window": c[0].slider("滾動視窗", 3, 12, RESEARCH_SETTINGS["rolling_window"]),
    "degradation_ratio": c[1].slider("劣化倍數（相對參考 WAPE）", 1.1, 3.0, RESEARCH_SETTINGS["degradation_ratio"], 0.1),
    "degradation_consecutive": c[2].slider("連續期數門檻", 1, 6, RESEARCH_SETTINGS["degradation_consecutive"]),
    "psi_warning": c[3].slider("PSI 輕度", 0.05, 0.2, RESEARCH_SETTINGS["psi_warning"], 0.01),
    "psi_alert": c[4].slider("PSI 顯著", 0.1, 0.5, RESEARCH_SETTINGS["psi_alert"], 0.01),
}

sources = {}
if key == "tw_company":
    vp = cread(TW05 / "validation_predictions.csv")
    hp = cread(TW06 / "holdout_predictions.csv")
    for m in sorted(set(hp[hp.company == sid]["method"])):
        v = vp[(vp.company == sid) & (vp.method == m)]
        h = hp[(hp.company == sid) & (hp.method == m)]
        rows = pd.concat([v, h])[["target_month", "actual", "prediction"]].rename(columns={"target_month": "target_period"})
        rows["prev_actual"] = rows["actual"].shift(1)
        first_prev = ds.series(sid)
        first_prev = first_prev[first_prev["period"] == pd.Timestamp("2020-12-01")]["y"]
        rows.iloc[0, rows.columns.get_loc("prev_actual")] = float(first_prev.iloc[0])
        rows["status"] = "OK"
        sources[f"TW01 凍結 {m}（2021–2025，唯讀）"] = (rows, float(cread(TW05 / "validation_metrics.csv").query("company==@sid and method==@m")["wape_pct"].iloc[0]))
L = st.session_state.get(ui.lock_key(key, sid))
if L:
    rows = L["val_result"].rows
    if L.get("test"):
        rows = pd.concat([rows, L["test"]["result"].rows], ignore_index=True)
    sources[f"工作台鎖定模型 {L['lock']['model_key']}"] = (rows, L["val_wape"])
if not sources:
    st.info("請先在「模型競賽」頁鎖定模型（並可評估測試期），或選擇台灣電商資料集以監控 TW01 凍結模型。")
else:
    src = st.selectbox("監控對象", list(sources))
    rows, ref = sources[src]
    roll = rolling_errors(rows, settings["rolling_window"])
    h = health(roll, ref, settings)
    color = {"STABLE": st.success, "WATCH": st.info, "RECOVERED": st.info, "DEGRADED": st.error, "INSUFFICIENT": st.warning}[h["status"]]
    color(f"**{h['status_zh']}**｜{h['recommendation']}")
    cc = st.columns(4)
    cc[0].metric("參考 WAPE（驗證期）", ui.pct(ref))
    cc[1].metric("最新滾動 WAPE", ui.pct(h.get("latest_rolling_wape_pct")))
    cc[2].metric("目前連續超標期數", h.get("current_consecutive_over", 0))
    cc[3].metric("歷史最長連續超標", h.get("max_consecutive_over", 0))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=roll["target_period"], y=roll["rolling_wape_pct"], name="滾動 WAPE %"))
    if h.get("threshold_wape_pct"):
        fig.add_hline(y=h["threshold_wape_pct"], line_dash="dash", line_color="red", annotation_text="劣化門檻")
    fig.add_hline(y=ref, line_dash="dot", annotation_text="參考")
    fig.update_layout(height=320, title="Rolling WAPE")
    st.plotly_chart(fig)
    a, b = st.columns(2)
    a.plotly_chart(px.line(roll, x="target_period", y="rolling_mae", title="Rolling MAE").update_layout(height=280))
    b.plotly_chart(px.line(roll, x="target_period", y="rolling_direction_pct", title="滾動方向正確率 %").update_layout(height=280))
    st.plotly_chart(px.bar(roll.assign(err=roll["prediction"] - roll["actual"]), x="target_period", y="err", title="歷史預測誤差（預測−實際）").update_layout(height=280))

st.subheader("資料分布與季節性變化")
s = ds.series(sid)
ref_end = st.selectbox("參考期截止", [p.strftime("%Y-%m") for p in s["period"]], index=max(0, len([p for p in s["period"] if ds.split_label(p) == "train"]) - 1))
cur_start = st.selectbox("近期起點", [p.strftime("%Y-%m") for p in s["period"]], index=max(0, len(s) - 24))
dd = distribution_drift(ds, sid, ref_end + "-01", cur_start + "-01", settings=settings)
st.dataframe(ui.fmt_df(dd), hide_index=True)
st.caption(dd.attrs.get("note", ""))
sp = seasonal_profile(ds, sid, {"參考期": (s["period"].min(), pd.Timestamp(ref_end + "-01")), "近期": (pd.Timestamp(cur_start + "-01"), s["period"].max())})
if len(sp):
    st.plotly_chart(px.line(sp, x="季節位置", y="季節指數", color="期間", markers=True, title="季節性變化（描述性）").update_layout(height=320))
ui.learn("why_fail", "tuning_vs_retraining")

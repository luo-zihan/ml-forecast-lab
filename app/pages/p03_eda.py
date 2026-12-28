import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # noqa: E702
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ui_common as ui
from mllab import eda

key, ds, sid = ui.context("🔍 探索性資料分析", "eda")
include_test = st.toggle("包含測試期資料（預設不顯示，避免在選模前觀察測試期）", value=False)
if include_test and ds.meta.test_start:
    st.warning("你正在查看測試期資料；請勿依此調整模型或特徵，否則測試期不再獨立。")
a, b = ui.time_range(ds, sid, "eda_range", default_exclude_test=not include_test)
f = eda.series_frame(ds, sid)
if not include_test and ds.meta.test_start:
    f = f[f["period"] < pd.Timestamp(ds.meta.test_start)]
f = f[(f["period"] >= a) & (f["period"] <= b)]
cur = ds.meta.currency

c = st.columns(4)
c[0].metric("期數", len(f))
c[1].metric("平均", ui.money(f["y"].mean(), cur))
c[2].metric("變異係數 CV", f"{f['y'].std()/f['y'].mean():.3f}" if len(f) > 1 else "—")
c[3].metric("異常期間（穩健 z）", int(f["anomaly"].sum()))

t1, t2, t3, t4, t5 = st.tabs(["趨勢與移動平均", "MoM／YoY 與波動", "季節性", "相關與分布", "序列比較"])
with t1:
    ma = st.multiselect("移動平均視窗", [3, 6, 12], default=[3, 12])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=f["period"], y=f["y"], name="實際值", mode="lines+markers"))
    for w in ma:
        fig.add_trace(go.Scatter(x=f["period"], y=f["y"].rolling(w, min_periods=w).mean(), name=f"MA{w}（含當期，僅描述用）"))
    an = f[f["anomaly"]]
    fig.add_trace(go.Scatter(x=an["period"], y=an["y"], mode="markers", marker=dict(size=13, symbol="x", color="red"), name="異常月份"))
    ui.shade_splits(fig, ds, f["period"].min(), f["period"].max())
    fig.update_layout(height=420, yaxis_title=f"{ds.meta.currency}", hovermode="x unified")
    st.plotly_chart(fig)
    st.caption("此處移動平均含當期，只用於描述趨勢；作為模型特徵時一律使用 shift(1)。")
with t2:
    fig = go.Figure()
    fig.add_trace(go.Bar(x=f["period"], y=f["mom_pct"], name="MoM %"))
    fig.add_trace(go.Scatter(x=f["period"], y=f["yoy_pct"], name="YoY %", mode="lines"))
    fig.update_layout(height=380, yaxis_title="%", barmode="overlay")
    st.plotly_chart(fig)
    st.plotly_chart(px.line(f, x="period", y="rolling_cv", labels={"rolling_cv": "滾動 6 期變異係數（波動程度）", "period": ""}).update_layout(height=280))
    if f["anomaly"].any():
        st.dataframe(f[f["anomaly"]][["period", "y", "mom_pct", "robust_z"]], hide_index=True)
with t3:
    si = eda.seasonal_index(ds, sid, end=None if include_test else ds.meta.test_start)
    if si.empty:
        st.info("資料不足一個完整年度，無法計算季節指數。")
    else:
        fig = px.line(si, x="season", y="index", color="split", markers=True, labels={"season": "季節位置（月）", "index": "季節指數（年均=100）", "split": "期間"})
        fig.add_hline(y=100, line_dash="dot")
        st.plotly_chart(fig)
        st.caption("季節指數＝當月值／同年平均×100，再依月份平均；描述性統計，不證明未來仍相同。")
with t4:
    cm = eda.correlations(ds, sid, end=None if include_test else ds.meta.test_start)
    if cm is None:
        st.info("此資料集沒有數值特徵，僅能觀察目標本身。")
    else:
        st.plotly_chart(px.imshow(cm, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto"))
        st.warning("相關係數只描述共同變動，不代表因果關係；同期相關也不代表預測時可取得。")
    col = st.selectbox("分布：選擇變數", ["y", "mom_pct"] + ds.feature_cols)
    src = f if col in f.columns else ds.series(sid)
    st.plotly_chart(px.histogram(src, x=col, nbins=30, marginal="box"))
with t5:
    if len(ds.series_ids()) < 2:
        st.info("此資料集只有一個序列。")
    else:
        comp = eda.compare_series(ds, end=None if include_test else ds.meta.test_start)
        norm = st.radio("尺度", ["指數化（首期=100）", "原始值"], horizontal=True)
        fig = px.line(comp, x="period", y="indexed" if norm.startswith("指數") else "y", color="series_id")
        st.plotly_chart(fig)
        st.dataframe(comp.groupby("series_id").agg(期數=("y", "size"), 平均=("y", "mean"), 平均MoM=("mom_pct", "mean"), 平均YoY=("yoy_pct", "mean")).reset_index(), hide_index=True)
        st.caption("不同公司為獨立序列；不得拼接成同一企業歷史，也不代表商品類別。")
ui.disclaim("corr", "scope")
ui.learn("what_model_learns", "why_fail")

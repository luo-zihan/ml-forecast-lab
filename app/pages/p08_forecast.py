import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # noqa: E702
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ui_common as ui
from mllab import intervals as iv
from mllab.adapters.research import PI01, PI01_01, cread, jread, latest_batch
from mllab.backtest import forecast_future, run_backtest
from mllab.models import SPECS, NotApplicable

key, ds, sid = ui.context("📈 預測結果與預測區間", "forecast")
tab1, tab2 = st.tabs(["工作台預測與區間", "PI01 既有研究（凍結校準＋PI01-02）"])

with tab1:
    L = st.session_state.get(ui.lock_key(key, sid))
    opts = ui.model_options(ds, sid)
    default_key = L["lock"]["model_key"] if L else "seasonal_naive"
    keys = [o[0] for o in opts]
    mk = st.selectbox("模型（預設為「模型競賽」頁鎖定的模型）", keys, index=keys.index(default_key) if default_key in keys else 0,
                      format_func=lambda k: next(o[1] for o in opts if o[0] == k))
    params = L["lock"]["params"] if L and L["lock"]["model_key"] == mk else (ui.decomposition_params(ds) if mk == "decomposition" else st.session_state.get(f"tuned::{mk}", {}))
    c1, c2 = st.columns(2)
    horizon = c1.number_input("未來預測期數", 1, 24, 6)
    levels = c2.multiselect("目標覆蓋率", [80, 90, 95], default=[80, 90, 95])
    if st.button("產生預測與區間", type="primary"):
        try:
            val = run_backtest(ds, sid, mk, params, "validation", feature_spec=ui.current_spec())
            if val.status == "REJECTED":
                st.error(val.reason)
                st.stop()
            okv = val.rows[val.rows["status"] == "OK"]
            calib = iv.calibrate((okv["actual"] - okv["prediction"]).abs().to_numpy(), tuple(sorted(levels)))
            fut = forecast_future(ds, sid, mk, params, int(horizon), feature_spec=ui.current_spec())
            test = L["test"]["result"] if (L and L.get("test") and L["lock"]["model_key"] == mk) else None
            st.session_state["fc"] = (key, sid, mk, val, calib, fut, test)
        except NotApplicable as e:
            st.error(str(e))
    fc = st.session_state.get("fc")
    if fc and fc[0] == key and fc[1] == sid and fc[2] == mk:
        _, _, mk, val, calib, fut, test = fc
        hist = ds.series(sid)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist["period"], y=hist["y"], name="歷史實際值", mode="lines", line=dict(color="#334155")))
        okv = val.rows[val.rows["status"] == "OK"]
        fig.add_trace(go.Scatter(x=pd.to_datetime(okv["target_period"]), y=okv["prediction"], name="驗證期回溯預測", mode="lines+markers", line=dict(dash="dot", color="#2563eb")))
        if test is not None:
            okt = test.rows[test.rows["status"] == "OK"]
            fig.add_trace(go.Scatter(x=pd.to_datetime(okt["target_period"]), y=okt["prediction"], name="測試期預測（鎖定後）", mode="lines+markers", line=dict(dash="dot", color="#ea580c")))
        fx = pd.to_datetime(fut["period"])
        colors = {80: "rgba(37,99,235,0.30)", 90: "rgba(37,99,235,0.18)", 95: "rgba(37,99,235,0.10)"}
        for c in sorted(calib, key=lambda c: -c["target_coverage_pct"]):
            if c["status"] == "CALIBRATED":
                lo, hi = iv.build(fut["prediction"].to_numpy(), c["half_width"], ds.meta.allow_negative)
                fig.add_trace(go.Scatter(x=list(fx) + list(fx[::-1]), y=list(hi) + list(lo[::-1]), fill="toself", fillcolor=colors[c["target_coverage_pct"]],
                                         line=dict(width=0), name=f"{c['target_coverage_pct']}% 預測區間"))
        fig.add_trace(go.Scatter(x=fx, y=fut["prediction"], name="未來預測", mode="lines+markers", line=dict(color="#16a34a", width=3)))
        ui.shade_splits(fig, ds, hist["period"].min(), fx.max())
        fig.update_layout(height=480, hovermode="x unified", yaxis_title=ds.meta.currency)
        st.plotly_chart(fig)
        st.caption(f"資料截止：{fut['data_cutoff'].iloc[0]}｜模型：{SPECS[mk].name_zh}｜區間半寬來自驗證期 {len(okv)} 筆一步預測絕對誤差，未隨步數放大，多步預測的實際不確定性可能更大。")
        st.markdown("**區間校準（PI01 秩規則 k = ceil((n+1)p)）**")
        st.dataframe(ui.fmt_df(pd.DataFrame(calib)), hide_index=True)
        for c in calib:
            if c["status"] != "CALIBRATED":
                st.warning(c["message"])
        a, b = st.columns(2)
        with a:
            okv = okv.assign(bias=okv["prediction"] - okv["actual"])
            st.plotly_chart(px.bar(okv, x="target_period", y="bias", title="預測偏差（預測−實際）", labels={"bias": ds.meta.currency, "target_period": ""}).update_layout(height=300))
        with b:
            dd = okv.assign(正確=okv["actual_direction"] == okv["predicted_direction"])
            st.plotly_chart(px.scatter(dd, x="target_period", y="actual_direction", color="正確", symbol="predicted_direction", title="預測方向 vs 實際方向（相對上期）").update_layout(height=300))
        if test is not None:
            okt = test.rows[test.rows["status"] == "OK"]
            summ, det = iv.evaluate(okt["actual"].to_numpy(), okt["prediction"].to_numpy(), calib, ds.meta.allow_negative)
            st.markdown("**測試期區間評估（覆蓋率、寬度、Interval Score、上下漏出）**")
            st.dataframe(ui.fmt_df(summ), hide_index=True)
            dk = ui.test_status_disclaimer_key(ui.test_status_info(ds))
            if dk:
                st.caption("ⓘ " + ui.DISCLAIMERS[dk])
        else:
            st.info("尚未在「模型競賽」頁鎖定此模型並評估測試期，因此不顯示測試期區間覆蓋率（避免用測試期調整）。")
        st.dataframe(fut, hide_index=True)

with tab2:
    calibration_meta = PI01_01 / "calibration_frozen.json"
    calibration_table = PI01_01 / "calibration.csv"
    if calibration_meta.is_file() and calibration_table.is_file():
        cal = jread(calibration_meta)
        st.markdown(f"**PI01-01 凍結校準**（批次 {PI01_01.name}；{cal['approval']}）")
        st.dataframe(cread(calibration_table), hide_index=True)
    else:
        st.info("此環境未提供 PI01-01 歷史校準檔。可在「工作台預測與區間」分頁使用目前資料集。")
    b2 = latest_batch(PI01 / "pi01_02_output")
    if b2 is None:
        st.info("此環境未提供 PI01-02 保留期區間評估檔。")
    else:
        man = jread(b2 / "manifest.json")
        ev = cread(b2 / "interval_evaluation.csv")
        det = cread(b2 / "interval_detail.csv")
        st.markdown(f"**PI01-02 保留期區間評估**（批次 {b2.name}；{man['status']}；未重新校準、未重選方法）")
        st.dataframe(ev, hide_index=True)
        ev2 = ev.assign(組合=ev["company"] + " " + ev["method"])
        fig = px.bar(ev2, x="組合", y="coverage_pct", color="target_coverage_pct", barmode="group", labels={"coverage_pct": "實際覆蓋率 %", "target_coverage_pct": "目標 %"})
        for lv in (80, 90, 95):
            fig.add_hline(y=lv, line_dash="dot", annotation_text=f"{lv}%")
        st.plotly_chart(fig)
        pick = st.selectbox("區間明細", sorted(ev2["組合"].unique()))
        lv = st.radio("目標覆蓋率", [80, 90, 95], horizontal=True)
        c, m = pick.split()
        d = det[(det.company == c) & (det.method == m) & (det.target_coverage_pct == lv)]
        f2 = go.Figure()
        f2.add_trace(go.Scatter(x=list(d["month"]) + list(d["month"][::-1]), y=list(d["upper"]) + list(d["lower"][::-1]), fill="toself", fillcolor="rgba(37,99,235,0.2)", line=dict(width=0), name=f"{lv}% 區間"))
        f2.add_trace(go.Scatter(x=d["month"], y=d["prediction"], name="凍結點預測", line=dict(dash="dash")))
        f2.add_trace(go.Scatter(x=d["month"], y=d["actual"], name="實際", mode="lines+markers",
                                marker=dict(color=np.where(d["hit"] == 1, "#16a34a", "#dc2626"), size=9)))
        f2.update_layout(height=380, title="綠點＝落在區間內；紅點＝漏出")
        st.plotly_chart(f2)
        st.warning("momo B3 區間在 2024–2025 嚴重低覆蓋（實際值低於下界）：反映點預測模型在保留期高估（結構改變），區間無法彌補點預測偏誤。")
        st.caption("限制：" + man["limitations"])
ui.disclaim("interval", "retro")
ui.learn("intervals", "why_fail")

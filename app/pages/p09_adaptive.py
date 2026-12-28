import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # noqa: E702
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ui_common as ui
from mllab import adaptive as ad
from mllab.adapters.research import AD01, cread, jread, latest_batch
from mllab.backtest import run_backtest
from mllab.models import SPECS

key, ds, sid = ui.context("🔄 自適應學習與誤差修正（AD01）", "adaptive")
tab1, tab2 = st.tabs(["互動探索（驗證期）", "ML-RESEARCH-AD01 凍結結果"])

with tab1:
    st.markdown("在**驗證期**上以已揭露的誤差逐期修正基準模型的預測。互動結果屬探索，不構成選模依據；正式結論見 AD01 凍結批次。")
    opts = [o for o in ui.model_options(ds, sid) if o[2]]
    keys = [o[0] for o in opts]
    c1, c2 = st.columns(2)
    base = c1.selectbox("基準模型（保留不修正版本）", keys, index=keys.index("seasonal_naive") if "seasonal_naive" in keys else 0, format_func=lambda k: SPECS[k].name_zh)
    pool = c2.multiselect("集成／挑戰者候選池", keys, default=[k for k in ("last_value", "moving_average", "seasonal_naive", "linear_trend", "seasonal_log_trend") if k in keys],
                          format_func=lambda k: SPECS[k].name_zh)
    s1, s2, s3, s4, s5 = st.columns(5)
    alpha = s1.slider("EW α", 0.05, 0.9, 0.3, 0.05)
    k_res = s2.slider("殘差視窗 k", 1, 12, 3)
    lam = s3.slider("RLS 遺忘因子 λ", 0.80, 1.0, 0.95, 0.01)
    k_ens = s4.slider("權重/挑戰者視窗", 2, 12, 6)
    margin = s5.slider("挑戰者門檻", 0.0, 0.5, 0.10, 0.05)
    if st.button("執行自適應比較", type="primary"):
        pool = list(dict.fromkeys([base] + pool))
        preds = {}
        bar = st.progress(0.0)
        for i, k in enumerate(pool):
            r = run_backtest(ds, sid, k, ui.decomposition_params(ds) if k == "decomposition" else {}, "validation")
            if r.status == "OK":
                preds[k] = r.rows
            bar.progress((i + 1) / len(pool))
        if base not in preds:
            st.error("基準模型在驗证期無法完整預測。")
            st.stop()
        rows = preds[base]
        actual, prev = rows["actual"].to_numpy(), rows["prev_actual"].to_numpy()
        cands = {k: v["prediction"].to_numpy() for k, v in preds.items()}
        res = ad.run_all(actual, cands[base], prev, cands, base, {"alpha": alpha, "k_resid": k_res, "lam": lam, "k_ens": k_ens, "k_cc": k_ens, "margin": margin})
        st.session_state["adapt"] = (key, sid, base, rows, cands, res)
    A = st.session_state.get("adapt")
    if A and A[0] == key and A[1] == sid:
        _, _, base, rows, cands, res = A
        per = rows["target_period"]
        actual = rows["actual"].to_numpy()
        ev = pd.DataFrame([{"方法": n, "MAE 前": e["base"]["mae"], "MAE 後": e["adjusted"]["mae"], "WAPE 前 %": e["base"]["wape_pct"], "WAPE 後 %": e["adjusted"]["wape_pct"],
                            "RMSE 後": e["adjusted"]["rmse"], "方向正確率 前 %": e["base"]["direction_acc_pct"], "方向正確率 後 %": e["adjusted"]["direction_acc_pct"],
                            "是否改善": "✅ 改善" if e["improved"] else "❌ 未改善", "決策": e["decision"]} for n, e in res["evaluation"].items()])
        st.dataframe(ui.fmt_df(ev), hide_index=True)
        st.caption("決策規則：MAE 與 WAPE 同時低於基準才列為候選（ADOPT_CANDIDATE），否則保留原模型（KEEP_BASELINE）。改善不保證未來持續。")
        meth = st.selectbox("檢視方法", list(res["paths"]))
        path = res["paths"][meth]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=per, y=actual, name="實際", mode="lines+markers"))
        fig.add_trace(go.Scatter(x=per, y=cands[base], name="原始預測（基準）", line=dict(dash="dot")))
        fig.add_trace(go.Scatter(x=per, y=path["prediction"], name="修正後預測", line=dict(width=3)))
        fig.update_layout(height=380, hovermode="x unified", title="原始預測 vs 修正後預測")
        st.plotly_chart(fig)
        a, b = st.columns(2)
        with a:
            e0 = cands[base] - actual
            e1 = path["prediction"].to_numpy() - actual
            f2 = go.Figure()
            f2.add_trace(go.Bar(x=per, y=e0, name="基準每期誤差", opacity=0.5))
            f2.add_trace(go.Bar(x=per, y=e1, name="修正後每期誤差", opacity=0.7))
            f2.add_trace(go.Scatter(x=per, y=np.cumsum(e0), name="基準累積誤差"))
            f2.add_trace(go.Scatter(x=per, y=np.cumsum(e1), name="修正後累積誤差"))
            f2.update_layout(height=340, barmode="overlay", title="每期與累積誤差（預測−實際）")
            st.plotly_chart(f2)
        with b:
            coef_cols = [c for c in path.columns if c.startswith(("coef_before", "w0_before", "w1_before"))]
            w_cols = [c for c in path.columns if c.startswith("w_")]
            if coef_cols:
                st.plotly_chart(px.line(path.assign(period=per.values), x="period", y=coef_cols, title="調整係數（更新前）").update_layout(height=340))
            elif w_cols:
                st.plotly_chart(px.area(path.assign(period=per.values), x="period", y=w_cols, title="模型權重變化").update_layout(height=340))
            elif "champion" in path.columns:
                st.plotly_chart(px.scatter(path.assign(period=per.values), x="period", y="champion", title="冠軍模型（每期）").update_layout(height=340))
        with st.expander("每次更新前後的參數（逐期）"):
            st.dataframe(path.assign(period=per.values), hide_index=True)

with tab2:
    b = latest_batch(AD01 / "ad01_output")
    if b is None:
        st.warning("AD01 尚未執行。")
    else:
        man = jread(b / "manifest.json")
        st.markdown(f"批次 `{b.name}`｜{man['spec']}｜狀態 {man['status']}")
        dec = cread(b / "decisions.csv")
        st.markdown("**預先登錄決策（只用 ≤2023-12 資料凍結）與延伸期結果**")
        st.dataframe(dec, hide_index=True)
        s = cread(b / "summary.csv")
        st.dataframe(ui.fmt_df(s), hide_index=True)
        s2 = s.assign(組合=s["company"] + " " + s["base_method"])
        st.plotly_chart(px.bar(s2, x="method", y="wape_pct", color="period", barmode="group", facet_col="組合", facet_col_wrap=2,
                               labels={"wape_pct": "WAPE %", "method": ""}).update_layout(height=650))
        p = cread(b / "paths.csv")
        pick = st.selectbox("逐期路徑", sorted(s2["組合"].unique()))
        c, bm = pick.split()
        pm = st.selectbox("方法", sorted(p[(p.company == c) & (p.base_method == bm)]["method"].unique()))
        d = p[(p.company == c) & (p.base_method == bm) & (p.method == pm)]
        f3 = go.Figure()
        f3.add_trace(go.Scatter(x=d["period"], y=d["actual"], name="實際"))
        f3.add_trace(go.Scatter(x=d["period"], y=d["base_prediction"], name="TW01 凍結基準", line=dict(dash="dot")))
        f3.add_trace(go.Scatter(x=d["period"], y=d["adjusted_prediction"], name=pm, line=dict(width=3)))
        f3.add_vrect(x0="2024-01", x1="2025-12", fillcolor="rgba(234,88,12,0.08)", line_width=0, annotation_text="延伸期（已使用）")
        st.plotly_chart(f3)
        st.caption("限制：" + man["limitations"])
ui.disclaim("retro")
ui.learn("tuning_vs_retraining", "why_fail")

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # noqa: E702
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ui_common as ui
from mllab.dataset import period_label, shift_period
from mllab.features import FeatureDef, FeatureSpec, alignment_table, build_features, leakage_probe, target_transform

key, ds, sid = ui.context("🧩 特徵工程工作台", "features")
m = ds.meta.season_length
n = len(ds.series(sid))

st.markdown("**目標 Y**：t 期營收（相對尺度時為 t 期相對 t−1 期的成長率，預測後再換回金額）。**特徵 X**：只可使用預測當下已知的資訊。")
c1, c2, c3 = st.columns(3)
lags = c1.multiselect("Lag 滯後期", [1, 2, 3, 4, 6, 12, 24], default=[1, 2, 3] + ([12] if n >= 2 * m + 12 else []))
rm = c2.multiselect("Rolling Mean 視窗（shift 1）", [3, 6, 12], default=[3])
rs = c3.multiselect("Rolling Std 視窗（shift 1）", [3, 6, 12], default=[3])
c4, c5, c6, c7 = st.columns(4)
growth = c4.checkbox("歷史成長率（t−1 對 t−2）", True)
yoy = c5.checkbox("年度同期成長率（t−1 對 t−1−m）", n >= 2 * m + 12)
same = c6.checkbox("年度同期值（t−m）", False)
cal = c7.checkbox("月份季節性（sin/cos）", True)
scale = st.radio("尺度 Scale", ["relative", "none"], horizontal=True, format_func=lambda s: {"relative": "相對上期（建議；跨規模、樹模型可用）", "none": "原始金額"}[s])
feats = [FeatureDef("lag", k) for k in lags] + [FeatureDef("rolling_mean", 1, w) for w in rm] + [FeatureDef("rolling_std", 1, w) for w in rs]
if growth:
    feats.append(FeatureDef("growth", 1))
if yoy:
    feats.append(FeatureDef("yoy_growth", 1))
if same:
    feats.append(FeatureDef("seasonal_lag", m))
if cal:
    feats += [FeatureDef("month_sin"), FeatureDef("month_cos")]
pub = dict(ds.meta.feature_pub_lags)
if ds.feature_cols:
    st.markdown("**營運領先指標／外部市場指標**（L＝使用 t−L 期；必須 ≥ 發布落後，否則標記資料洩漏）")
    for c in ds.feature_cols:
        cc = st.columns([2, 1, 1, 2])
        use = cc[0].checkbox(f"使用 {c}", False, key=f"use_{c}")
        lag = int(cc[1].number_input("L", 0, 24, int(pub.get(c, 1)), key=f"lag_{c}"))
        pl = int(cc[2].number_input("發布落後", 1, 24, int(pub.get(c, 1)), key=f"pl_{c}"))
        kia = cc[3].checkbox("宣告預測時已知（如日曆）", False, key=f"kia_{c}")
        pub[c] = pl
        if use:
            feats.append(FeatureDef("exog", lag, 1, c, kia))
spec = FeatureSpec(feats, scale, pub)
val = spec.validate(m)
leak = spec.has_leakage(m)
if leak:
    st.error("⛔ 偵測到資料洩漏（LEAKAGE）：此特徵設定不可用於訓練。")
else:
    st.success(f"✅ {len(feats)} 個特徵皆僅使用預測時點前資訊；特徵版本 SHA `{spec.sha256()[:12]}`")
st.dataframe(alignment_table(spec, "y[t]", m), hide_index=True)

frame = ds.contiguous(sid)
if len(frame) > spec.max_lookback(m) + 2:
    labels = [period_label(p, ds.freq) for p in frame["period"]]
    t_label = st.select_slider("時間對齊圖：選擇目標期 t", options=labels[spec.max_lookback(m) + 1:], value=labels[min(len(labels) - 1, spec.max_lookback(m) + 13)])
    t_idx = labels.index(t_label)
    fig = go.Figure()
    for i, f in enumerate(spec.features):
        lo, hi = f.offsets(m)
        xs = [period_label(shift_period(frame["period"].iloc[t_idx], -o, ds.freq), ds.freq) for o in range(lo, hi + 1)]
        bad = next(v for v in val if v["feature"] == f.name)["status"] == "LEAKAGE"
        fig.add_trace(go.Scatter(x=xs, y=[f.name] * len(xs), mode="markers+lines", marker=dict(size=11, color="red" if bad else "#2563eb"), name=f.name, showlegend=False))
    fig.add_trace(go.Scatter(x=[t_label], y=["Y 目標"], mode="markers", marker=dict(size=16, symbol="star", color="orange"), name="Y", showlegend=False))
    fig.add_vline(x=t_label, line_dash="dash", line_color="orange")
    fig.update_layout(height=60 + 26 * (len(spec.features) + 1), xaxis_title="期間（藍＝合法輸入，紅＝洩漏，星＝目標）", margin=dict(l=10, r=10, t=20, b=40))
    st.plotly_chart(fig)
    ok = leakage_probe(frame, spec, ds.freq, m, t_idx)
    (st.success if ok else st.error)(f"自動洩漏測試（擾動 t 及之後的所有值，t 期特徵是否改變）：{'通過，t 期特徵未改變' if ok else '失敗，t 期特徵讀到當期或未來資訊'}")
    X = build_features(frame, spec, ds.freq, m)
    Y = target_transform(frame, spec)
    prev = pd.concat([frame[["period", "y"]].assign(period=lambda d: d["period"].dt.strftime("%Y-%m")), Y.rename("Y（轉換後目標）"), X], axis=1)
    st.markdown("**X／Y 預覽（前 3 列含滯後產生的缺值，訓練時排除並計數）**")
    st.dataframe(prev.iloc[max(0, t_idx - 8): t_idx + 1], hide_index=True)
    st.caption(f"有效訓練列（無缺值）：{int((X.notna().all(axis=1) & Y.notna()).sum())} / {len(frame)}")
if st.button("套用此特徵設定到模型訓練／調參／競賽", type="primary", disabled=leak):
    st.session_state["feature_spec"] = spec.to_dict()
    st.success("已套用。ML 模型將使用此特徵設定；統計與基準模型不使用特徵。")
if st.session_state.get("feature_spec") and st.button("清除自訂特徵（改用預設）"):
    st.session_state.pop("feature_spec")
ui.learn("x_and_y", "why_features", "no_future_data")

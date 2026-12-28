import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # noqa: E702
import hashlib
import json

import pandas as pd
import plotly.express as px
import streamlit as st

import ui_common as ui
from mllab.contract import ColumnMapping, add_total_series, ingest, profile, read_table
from mllab.dataset import DatasetMeta

key, ds, sid = ui.context("🗂️ 資料管理與品質檢查", "data", need_series=False)
tab_q, tab_up = st.tabs(["目前資料集品質報告", "匯入新資料（CSV / Excel）"])


show_profile = ui.show_profile  # R01 BUG-01: shared helper; each call passes its scope ("current" / "upload")


with tab_q:
    st.markdown(f"**{ds.meta.name}**｜來源：{ds.meta.source}")
    st.markdown(f"口徑：{ds.meta.metric_definition}")
    c = st.columns(4)
    c[0].metric("驗證期起", ds.meta.validation_start or "—")
    c[1].metric("測試期起", ds.meta.test_start or "—")
    eff = ui.test_status_info(ds)
    c[2].metric("測試期狀態", {"fresh": "全新", "previously_used": "已使用", "sealed": "封存"}.get(eff["status"], eff["status"]))
    c[3].metric("特徵欄位", len(ds.feature_cols))
    st.caption("測試期狀態依據：" + ui.describe_test_status(eff))
    for n in ds.meta.notes:
        st.caption("• " + n)
    if ds.meta.feature_pub_lags:
        st.caption("特徵發布落後（publication lag）：" + json.dumps(ds.meta.feature_pub_lags, ensure_ascii=False))
    prof = profile(ds)
    show_profile(prof, "current")
    st.markdown("**缺漏值熱圖（序列 × 欄位）**")
    miss = ds.df.groupby("series_id")[["y"] + ds.feature_cols].apply(lambda g: g.isna().mean() * 100)
    st.plotly_chart(px.imshow(miss, text_auto=".0f", color_continuous_scale="Blues", labels={"color": "缺漏 %"}, aspect="auto"))
    st.dataframe(ds.df.head(200), hide_index=True)

with tab_up:
    st.markdown("上傳後請完成欄位映射。系統只檢查與標示問題，**不會自動補值、刪除或推測日期**。匯入檔另存不可變複本（以 SHA-256 命名）。")
    f = st.file_uploader("選擇 CSV 或 Excel 檔", type=["csv", "xlsx"])
    if f is not None:
        data = f.getvalue()
        try:
            raw = read_table(data, f.name)
        except Exception as e:  # noqa: BLE001
            st.error(str(e))
            st.stop()
        st.dataframe(raw.head(20), hide_index=True)
        cols = list(raw.columns)
        c1, c2, c3 = st.columns(3)
        date_col = c1.selectbox("日期欄位", cols)
        target_col = c2.selectbox("預測目標欄位（Y）", [c for c in cols if c != date_col])
        series_col = c3.selectbox("公司／平台／類別欄位（可無）", ["（無，單一序列）"] + [c for c in cols if c not in (date_col, target_col)])
        feat = st.multiselect("數值特徵欄位（X 候選）", [c for c in cols if c not in (date_col, target_col, series_col)])
        c4, c5, c6, c7 = st.columns(4)
        freq = c4.selectbox("資料週期", ["M", "W", "D"], format_func=lambda x: {"M": "月", "W": "週", "D": "日"}[x])
        currency = c5.text_input("貨幣", "TWD")
        unit = c6.text_input("金額單位", "元")
        horizon = c7.number_input("預測期間（期數）", 1, 24, 6)
        metric_def = st.text_input("金額口徑（必填，例如：公司合併營收／平台 GMV／商品銷售額／淨營收）", "")
        c8, c9 = st.columns(2)
        vstart = c8.text_input("驗證期起點（YYYY-MM-DD）", "")
        tstart = c9.text_input("測試期起點（YYYY-MM-DD，可空白）", "")
        pub = {}
        if feat:
            st.markdown("特徵發布落後（預測當下最晚可取得到 t−L 期；L 至少 1）")
            pc = st.columns(min(4, len(feat)))
            for i, c in enumerate(feat):
                pub[c] = int(pc[i % len(pc)].number_input(f"{c} L", 1, 24, 1, key=f"pub_{c}"))
        synth = st.checkbox("這是合成資料（SYNTHETIC，僅供工程測試）", value="synthetic" in f.name.lower())
        agg = st.checkbox("若資料比宣告週期更細，加總為宣告週期", value=False)
        additive = False
        if not series_col.startswith("（無"):
            additive = st.checkbox("各序列不重疊且可加總（例如商品類別）：建立 TOTAL 總量序列，啟用「由下而上 Bottom-up」", value=False,
                                   help="僅在各序列金額互不重疊、相加即等於總量時勾選。公司之間（例如 momo 與 PChome）不屬於此情形。")
        name = st.text_input("資料集名稱", f.name.rsplit(".", 1)[0])
        if not metric_def.strip():
            st.warning("請填寫金額口徑；未確認口徑時不得把公司合併營收當作 GMV 或淨營收。")
        meta = DatasetMeta(name=name, source=f"上傳檔 {f.name}（SHA-256 {hashlib.sha256(data).hexdigest()[:12]}…）", frequency=freq, currency=currency,
                           unit=unit, metric_definition=metric_def, is_synthetic=synth, validation_start=vstart or None,
                           test_start=tstart or None, feature_pub_lags=pub, dataset_id=hashlib.sha256(data).hexdigest()[:16])
        mapping = ColumnMapping(date_col, target_col, None if series_col.startswith("（無") else series_col, feat, freq, agg)
        new, issues = ingest(raw, mapping, meta)
        total_conflict = False
        if new is not None and additive:
            new2, msg = add_total_series(new)
            if new2 is None:
                st.error(msg)
                total_conflict = True
            else:
                new, meta = new2, new2.meta
                st.info(msg)
        if total_conflict:
            pass
        elif new is None:
            st.error("欄位映射錯誤：\n" + "\n".join(f"- {i.message}" for i in issues))
        else:
            prof_new = profile(new, issues)
            show_profile(prof_new, "upload")
            ok = prof_new["trainable"] and metric_def.strip()
            if st.button("加入工作台（儲存不可變複本）", type="primary", disabled=not ok):
                d = ui.upload_dir()
                csv_path = d / f"{meta.dataset_id}.csv"
                if csv_path.exists():
                    st.info("相同內容的檔案已匯入過（SHA 相同），不重複寫入。")
                else:
                    with open(csv_path, "xb") as fh:
                        fh.write(new.df.assign(period=new.df["period"].dt.strftime("%Y-%m-%d")).to_csv(index=False).encode("utf-8"))
                    meta.notes.append(f"預測期間設定：{horizon} 期")
                    with open(d / f"{meta.dataset_id}.meta.json", "xb") as fh:
                        fh.write(json.dumps(meta.to_dict(), ensure_ascii=False, indent=2).encode("utf-8"))
                    st.success("已加入。請在左側「資料集」選單切換。")
                    st.session_state["ds_key"] = f"upload:{meta.dataset_id}"
ui.disclaim("scope")
ui.learn("x_and_y", "no_future_data")

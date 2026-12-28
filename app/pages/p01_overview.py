import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # noqa: E702
import pandas as pd
import plotly.express as px
import streamlit as st

import ui_common as ui
from mllab.adapters.research import STATUS_ZH, catalog
from mllab import integrity

ui.context("🏠 研究總覽", "overview", need_series=False)


@st.cache_data(show_spinner="讀取既有研究成果（唯讀）…", ttl=300)
def _cat():
    return catalog(load=True)


cat = _cat()
counts = pd.Series([c["status_zh"] for c in cat]).value_counts()
cols = st.columns(6)
for col, s in zip(cols, STATUS_ZH.values()):
    col.metric(s, int(counts.get(s, 0)))
st.info("目前沒有任何工作包獲得「已核准部署」。所有回溯結果均假設前月資料已公布，發布時點未經驗證。")

table = pd.DataFrame([{
    "工作包": c["id"], "名稱": c["title"], "狀態": c["status_zh"], "資料來源": c["sources"], "模型類型": c["models"],
    "最佳驗證模型／結果": c.get("best", "—"), "保留期結果": c.get("holdout", "—"), "版本": c.get("version", "—"),
    "最近執行": c.get("last_run") or "—", "路徑": c["folder_rel"]} for c in cat])
st.dataframe(table, hide_index=True, column_config={"最佳驗證模型／結果": st.column_config.TextColumn(width="large"),
                                                     "保留期結果": st.column_config.TextColumn(width="large")})

st.subheader("工作包明細")
pick = st.selectbox("選擇工作包", [c["id"] for c in cat], format_func=lambda i: next(f"{c['id']}｜{c['title']}" for c in cat if c["id"] == i))
c = next(x for x in cat if x["id"] == pick)
a, b = st.columns([2, 1])
with a:
    st.markdown(f"**狀態：{c['status_zh']}**（{c['status']}）")
    st.write(c["status_reason"])
    st.markdown(f"**研究限制：** {c['limitations']}")
with b:
    st.markdown(f"**資料夾：** `{c['folder_rel']}`")
    for p in c.get("paths", []):
        st.markdown(f"- `{p}`")
if c.get("load_error"):
    st.error("讀取成果時發生錯誤（未以假資料填補）：" + c["load_error"])
for name, df in (c.get("metrics") or {}).items():
    st.markdown(f"**{name}**")
    st.dataframe(ui.fmt_df(df), hide_index=True)
if c.get("checks"):
    st.markdown("**成果檔 SHA-256 交叉驗證**")
    st.dataframe(pd.DataFrame(c["checks"]), hide_index=True)
if pick == "ML-RESEARCH-TW01" and c.get("metrics"):
    hm = c["metrics"]["保留期 (2024–2025，已使用)"]
    vm = c["metrics"]["驗證期 (2021–2023)"]
    vm2 = vm[vm["group"] != "C"].assign(期間="驗證 2021–2023")
    hm2 = hm.assign(期間="保留 2024–2025（已使用）")
    fig = px.bar(pd.concat([vm2[["company", "method", "wape_pct", "期間"]], hm2[["company", "method", "wape_pct", "期間"]]]),
                 x="method", y="wape_pct", color="期間", barmode="group", facet_col="company", labels={"wape_pct": "WAPE %", "method": "方法"})
    st.plotly_chart(fig)
    st.caption("momo B3 在保留期 WAPE 明顯上升（泛化下降）；此為既有凍結結果，工作台不重新選模。")

st.subheader("既有研究成果完整性")
if not integrity.BASELINE.is_file():
    st.caption("此環境未提供 G0 基準清冊。")
elif st.button("執行完整性檢查（對照 G0 SHA-256 基準）"):
    s = integrity.summary()
    (st.success if s["pass"] else st.error)(f"{s['unchanged']}/{s['files']} 個既有檔案與 G0 基準一致；修改 {len(s['modified'])}、遺失 {len(s['missing'])}")
    if not s["pass"]:
        st.write(s)
ui.disclaim("previously_used", "not_official")

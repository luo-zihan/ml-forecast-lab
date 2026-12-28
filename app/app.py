"""ML Forecast Lab — Streamlit entry point (left navigation, 12 pages)."""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

st.set_page_config(page_title="ML Forecast Lab｜機器學習實驗與監控工作台", page_icon="📈", layout="wide")

P = Path(__file__).resolve().parent / "pages"
pages = {
    "研究與資料": [
        st.Page(P / "p01_overview.py", title="1 研究總覽", icon="🏠", default=True),
        st.Page(P / "p02_data.py", title="2 資料管理", icon="🗂️"),
        st.Page(P / "p03_eda.py", title="3 探索性分析", icon="🔍"),
        st.Page(P / "p04_features.py", title="4 特徵工程", icon="🧩"),
    ],
    "模型": [
        st.Page(P / "p05_train.py", title="5 模型訓練", icon="🏋️"),
        st.Page(P / "p06_tune.py", title="6 自動調參", icon="🎛️"),
        st.Page(P / "p07_compare.py", title="7 模型競賽", icon="🏆"),
        st.Page(P / "p08_forecast.py", title="8 預測與區間", icon="📈"),
    ],
    "營運與管理": [
        st.Page(P / "p09_adaptive.py", title="9 自適應學習", icon="🔄"),
        st.Page(P / "p10_monitor.py", title="10 模型監控", icon="🩺"),
        st.Page(P / "p11_experiments.py", title="11 實驗與版本", icon="🗃️"),
        st.Page(P / "p12_reports.py", title="12 報告中心", icon="📑"),
    ],
}
with st.sidebar:
    st.markdown("## 📈 ML Forecast Lab")
    st.caption("個人機器學習技術研究工作台（ML-LAB-UI01）｜非小組正式模型、非部署核准")
st.navigation(pages, expanded=True).run()

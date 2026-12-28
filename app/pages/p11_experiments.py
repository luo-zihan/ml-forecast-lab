import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # noqa: E702
import json
from pathlib import Path

import pandas as pd
import streamlit as st

import ui_common as ui
from mllab.tracking import code_sha256

key, ds, sid = ui.context("🗃️ 實驗與版本管理", "experiments", need_series=False)
tr = ui.tracker()
runs = tr.runs()
st.caption(f"實驗庫：`{tr.db}`｜目前程式版本 code SHA `{code_sha256()[:12]}`｜紀錄只可新增，不可修改或刪除（SQLite trigger）。")
if runs.empty:
    st.info("尚無實驗紀錄。到「模型訓練」或「模型競賽」頁執行後會自動記錄。")
    st.stop()
f1, f2, f3 = st.columns(3)
dsf = f1.multiselect("資料集", sorted(runs["dataset"].unique()))
mf = f2.multiselect("模型", sorted(runs["model_key"].unique()))
ef = f3.multiselect("實驗", sorted(runs["experiment"].unique()))
v = runs
if dsf:
    v = v[v["dataset"].isin(dsf)]
if mf:
    v = v[v["model_key"].isin(mf)]
if ef:
    v = v[v["experiment"].isin(ef)]
cols = ["run_id", "experiment", "created_utc", "dataset", "series_id", "model_key", "eval_phase", "eval_range", "status", "lock_id", "is_synthetic", "fit_seconds"]
st.dataframe(v[cols], hide_index=True)

rid = st.selectbox("選擇 Run", list(v["run_id"]))
r = tr.get_run(rid)
a, b = st.columns(2)
with a:
    st.markdown("**紀錄內容**")
    st.json({k: r[k] for k in ("run_id", "experiment", "dataset", "data_sha256", "series_id", "model_key", "params_json", "seed", "window", "feature_spec_sha256",
                               "spec_version", "spec_sha256", "code_sha256", "train_range", "eval_phase", "eval_range", "status", "applicability", "error",
                               "artifact_dir", "model_sha256", "predictions_sha256", "lock_id")}, expanded=False)
    st.json(json.loads(r["env_json"]), expanded=False)
with b:
    st.markdown("**評估指標**")
    st.dataframe(tr.metrics(rid), hide_index=True)
    man = Path(r["artifact_dir"]) / "manifest.json"
    if man.exists():
        st.markdown("**檔案 manifest（SHA-256）**")
        st.json(json.loads(man.read_text(encoding="utf-8")), expanded=False)

st.subheader("重新載入、重現、啟用與回滾")
series_key = f"{r['dataset']}::{r['series_id']}"
c1, c2, c3, c4 = st.columns(4)
if c1.button("重新載入模型（驗證 SHA）", disabled=not r["model_sha256"]):
    try:
        mdl = tr.load_model(rid)
        st.success(f"已載入 {type(mdl).__name__}；SHA 驗證通過。參數：{mdl.params}")
    except Exception as e:  # noqa: BLE001
        st.error(str(e))
if c2.button("重現結果（重跑並比對預測）", disabled=not r["predictions_sha256"]):
    cand = None
    for k in ui.all_datasets():
        d = ui.get_dataset(k)
        if d.sha256() == r["data_sha256"]:
            cand = d
            break
    if cand is None:
        st.error("找不到相同 SHA-256 的資料集，無法重現。")
    else:
        rep = tr.reproduce(rid, cand)
        (st.success if rep.get("reproducible") else st.error)(f"可重現：{rep.get('reproducible')}｜最大差異 {rep.get('max_abs_diff')}｜{rep.get('note', rep.get('reason', ''))}")
if c3.button("設為啟用版本"):
    tr.activate(rid, series_key, "UI 手動啟用")
    st.success(f"已啟用（{series_key}）")
if c4.button("回滾到上一個啟用版本"):
    prev = tr.rollback(series_key)
    st.success(f"已回滾到 {prev}") if prev else st.warning("沒有可回滾的上一版本。")
st.markdown(f"目前啟用版本（{series_key}）：`{tr.active(series_key) or '—'}`")
st.markdown("**啟用／回滾事件紀錄（附加式，不覆寫）**")
st.dataframe(tr.events(), hide_index=True)
st.markdown("**選模鎖定紀錄（SelectionLock）**")
st.dataframe(tr.locks(), hide_index=True)
st.caption("啟用狀態僅代表研究工作台內的版本標記，不代表正式部署核准。")

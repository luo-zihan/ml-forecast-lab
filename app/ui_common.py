"""Shared UI helpers: sidebar context, disclaimers, learning aids, chart helpers."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

LAB = Path(__file__).resolve().parents[1]
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

from mllab.adapters.datasets import BUILTIN, available_builtins, load_builtin  # noqa: E402
from mllab.config import DISCLAIMERS, FREQ_LABEL, STORE_ROOT  # noqa: E402
from mllab.dataset import Dataset, DatasetMeta, period_label  # noqa: E402
from mllab.explain import PAGE_HELP, TOPICS  # noqa: E402
from mllab.tracking import Tracker, describe_test_status, effective_test_status  # noqa: E402

SPLIT_COLORS = {"train": "rgba(100,116,139,0.06)", "validation": "rgba(37,99,235,0.08)", "test": "rgba(234,88,12,0.10)"}
SPLIT_ZH = {"train": "訓練期", "validation": "驗證期", "test": "測試期"}


@st.cache_resource(show_spinner="載入既有研究資料（唯讀）…")
def _builtin(key: str) -> Dataset:
    return load_builtin(key)


@st.cache_resource
def tracker() -> Tracker:
    return Tracker()


def upload_dir() -> Path:
    d = STORE_ROOT / "uploads"
    d.mkdir(parents=True, exist_ok=True)
    return d


def saved_uploads() -> dict:
    out = {}
    for meta_file in sorted(upload_dir().glob("*.meta.json")):
        try:
            m = json.loads(meta_file.read_text(encoding="utf-8"))
            df = pd.read_csv(meta_file.with_name(meta_file.name.replace(".meta.json", ".csv")))
            out[f"upload:{m['dataset_id']}"] = Dataset(df=df, meta=DatasetMeta(**m))
        except Exception:  # noqa: BLE001
            continue
    return out


def all_datasets() -> dict:
    """Dataset key -> display label. R01 BUG-01b: Streamlit 1.69 selectbox round-trips the *label*, so labels
    must be unique; upload labels carry the dataset_id (first 8 hex, full id if still ambiguous)."""
    ds = available_builtins()
    for k, d in saved_uploads().items():
        base = ("🧪 " if d.meta.is_synthetic else "📤 ") + d.meta.name
        label = f"{base}（ID {d.meta.dataset_id[:8]}）"
        if label in ds.values():
            label = f"{base}（ID {d.meta.dataset_id}）"
        ds[k] = label
    return ds


def get_dataset(key: str) -> Dataset:
    if key in BUILTIN:
        return _builtin(key)
    return saved_uploads()[key]


DEFAULT_DS = "tw_company"
_QP_MAX_LEN = 200                     # longer values are rejected outright (never echoed)
MSG_DS_GONE = "先前選擇的資料集已不存在或無法讀取，已改用預設資料集。"
MSG_DS_INVALID = "網址中的資料集識別碼無效，已改用預設資料集。"
MSG_SID_INVALID = "網址中的序列識別碼無效，已改用第一個序列。"


def _qp(name: str):
    """A single query parameter as str, or None. Values are only ever compared against known keys."""
    v = st.query_params.get(name)
    return v if isinstance(v, str) else None


def _looks_like_upload_key(v: str) -> bool:
    return v.startswith("upload:") and len(v) == 23 and all(c in "0123456789abcdef" for c in v[7:])


def _resolve_dataset(options: dict):
    """R01 BUG-03 (Spec clarification C2-02): session selection -> URL ?ds= -> default. Returns (key, notice)."""
    default_key = DEFAULT_DS if DEFAULT_DS in options else "synthetic_demo"
    cur = st.session_state.get("ds_key")
    if cur is not None:
        if cur in options:
            return cur, None
        return default_key, MSG_DS_GONE
    q = _qp("ds")
    if q is None:
        return default_key, None
    if len(q) <= _QP_MAX_LEN and q in options:
        return q, None
    return default_key, (MSG_DS_GONE if _looks_like_upload_key(q) else MSG_DS_INVALID)


def _sync_query_params(key: str, sid):
    """Write the effective selection into this browser tab's URL (per-tab persistence; no shared server state)."""
    want = {"ds": key, "sid": sid}
    for name, value in want.items():
        if _qp(name) != value:
            if value is None:
                if name in st.query_params:
                    del st.query_params[name]
            else:
                st.query_params[name] = value


def context(title: str, help_key: str, need_series: bool = True):
    """Render page header + sidebar selectors. Returns (dataset_key, Dataset, series_id)."""
    st.title(title)
    st.caption(PAGE_HELP.get(help_key, ""))
    options = all_datasets()
    with st.sidebar:
        st.markdown("### 資料集與序列")
        default_key, notice = _resolve_dataset(options)
        keys = list(options)
        if st.session_state.get("sb_dataset") is not None and st.session_state["sb_dataset"] not in options:
            del st.session_state["sb_dataset"]                                # stale widget value (dataset removed)
            notice = notice or MSG_DS_GONE
        if notice:
            st.session_state["ds_key"] = default_key
        key = st.selectbox("資料集 Dataset", keys, index=keys.index(default_key) if default_key in keys else 0,
                           format_func=lambda k: options[k], key="sb_dataset")
        if notice:
            st.warning(notice)
        st.session_state["ds_key"] = key
        ds = get_dataset(key)
        sids_all = ds.series_ids()
        sid = None
        if need_series:
            sids = sids_all
            prev = st.session_state.get("sid")
            if prev is None and not notice:                                  # new session (F5 / new tab): URL ?sid=
                q = _qp("sid")                                               # (ignored when ?ds= itself fell back)
                if q is not None and len(q) <= _QP_MAX_LEN and q in sids:
                    prev = q
                elif q is not None:
                    st.warning(MSG_SID_INVALID)
            sid = st.selectbox("序列 Series（公司／平台／類別）", sids, index=sids.index(prev) if prev in sids else 0, key="sb_series")
            st.session_state["sid"] = sid
        else:
            prev = st.session_state.get("sid") or _qp("sid")
            sid_for_url = prev if prev in sids_all else None
        _sync_query_params(key, sid if need_series else sid_for_url)
        eff = test_status_info(ds)
        st.caption(f"週期：{FREQ_LABEL[ds.freq]}｜幣別：{ds.meta.currency or '—'}｜測試期狀態：{eff['status']}"
                   + (f"（{describe_test_status(eff)}）" if eff["basis"] == "lab_test_runs" else ""))
        if ds.meta.is_synthetic:
            st.warning(DISCLAIMERS["synthetic"])
        st.divider()
        st.caption("主題：右上角 ⋮ → Settings 可切換淺色／深色。")
    return key, ds, sid


PROFILE_SCOPES = ("current", "upload")


def show_profile(prof: dict, scope: str):
    """Render a data-quality profile. R01 BUG-01: widget keys carry the caller's scope, so the same profile
    (same data SHA) can be shown once per scope in one run without a duplicate element key."""
    if scope not in PROFILE_SCOPES:
        raise ValueError(f"unknown profile scope {scope!r}")
    if prof["trainable"]:
        st.success(f"✅ 可訓練：{prof['n_rows']} 列、{prof['n_series']} 個序列；資料 SHA-256 `{prof['sha256'][:16]}…`")
    else:
        st.error("⛔ 不可訓練（已停止）：\n\n" + "\n".join(f"- {r}" for r in prof["blocking_reasons"]))
    iss = pd.DataFrame(prof["issues"])
    if len(iss):
        order = {"ERROR": 0, "WARNING": 1, "INFO": 2}
        iss = iss.sort_values("severity", key=lambda s: s.map(order))
        st.markdown("**檢查結果**")
        st.dataframe(iss[["severity", "code", "series_id", "message"]], hide_index=True)
    st.markdown("**各序列摘要（歷史長度、切分、有效樣本、異常）**")
    st.dataframe(fmt_df(pd.DataFrame(prof["series"])), hide_index=True)
    if prof["applicability"]:
        sids = list(prof["applicability"])
        s = st.selectbox("模型適用性：選擇序列", sids, key=f"app_{scope}_{prof['sha256'][:16]}")
        st.dataframe(pd.DataFrame(prof["applicability"][s]), hide_index=True)


def test_status_info(ds: Dataset) -> dict:
    """R01 BUG-04: effective test status from the experiment store (Fix Spec v1.0 §1.1)."""
    return effective_test_status(ds, tracker())


def test_status_disclaimer_key(eff: dict):
    if eff["status"] != "previously_used":
        return None
    return "previously_used" if eff["declared"] == "previously_used" else "disclosed_in_lab"


def disclaim(*keys):
    for k in keys:
        st.caption("ⓘ " + DISCLAIMERS[k])


def learn(*keys):
    with st.expander("📘 學習輔助 Learning aid", expanded=False):
        for k in keys:
            t, body = TOPICS[k]
            st.markdown(f"**{t}**\n\n{body}")


def time_range(ds: Dataset, sid: str, key: str = "tr", default_exclude_test: bool = True):
    s = ds.series(sid)
    periods = [period_label(p, ds.freq) for p in s["period"]]
    if not periods:
        return None, None
    end_default = periods[-1]
    if default_exclude_test and ds.meta.test_start:
        before = [p for p, ts in zip(periods, s["period"]) if ds.split_label(ts) != "test"]
        end_default = before[-1] if before else periods[-1]
    a, b = st.select_slider("時間範圍 Time range", options=periods, value=(periods[0], end_default), key=key)
    return pd.Timestamp(a + "-01") if len(a) == 7 else pd.Timestamp(a), pd.Timestamp(b + "-01") if len(b) == 7 else pd.Timestamp(b)


def shade_splits(fig: go.Figure, ds: Dataset, x0, x1):
    vs = pd.Timestamp(ds.meta.validation_start) if ds.meta.validation_start else None
    ts = pd.Timestamp(ds.meta.test_start) if ds.meta.test_start else None
    spans = []
    if vs:
        spans.append(("train", x0, min(vs, x1)))
        spans.append(("validation", vs, min(ts, x1) if ts else x1))
    if ts:
        spans.append(("test", ts, x1))
    for name, a, b in spans:
        if a < b:
            fig.add_vrect(x0=a, x1=b, fillcolor=SPLIT_COLORS[name], line_width=0, annotation_text=SPLIT_ZH[name], annotation_position="top left")
    return fig


def money(v, cur=""):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    a = abs(v)
    if cur == "TWD":
        if a >= 1e8:
            return f"{v/1e8:,.2f} 億"
        if a >= 1e4:
            return f"{v/1e4:,.1f} 萬"
    return f"{v:,.0f}"


def pct(v, d=2):
    return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}%"


def fmt_df(df: pd.DataFrame) -> pd.DataFrame:
    return df.replace({np.nan: None})


def lock_key(ds_key, sid):
    return f"lock::{ds_key}::{sid}"


def current_spec():
    from mllab.features import FeatureSpec
    d = st.session_state.get("feature_spec")
    return FeatureSpec.from_dict(d) if d else None


def model_options(ds, sid):
    from mllab.models import FAMILY_ZH, SPECS, applicable
    out = []
    for k, s in SPECS.items():
        ok, why = applicable(ds, sid, k, decomposition_params(ds) if k == "decomposition" else None)
        out.append((k, f"{'✅' if ok else '⛔'} [{FAMILY_ZH[s.family]}] {s.name_zh} {s.name_en}", ok, why))
    return out


def decomposition_params(ds):
    cols = ds.feature_cols
    cc = next((c for c in cols if "count" in c.lower()), None)
    ac = next((c for c in cols if "avg" in c.lower()), None)
    return {"count_col": cc, "avg_col": ac, "base": "linear_trend", "window": 7}


def param_widgets(key: str, ds, prefix: str = "p") -> dict:
    """Widgets for a model's hyper-parameters (defaults + tuning space)."""
    from mllab.models import SPECS
    sp = SPECS[key]
    params = dict(sp.defaults)
    if key == "decomposition":
        params.update(decomposition_params(ds))
        cols = ds.feature_cols or ["（無）"]
        params["count_col"] = st.selectbox("交易數欄位", cols, index=cols.index(params["count_col"]) if params["count_col"] in cols else 0, key=f"{prefix}_cc")
        params["avg_col"] = st.selectbox("平均交易金額欄位", cols, index=cols.index(params["avg_col"]) if params["avg_col"] in cols else 0, key=f"{prefix}_ac")
        params["base"] = st.selectbox("驅動因子預測方法", ["linear_trend", "last_value", "moving_average"], key=f"{prefix}_base")
        params["window"] = int(st.number_input("驅動因子歷史視窗", 3, 120, 7, key=f"{prefix}_win"))
        return params
    if key == "bottom_up":
        params["base"] = st.selectbox("各組成序列的預測方法", ["seasonal_naive", "last_value", "moving_average", "linear_trend", "seasonal_log_trend"], key=f"{prefix}_bu_base")
        if params["base"] == "moving_average":
            params["k"] = int(st.number_input("移動平均期數 k", 2, 24, 3, key=f"{prefix}_bu_k"))
        st.caption("目標序列（例如 TOTAL）= 其他各序列預測值加總；系統會先驗證歷史上「加總 = 總量」。")
        return params
    tuned = st.session_state.get(f"tuned::{key}")
    if tuned:
        st.caption(f"已套用自動調參結果：{tuned}")
        params.update(tuned)
    for name, spec in sp.space.items():
        cur = params.get(name)
        if spec[0] == "int":
            params[name] = int(st.number_input(name, int(spec[1]), int(spec[2]), int(cur if cur is not None else spec[1]), key=f"{prefix}_{key}_{name}"))
        elif spec[0] == "float":
            params[name] = float(st.number_input(name, float(spec[1]), float(spec[2]), float(cur if cur is not None else spec[1]), format="%.4f", key=f"{prefix}_{key}_{name}"))
        else:
            opts = list(spec[1])
            params[name] = st.selectbox(name, opts, index=opts.index(cur) if cur in opts else 0, key=f"{prefix}_{key}_{name}")
    if not sp.space:
        st.caption("此方法沒有可調整的超參數（固定規則或由資料估計）。")
    return params


def actual_vs_pred(rows, ds, title=""):
    fig = go.Figure()
    ok = rows[rows["status"] == "OK"]
    fig.add_trace(go.Scatter(x=rows["target_period"], y=rows["actual"], name="實際值", mode="lines+markers"))
    fig.add_trace(go.Scatter(x=ok["target_period"], y=ok["prediction"], name="預測值", mode="lines+markers", line=dict(dash="dash")))
    fig.update_layout(height=360, title=title, hovermode="x unified", yaxis_title=ds.meta.currency)
    return fig

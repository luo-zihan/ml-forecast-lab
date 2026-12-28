"""Data contract: ingestion with column mapping + quality profile (F02)."""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .config import FREQ_LABEL, RESEARCH_SETTINGS, SEASON_LENGTH
from .dataset import Dataset, DatasetMeta, normalize_period, period_label


@dataclass
class Issue:
    severity: str        # ERROR / WARNING / INFO
    code: str
    message: str         # 繁體中文說明
    series_id: Optional[str] = None
    detail: dict = field(default_factory=dict)

    def to_dict(self):
        return {"severity": self.severity, "code": self.code, "message": self.message,
                "series_id": self.series_id, "detail": self.detail}


@dataclass
class ColumnMapping:
    date_col: str
    target_col: str
    series_col: Optional[str] = None
    feature_cols: list = field(default_factory=list)
    frequency: str = "M"
    aggregate_finer: bool = False   # 使用者明確同意將較細粒度資料加總


def read_table(data: bytes, filename: str) -> pd.DataFrame:
    """Read CSV (utf-8 / utf-8-sig / big5) or XLSX from bytes."""
    name = filename.lower()
    if name.endswith((".xlsx", ".xlsm")):
        return pd.read_excel(io.BytesIO(data), engine="openpyxl")
    last = None
    for enc in ("utf-8-sig", "utf-8", "big5", "cp950"):
        try:
            return pd.read_csv(io.BytesIO(data), encoding=enc)
        except (UnicodeDecodeError, pd.errors.ParserError) as e:
            last = e
    raise ValueError(f"無法讀取檔案（嘗試 UTF-8/Big5）：{last}")


def ingest(raw: pd.DataFrame, mapping: ColumnMapping, meta: DatasetMeta) -> tuple[Optional[Dataset], list[Issue]]:
    """Map raw columns into the standard long format. Never fills or drops silently."""
    issues: list[Issue] = []
    for col, label in [(mapping.date_col, "日期欄位"), (mapping.target_col, "預測目標欄位")]:
        if not col or col not in raw.columns:
            issues.append(Issue("ERROR", "MISSING_REQUIRED", f"必要的{label}未映射或不存在：{col!r}"))
    if mapping.series_col and mapping.series_col not in raw.columns:
        issues.append(Issue("ERROR", "MISSING_SERIES_COL", f"序列欄位不存在：{mapping.series_col!r}"))
    for c in mapping.feature_cols:
        if c not in raw.columns:
            issues.append(Issue("ERROR", "MISSING_FEATURE", f"特徵欄位不存在：{c!r}"))
    if mapping.frequency not in SEASON_LENGTH:
        issues.append(Issue("ERROR", "BAD_FREQ", f"不支援的資料週期：{mapping.frequency}"))
    if any(i.severity == "ERROR" for i in issues):
        return None, issues

    df = pd.DataFrame()
    raw_dates = pd.to_datetime(raw[mapping.date_col], errors="coerce")
    bad_dates = int(raw_dates.isna().sum() - raw[mapping.date_col].isna().sum())
    if raw[mapping.date_col].isna().any() or bad_dates > 0:
        issues.append(Issue("ERROR", "BAD_DATE", f"日期欄位有 {int(raw_dates.isna().sum())} 列無法解析或為空白；請修正來源資料，系統不會自動推測日期。"))
    df["series_id"] = raw[mapping.series_col].astype(str) if mapping.series_col else "default"
    df["period"] = normalize_period(raw_dates, mapping.frequency)
    df["_raw_date"] = raw_dates
    y_num = pd.to_numeric(raw[mapping.target_col], errors="coerce")
    non_numeric = int((y_num.isna() & raw[mapping.target_col].notna()).sum())
    if non_numeric:
        issues.append(Issue("ERROR", "TARGET_NOT_NUMERIC", f"預測目標有 {non_numeric} 列不是數值。"))
    df["y"] = y_num
    for c in mapping.feature_cols:
        v = pd.to_numeric(raw[c], errors="coerce")
        nn = int((v.isna() & raw[c].notna()).sum())
        if nn:
            issues.append(Issue("WARNING", "FEATURE_NOT_NUMERIC", f"特徵 {c} 有 {nn} 列不是數值，視為缺漏。"))
        df[c] = v
    df = df[df["period"].notna()].copy()

    # 粒度檢查：同一序列同一期間有多個不同原始日期 → 資料比宣告週期更細
    grp = df.groupby(["series_id", "period"])["_raw_date"].nunique()
    finer = grp[grp > 1]
    if len(finer):
        if mapping.aggregate_finer:
            agg = {"y": "sum", **{c: "sum" for c in mapping.feature_cols}}
            df = df.groupby(["series_id", "period"], as_index=False).agg(agg)
            issues.append(Issue("INFO", "AGGREGATED", f"依使用者選擇，已將較細粒度資料加總為{FREQ_LABEL[mapping.frequency]}（{len(finer)} 個序列×期間）。特徵亦以加總處理，若特徵不可加總請改用自行彙總的資料。"))
            meta.notes.append("較細粒度資料已依使用者選擇加總")
        else:
            issues.append(Issue("ERROR", "GRANULARITY", f"有 {len(finer)} 個序列×期間含多個不同日期，資料粒度比宣告的{FREQ_LABEL[mapping.frequency]}更細。請改選正確週期，或勾選「加總為宣告週期」。",
                                detail={"examples": [f"{s}@{period_label(p, mapping.frequency)}" for s, p in list(finer.index[:5])]}))
    df = df.drop(columns=["_raw_date"], errors="ignore")
    meta.frequency = mapping.frequency
    ds = Dataset(df=df, meta=meta)
    return ds, issues


def _robust_z(x: np.ndarray) -> np.ndarray:
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    if not np.isfinite(mad) or mad == 0:
        return np.zeros_like(x)
    return 0.6745 * (x - med) / mad


def profile(ds: Dataset, ingest_issues: Optional[list[Issue]] = None) -> dict:
    """Quality report. trainable=False whenever any ERROR exists."""
    from .models import applicability_table   # local import avoids cycle

    issues: list[Issue] = list(ingest_issues or [])
    m = ds.meta.season_length
    freq = ds.freq
    df = ds.df
    series_rows = []
    if df.empty:
        issues.append(Issue("ERROR", "EMPTY", "資料沒有任何有效列。"))
    # 重複
    dup_all = df.duplicated(keep=False)
    if dup_all.any():
        issues.append(Issue("WARNING", "EXACT_DUPLICATES", f"有 {int(df.duplicated().sum())} 列完全重複（保留，不自動刪除）。"))
    key_dup = df.duplicated(["series_id", "period"], keep=False) & ~dup_all
    if key_dup.any():
        bad = df[key_dup]
        issues.append(Issue("ERROR", "CONFLICTING_DUPLICATES", f"有 {bad[['series_id','period']].drop_duplicates().shape[0]} 個序列×期間出現不同目標值，無法判定哪一筆正確。",
                            detail={"examples": [f"{r.series_id}@{period_label(r.period, freq)}" for r in bad.head(5).itertuples()]}))
    # 目標缺漏、負值
    miss_y = df["y"].isna()
    if miss_y.any():
        issues.append(Issue("ERROR", "TARGET_MISSING", f"預測目標有 {int(miss_y.sum())} 個缺漏值；系統不補值。"))
    if not ds.meta.allow_negative and (df["y"] < 0).any():
        issues.append(Issue("ERROR", "NEGATIVE_TARGET", f"預測目標有 {int((df['y'] < 0).sum())} 個負值，不符合營收研究口徑（需另訂規格才允許）。"))
    inf_y = ~np.isfinite(df["y"].fillna(0))
    if inf_y.any():
        issues.append(Issue("ERROR", "TARGET_INF", "預測目標含無限值。"))
    for c in ds.feature_cols:
        n = int(df[c].isna().sum())
        if n:
            issues.append(Issue("WARNING", "FEATURE_MISSING", f"特徵 {c} 有 {n} 個缺漏值（模型訓練時含缺漏的列將被排除並計數）。"))

    for sid in ds.series_ids():
        s = ds.series(sid).drop_duplicates("period")
        cont = ds.contiguous(sid)
        n = int(s["y"].notna().sum())
        gaps = cont[cont["y"].isna()]["period"]
        missing_periods = [period_label(p, freq) for p in gaps if p not in set(s["period"])]
        if missing_periods:
            issues.append(Issue("WARNING", "GAPS", f"序列 {sid} 有 {len(missing_periods)} 個缺少期間（不補值，依賴連續滯後的模型將排除受影響列）。", sid,
                                {"missing": missing_periods[:24]}))
        if n < RESEARCH_SETTINGS["min_series_length"]:
            issues.append(Issue("ERROR", "TOO_SHORT", f"序列 {sid} 只有 {n} 期，少於最低 {RESEARCH_SETTINGS['min_series_length']} 期。", sid))
        elif n < 2 * m:
            issues.append(Issue("WARNING", "SHORT_FOR_SEASONAL", f"序列 {sid} 只有 {n} 期，不足兩個完整季節週期（{2*m}），季節性模型不適用。", sid))
        if n < RESEARCH_SETTINGS["ml_min_rows_tree"] + 3:
            issues.append(Issue("WARNING", "SHORT_FOR_ML", f"序列 {sid} 長度 {n}，樹模型有效訓練樣本不足（需 ≥ {RESEARCH_SETTINGS['ml_min_rows_tree']} 列扣除滯後後）。", sid))
        y = s["y"].to_numpy(float)
        outliers = []
        if n >= 6:
            with np.errstate(divide="ignore", invalid="ignore"):
                mom = y[1:] / y[:-1] - 1
            z = _robust_z(mom)
            for i in np.where(np.abs(z) > RESEARCH_SETTINGS["anomaly_robust_z"])[0]:
                outliers.append({"period": period_label(s["period"].iloc[i + 1], freq), "mom_pct": float(mom[i] * 100), "robust_z": float(z[i])})
            q1, q3 = np.nanpercentile(y, [25, 75])
            iqr = q3 - q1
            n_iqr = int(((y < q1 - 1.5 * iqr) | (y > q3 + 1.5 * iqr)).sum())
        else:
            n_iqr = 0
        if outliers:
            issues.append(Issue("WARNING", "ANOMALY", f"序列 {sid} 有 {len(outliers)} 期月變動異常（穩健 z > {RESEARCH_SETTINGS['anomaly_robust_z']}），僅供探索，不自動刪除。", sid, {"anomalies": outliers}))
        split_counts = {k: 0 for k in ("train", "validation", "test")}
        for p in s["period"]:
            split_counts[ds.split_label(p)] += 1
        series_rows.append({
            "series_id": sid, "n_periods": n, "start": period_label(s["period"].min(), freq) if n else None,
            "end": period_label(s["period"].max(), freq) if n else None, "missing_periods": len(missing_periods),
            "train_n": split_counts["train"], "validation_n": split_counts["validation"], "test_n": split_counts["test"],
            "effective_ml_rows_train": max(0, split_counts["train"] - m), "iqr_outliers": n_iqr,
            "anomalies": len(outliers), "mean_y": float(np.nanmean(y)) if n else None,
            "cv": float(np.nanstd(y) / np.nanmean(y)) if n and np.nanmean(y) else None,
        })
        if ds.meta.validation_start:
            if split_counts["train"] == 0:
                issues.append(Issue("ERROR", "NO_TRAIN", f"序列 {sid} 驗證期起點之前沒有訓練資料。", sid))
            if split_counts["validation"] < 6:
                issues.append(Issue("WARNING", "SHORT_VALIDATION", f"序列 {sid} 驗證期只有 {split_counts['validation']} 期，評估結果不穩定。", sid))
    if ds.meta.validation_start and ds.meta.test_start and pd.Timestamp(ds.meta.test_start) <= pd.Timestamp(ds.meta.validation_start):
        issues.append(Issue("ERROR", "BAD_SPLIT", "測試期起點必須晚於驗證期起點。"))
    if ds.meta.is_synthetic:
        issues.append(Issue("INFO", "SYNTHETIC", "SYNTHETIC：合成資料僅供工程測試。"))
    if ds.meta.test_status == "previously_used":
        issues.append(Issue("INFO", "TEST_PREVIOUSLY_USED", "測試期已在既有研究使用，非全新獨立測試。"))

    has_error = any(i.severity == "ERROR" for i in issues)
    applic = {} if has_error or df.empty else {sid: applicability_table(ds, sid) for sid in ds.series_ids()}
    any_model = any(any(r["applicable"] for r in rows) for rows in applic.values()) if applic else False
    trainable = (not has_error) and any_model
    reasons = [i.message for i in issues if i.severity == "ERROR"]
    if not has_error and not any_model:
        reasons.append("沒有任何模型符合資料條件。")
    return {
        "dataset": ds.meta.name, "sha256": ds.sha256(), "frequency": freq, "season_length": m,
        "n_rows": int(len(df)), "n_series": len(ds.series_ids()), "feature_cols": ds.feature_cols,
        "series": series_rows, "issues": [i.to_dict() for i in issues],
        "trainable": trainable, "blocking_reasons": reasons, "applicability": applic,
        "meta": ds.meta.to_dict(),
    }


def add_total_series(ds, total_id: str = "TOTAL"):
    """For non-overlapping additive component series, append a TOTAL series (per-period sum over
    periods where every component has a value) and mark the dataset additive (enables bottom-up).
    Returns (dataset or None, message)."""
    import dataclasses
    df = ds.df
    if total_id in set(df["series_id"]):
        return None, f"已有名為 {total_id} 的序列，無法自動建立總量序列。請改名或取消勾選。"
    n_series = df["series_id"].nunique()
    if n_series < 2:
        return None, "建立總量序列需要至少 2 個組成序列。"
    valid = df.dropna(subset=["y"])
    counts = valid.groupby("period")["series_id"].nunique()
    full = counts[counts == n_series].index
    tot = valid[valid["period"].isin(full)].groupby("period", as_index=False)["y"].sum()
    tot["series_id"] = total_id
    meta = dataclasses.replace(ds.meta, additive=True, dataset_id=(ds.meta.dataset_id or "upload") + "-additive",
                               notes=list(ds.meta.notes) + [f"{total_id} = 各組成序列同期加總（只含所有序列都有資料的期間）"])
    out = pd.concat([df, tot[["series_id", "period", "y"]]], ignore_index=True).sort_values(["series_id", "period"]).reset_index(drop=True)
    from .dataset import Dataset
    return Dataset(out, meta), f"已建立 {total_id} 序列（{len(tot)} 期，只含所有組成序列都有資料的期間）。"

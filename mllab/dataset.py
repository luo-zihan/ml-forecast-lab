"""Standard long-format dataset: series_id, period, y, optional numeric features."""
from __future__ import annotations

import hashlib
import io
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .config import PANDAS_FREQ, SEASON_LENGTH

CORE_COLS = ["series_id", "period", "y"]


def normalize_period(values, freq: str) -> pd.Series:
    s = pd.to_datetime(pd.Series(values), errors="coerce")
    if freq == "M":
        return s.dt.to_period("M").dt.to_timestamp()
    if freq == "W":
        return s.dt.to_period("W-SUN").dt.start_time.dt.normalize()
    if freq == "D":
        return s.dt.normalize()
    raise ValueError(f"不支援的資料週期：{freq}")


def period_label(ts, freq: str = "M") -> str:
    ts = pd.Timestamp(ts)
    return ts.strftime("%Y-%m") if freq == "M" else ts.strftime("%Y-%m-%d")


@dataclass
class DatasetMeta:
    name: str
    source: str = ""
    frequency: str = "M"
    currency: str = ""
    unit: str = "1"
    metric_definition: str = ""
    is_synthetic: bool = False
    validation_start: Optional[str] = None
    test_start: Optional[str] = None
    test_status: str = "fresh"          # fresh / previously_used / sealed
    feature_pub_lags: dict = field(default_factory=dict)
    known_in_advance: list = field(default_factory=list)
    additive: bool = False              # series are non-overlapping and additive (bottom-up allowed)
    allow_negative: bool = False
    notes: list = field(default_factory=list)
    dataset_id: str = ""

    @property
    def season_length(self) -> int:
        return SEASON_LENGTH[self.frequency]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Dataset:
    df: pd.DataFrame
    meta: DatasetMeta

    def __post_init__(self):
        missing = [c for c in CORE_COLS if c not in self.df.columns]
        if missing:
            raise ValueError(f"資料缺少必要欄位：{missing}")
        df = self.df.copy()
        df["series_id"] = df["series_id"].astype(str)
        df["period"] = pd.to_datetime(df["period"])
        df["y"] = pd.to_numeric(df["y"], errors="coerce").astype(float)
        self.df = df.sort_values(["series_id", "period"], kind="mergesort").reset_index(drop=True)

    @property
    def feature_cols(self) -> list[str]:
        return [c for c in self.df.columns if c not in CORE_COLS and not c.startswith("_")]

    @property
    def freq(self) -> str:
        return self.meta.frequency

    def series_ids(self) -> list[str]:
        return list(dict.fromkeys(self.df["series_id"]))

    def series(self, sid: str) -> pd.DataFrame:
        return self.df[self.df["series_id"] == sid].drop(columns=["series_id"]).reset_index(drop=True)

    def contiguous(self, sid: str) -> pd.DataFrame:
        """Series reindexed to a complete period range (gaps become NaN, never filled)."""
        s = self.series(sid).drop_duplicates("period", keep="first").set_index("period")
        if s.empty:
            return s.reset_index()
        full = pd.date_range(s.index.min(), s.index.max(), freq=PANDAS_FREQ[self.freq])
        return s.reindex(full).rename_axis("period").reset_index()

    def canonical_bytes(self) -> bytes:
        out = self.df.copy()
        out["period"] = out["period"].dt.strftime("%Y-%m-%d")
        buf = io.StringIO()
        out.to_csv(buf, index=False, float_format="%.10g", lineterminator="\n")
        return buf.getvalue().encode("utf-8")

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()

    def split_label(self, period) -> str:
        p = pd.Timestamp(period)
        if self.meta.test_start and p >= pd.Timestamp(self.meta.test_start):
            return "test"
        if self.meta.validation_start and p >= pd.Timestamp(self.meta.validation_start):
            return "validation"
        return "train"

    def with_df(self, df: pd.DataFrame) -> "Dataset":
        return Dataset(df=df, meta=self.meta)


def periods_between(a, b, freq: str) -> int:
    """Number of periods from a to b (b - a)."""
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    if freq == "M":
        return (b.year - a.year) * 12 + (b.month - a.month)
    if freq == "W":
        return int((b - a).days // 7)
    return int((b - a).days)


def shift_period(p, k: int, freq: str) -> pd.Timestamp:
    p = pd.Timestamp(p)
    if freq == "M":
        return p + pd.DateOffset(months=k)
    if freq == "W":
        return p + pd.Timedelta(weeks=k)
    return p + pd.Timedelta(days=k)


def season_position(periods, freq: str, m: int) -> np.ndarray:
    idx = pd.DatetimeIndex(periods)
    if freq == "M":
        return (idx.month.values - 1) % m
    if freq == "D":
        return idx.dayofweek.values % m
    return ((idx.isocalendar().week.values.astype(int) - 1) % m)

"""Feature engineering with point-in-time leakage checks (F04).

Offsets are counted in periods *before* the target period t. Offset 0 = the target
period itself (unknown at forecast time unless the feature is known in advance,
e.g. the calendar month).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .dataset import season_position

KINDS = {
    "lag": "滯後值 Lag",
    "rolling_mean": "移動平均 Rolling Mean",
    "rolling_std": "移動標準差 Rolling Std",
    "growth": "歷史成長率 Growth",
    "yoy_growth": "年度同期成長率 YoY Growth",
    "seasonal_lag": "年度同期值 Same Period Last Year",
    "month_sin": "季節正弦 Season sin",
    "month_cos": "季節餘弦 Season cos",
    "exog": "外部/營運指標 Exogenous",
}
Y_LEVEL_KINDS = {"lag", "rolling_mean", "rolling_std", "seasonal_lag"}


@dataclass
class FeatureDef:
    kind: str
    lag: int = 1                 # shift applied (periods before t)
    window: int = 1
    source: str = "y"            # 'y' or an exogenous column
    known_in_advance: bool = False

    @property
    def name(self) -> str:
        if self.kind == "lag":
            return f"{self.source}_lag{self.lag}"
        if self.kind in ("rolling_mean", "rolling_std"):
            return f"{self.source}_{self.kind}{self.window}_s{self.lag}"
        if self.kind == "growth":
            return f"{self.source}_growth_s{self.lag}"
        if self.kind == "yoy_growth":
            return f"{self.source}_yoy_s{self.lag}"
        if self.kind == "seasonal_lag":
            return f"{self.source}_same_period_last_year"
        if self.kind in ("month_sin", "month_cos"):
            return self.kind
        return f"{self.source}_lag{self.lag}"

    def offsets(self, m: int) -> tuple[int, int]:
        """(min_offset, max_offset) periods before t that this feature reads."""
        if self.kind in ("month_sin", "month_cos"):
            return (0, 0)
        if self.kind in ("lag", "exog"):
            return (self.lag, self.lag)
        if self.kind in ("rolling_mean", "rolling_std"):
            return (self.lag, self.lag + self.window - 1)
        if self.kind == "growth":
            return (self.lag, self.lag + 1)
        if self.kind == "yoy_growth":
            return (self.lag, self.lag + m)
        if self.kind == "seasonal_lag":
            return (m, m)
        raise ValueError(self.kind)


@dataclass
class FeatureSpec:
    features: list = field(default_factory=list)
    scale_mode: str = "relative"         # 'relative' (y-level features and target divided by y[t-1]) or 'none'
    pub_lags: dict = field(default_factory=dict)   # exog column -> minimum publication lag (>=1)

    def to_dict(self):
        return {"features": [asdict(f) for f in self.features], "scale_mode": self.scale_mode, "pub_lags": self.pub_lags}

    @classmethod
    def from_dict(cls, d):
        return cls([FeatureDef(**f) for f in d.get("features", [])], d.get("scale_mode", "relative"), d.get("pub_lags", {}))

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()

    def names(self) -> list[str]:
        return [f.name for f in self.features]

    def max_lookback(self, m: int) -> int:
        return max([f.offsets(m)[1] for f in self.features] + [1 if self.scale_mode == "relative" else 0])

    def validate(self, m: int) -> list[dict]:
        """Return leakage / validity findings. Any LEAKAGE blocks training."""
        out = []
        seen = set()
        for f in self.features:
            if f.kind not in KINDS:
                out.append({"feature": f.name, "status": "INVALID", "message": f"未知特徵類型 {f.kind}"})
                continue
            if f.name in seen:
                out.append({"feature": f.name, "status": "INVALID", "message": "特徵重複"})
            seen.add(f.name)
            lo, hi = f.offsets(m)
            required = 1
            if f.source != "y":
                required = max(1, int(self.pub_lags.get(f.source, 1)))
            if f.kind in ("month_sin", "month_cos"):
                out.append({"feature": f.name, "status": "OK", "message": "日曆資訊於預測時已知（known in advance）"})
                continue
            if f.window < 1:
                out.append({"feature": f.name, "status": "INVALID", "message": "視窗長度必須 ≥ 1"})
            if lo < required and not f.known_in_advance:
                out.append({"feature": f.name, "status": "LEAKAGE",
                            "message": f"使用了 t−{lo} 期資料，但預測時最多只能取得 t−{required} 期以前（{'目標本身' if f.source=='y' else '發布落後'}）。已阻擋。"})
            elif lo < required and f.known_in_advance:
                out.append({"feature": f.name, "status": "WARNING_ASSUMED_KNOWN",
                            "message": "使用者宣告此特徵於預測時已知；若為實際營運結果則構成資料洩漏。"})
            else:
                out.append({"feature": f.name, "status": "OK", "message": f"使用 t−{hi} 至 t−{lo} 期資料"})
        return out

    def has_leakage(self, m: int) -> bool:
        return any(r["status"] in ("LEAKAGE", "INVALID") for r in self.validate(m))


def default_spec(n_obs: int, m: int, exog: Optional[list] = None, pub_lags: Optional[dict] = None) -> FeatureSpec:
    feats = [FeatureDef("lag", 1), FeatureDef("lag", 2), FeatureDef("lag", 3)]
    if n_obs >= 2 * m + 12:
        feats.append(FeatureDef("lag", m))
        feats.append(FeatureDef("yoy_growth", 1))
    feats += [FeatureDef("rolling_mean", 1, 3), FeatureDef("rolling_std", 1, 3), FeatureDef("growth", 1),
              FeatureDef("month_sin"), FeatureDef("month_cos")]
    pub = dict(pub_lags or {})
    for c in exog or []:
        lag = max(1, int(pub.get(c, 1)))
        feats.append(FeatureDef("exog", lag, 1, c))
        pub[c] = lag
    return FeatureSpec(feats, "relative", pub)


def build_features(frame: pd.DataFrame, spec: FeatureSpec, freq: str, m: int) -> pd.DataFrame:
    """frame: contiguous rows with columns period, y (target rows may be NaN), exog columns.
    Returns X (same index). Uses only shift(k>=offset) so row t never reads row t
    unless the feature is calendar / declared known-in-advance."""
    X = pd.DataFrame(index=frame.index)
    for f in spec.features:
        src = frame[f.source] if f.source in frame.columns else pd.Series(np.nan, index=frame.index)
        if f.kind in ("lag", "exog"):
            v = src.shift(f.lag)
        elif f.kind == "rolling_mean":
            v = src.shift(f.lag).rolling(f.window, min_periods=f.window).mean()
        elif f.kind == "rolling_std":
            v = src.shift(f.lag).rolling(f.window, min_periods=f.window).std(ddof=0)
        elif f.kind == "growth":
            v = src.shift(f.lag) / src.shift(f.lag + 1) - 1
        elif f.kind == "yoy_growth":
            v = src.shift(f.lag) / src.shift(f.lag + m) - 1
        elif f.kind == "seasonal_lag":
            v = src.shift(m)
        elif f.kind in ("month_sin", "month_cos"):
            pos = season_position(frame["period"], freq, m)
            ang = 2 * np.pi * pos / m
            v = pd.Series(np.sin(ang) if f.kind == "month_sin" else np.cos(ang), index=frame.index)
        else:
            raise ValueError(f.kind)
        X[f.name] = v.replace([np.inf, -np.inf], np.nan)
    if spec.scale_mode == "relative":
        anchor = frame["y"].shift(1)
        for f in spec.features:
            if f.kind in Y_LEVEL_KINDS and f.source == "y":
                X[f.name] = X[f.name] / anchor
        X = X.replace([np.inf, -np.inf], np.nan)
        # lag1 / lag1 == 1 is constant; drop it to keep matrices well-conditioned
        if "y_lag1" in X.columns:
            X = X.drop(columns=["y_lag1"])
    return X


def target_transform(frame: pd.DataFrame, spec: FeatureSpec) -> pd.Series:
    if spec.scale_mode == "relative":
        return frame["y"] / frame["y"].shift(1) - 1
    return frame["y"]


def inverse_target(pred: np.ndarray, anchor: np.ndarray, spec: FeatureSpec) -> np.ndarray:
    if spec.scale_mode == "relative":
        return anchor * (1 + pred)
    return pred


def alignment_table(spec: FeatureSpec, target_label: str, m: int) -> pd.DataFrame:
    rows = []
    for f, v in zip(spec.features, spec.validate(m)):
        lo, hi = f.offsets(m)
        rows.append({"特徵 X": f.name, "類型": KINDS.get(f.kind, f.kind), "來源": f.source,
                     "使用期間": f"t−{hi} … t−{lo}" if hi != lo else f"t−{lo}",
                     "目標 Y": target_label, "狀態": v["status"], "說明": v["message"]})
    return pd.DataFrame(rows)


def leakage_probe(frame: pd.DataFrame, spec: FeatureSpec, freq: str, m: int, t_index: int, seed: int = 0) -> bool:
    """Empirical check: perturbing y and exog at rows >= t_index must not change features at t_index.
    Returns True when the row is leakage-free."""
    base = build_features(frame, spec, freq, m).iloc[t_index]
    rng = np.random.default_rng(seed)
    pert = frame.copy()
    cols = ["y"] + [c for c in frame.columns if c not in ("period", "y")]
    for c in cols:
        if pd.api.types.is_numeric_dtype(pert[c]):
            mask = pert.index >= t_index
            pert.loc[mask, c] = pert.loc[mask, c] * (1 + rng.uniform(0.5, 2.0, mask.sum())) + 1
    after = build_features(pert, spec, freq, m).iloc[t_index]
    known = {f.name for f in spec.features if f.known_in_advance or f.kind in ("month_sin", "month_cos")}
    for col in base.index:
        if col in known:
            continue
        a, b = base[col], after[col]
        if not ((pd.isna(a) and pd.isna(b)) or np.isclose(a, b, rtol=0, atol=0)):
            return False
    return True

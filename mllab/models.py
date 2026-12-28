"""Model registry, applicability rules, fit/predict and honest diagnostics (F05).

Every forecaster exposes fit(hist, ctx) and predict(hist, h, ctx) -> np.ndarray(h).
`hist` is a contiguous frame (period, y, features) containing ONLY data available
before the first forecast period. No model ever receives the target row.
"""
from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

from .config import RESEARCH_SETTINGS
from .dataset import periods_between, season_position, shift_period
from .features import FeatureSpec, build_features, default_spec, inverse_target, target_transform


class NotApplicable(Exception):
    """Raised when data are insufficient or the model does not fit the data contract."""


@dataclass
class FitContext:
    freq: str = "M"
    m: int = 12
    series_id: str = ""
    feature_spec: Optional[FeatureSpec] = None
    panel: Optional[dict] = None          # sid -> contiguous hist frame (already truncated)
    strategy: str = "recursive"           # recursive / direct (ML only)
    seed: int = RESEARCH_SETTINGS["seed"]


@dataclass
class ModelSpec:
    key: str
    name_zh: str
    name_en: str
    family: str                       # baseline / statistical / ml / advanced
    rank: int                         # complexity order for tie-break (lower = simpler)
    defaults: dict
    space: dict                       # tuning space: name -> ("int"/"float"/"cat", low, high | choices, log)
    explain: str
    factory: Callable = None


def _clip(path: np.ndarray) -> tuple[np.ndarray, int]:
    path = np.asarray(path, float)
    if not np.all(np.isfinite(path)):
        raise NotApplicable("模型產生非有限預測值（NaN/Inf），不靜默補值。")
    neg = int((path < 0).sum())
    return np.maximum(path, 0.0), neg


def _y(hist: pd.DataFrame) -> np.ndarray:
    return hist["y"].to_numpy(float)


def _need(hist: pd.DataFrame, n: int, what: str):
    y = _y(hist)
    if len(y) < n:
        raise NotApplicable(f"{what}需要至少 {n} 期歷史，目前只有 {len(y)} 期。")
    if np.isnan(y[-n:]).any():
        raise NotApplicable(f"{what}所需的最近 {n} 期中有缺漏期間，不補值。")


class Forecaster:
    key = "base"

    def __init__(self, **params):
        self.params = params
        self.diag: dict = {"loss_curve": None, "converged": None, "feature_importance": None,
                           "coefficients": None, "warnings": [], "n_train": 0, "complexity": None}
        self.fit_seconds = 0.0
        self._fit_end = None
        self._fit_start = None

    def fit(self, hist, ctx):
        self._fit_end = hist["period"].iloc[-1]
        self._fit_start = hist["period"].iloc[0]
        self.diag["n_train"] = int(hist["y"].notna().sum())
        return self

    def predict(self, hist, h, ctx) -> np.ndarray:
        raise NotImplementedError

    def in_sample(self, hist, ctx) -> Optional[np.ndarray]:
        """One-step fitted values aligned with hist (NaN where unavailable)."""
        return None


# ---------------------------------------------------------------- baselines
class LastValue(Forecaster):
    key = "last_value"

    def fit(self, hist, ctx):
        super().fit(hist, ctx)
        _need(hist, 1, "上期值")
        self.diag["complexity"] = 0
        return self

    def predict(self, hist, h, ctx):
        _need(hist, 1, "上期值")
        return np.repeat(_y(hist)[-1], h)

    def in_sample(self, hist, ctx):
        return hist["y"].shift(1).to_numpy(float)


class MovingAverage(Forecaster):
    key = "moving_average"

    def fit(self, hist, ctx):
        super().fit(hist, ctx)
        _need(hist, int(self.params.get("k", 3)), "移動平均")
        self.diag["complexity"] = 0
        return self

    def predict(self, hist, h, ctx):
        k = int(self.params.get("k", 3))
        _need(hist, k, "移動平均")
        y = list(_y(hist))
        out = []
        for _ in range(h):              # recursive: later steps average earlier forecasts
            v = float(np.mean(y[-k:]))
            out.append(v)
            y.append(v)
        return np.array(out)

    def in_sample(self, hist, ctx):
        k = int(self.params.get("k", 3))
        return hist["y"].shift(1).rolling(k, min_periods=k).mean().to_numpy(float)


class SeasonalNaive(Forecaster):
    key = "seasonal_naive"

    def fit(self, hist, ctx):
        super().fit(hist, ctx)
        _need(hist, ctx.m, "季節性單純法")
        self.diag["complexity"] = 0
        return self

    def predict(self, hist, h, ctx):
        m = ctx.m
        _need(hist, m, "季節性單純法")
        y = _y(hist)
        return np.array([y[len(y) - m + (i % m)] for i in range(h)])

    def in_sample(self, hist, ctx):
        return hist["y"].shift(ctx.m).to_numpy(float)


# ---------------------------------------------------------------- OLS statistical
def _lstsq(X, y):
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef


class LinearTrend(Forecaster):
    """Y = a + b*t (OLS on time index), extrapolated."""
    key = "linear_trend"

    def fit(self, hist, ctx):
        super().fit(hist, ctx)
        ok = hist["y"].notna().to_numpy()
        if ok.sum() < 3:
            raise NotApplicable(f"線性趨勢需要至少 3 個觀測值，目前 {int(ok.sum())}。")
        t = np.arange(len(hist), dtype=float)[ok]
        X = np.column_stack([np.ones_like(t), t])
        self.coef = _lstsq(X, _y(hist)[ok])
        self.diag["coefficients"] = {"intercept": float(self.coef[0]), "slope_per_period": float(self.coef[1])}
        self.diag["complexity"] = 2
        return self

    def _idx(self, period, ctx):
        return periods_between(self._fit_start, period, ctx.freq)

    def predict(self, hist, h, ctx):
        last = hist["period"].iloc[-1]
        idx = np.array([self._idx(shift_period(last, i + 1, ctx.freq), ctx) for i in range(h)], float)
        return self.coef[0] + self.coef[1] * idx

    def in_sample(self, hist, ctx):
        t = np.arange(len(hist), dtype=float)
        return self.coef[0] + self.coef[1] * t


class SeasonalLogTrend(Forecaster):
    """log(Y) = a + b*t + season dummies (first season = baseline); exp() back (TW01 B3)."""
    key = "seasonal_log_trend"

    def _X(self, periods, ctx):
        t = np.array([periods_between(self._fit_start, p, ctx.freq) for p in periods], float)
        pos = season_position(periods, ctx.freq, ctx.m)
        D = np.zeros((len(t), ctx.m - 1))
        for i, s in enumerate(pos):
            if s > 0:
                D[i, s - 1] = 1.0
        return np.column_stack([np.ones_like(t), t, D])

    def fit(self, hist, ctx):
        super().fit(hist, ctx)
        y = _y(hist)
        ok = np.isfinite(y)
        if ok.sum() < 2 * ctx.m:
            raise NotApplicable(f"log 趨勢＋季節模型需要至少 {2*ctx.m} 期（兩個完整季節），目前 {int(ok.sum())}。")
        if np.any(y[ok] <= 0):
            raise NotApplicable("log 轉換需要目標值全部為正數。")
        X = self._X(hist["period"], ctx)[ok]
        self.coef = _lstsq(X, np.log(y[ok]))
        self.diag["coefficients"] = {"intercept": float(self.coef[0]), "trend_log_per_period": float(self.coef[1]),
                                     **{f"season_{i+2}": float(c) for i, c in enumerate(self.coef[2:])}}
        self.diag["complexity"] = int(len(self.coef))
        return self

    def predict(self, hist, h, ctx):
        last = hist["period"].iloc[-1]
        periods = [shift_period(last, i + 1, ctx.freq) for i in range(h)]
        return np.exp(self._X(periods, ctx) @ self.coef)

    def in_sample(self, hist, ctx):
        return np.exp(self._X(hist["period"], ctx) @ self.coef)


# ---------------------------------------------------------------- statsmodels
def _converged(res) -> Optional[bool]:
    r = getattr(res, "mle_retvals", None)
    if r is None:
        return None
    if isinstance(r, dict):
        if "converged" in r:
            return bool(r["converged"])
        if "success" in r:
            return bool(r["success"])
    for attr in ("success", "converged"):
        if hasattr(r, attr):
            return bool(getattr(r, attr))
    return None


class _SMBase(Forecaster):
    def _check_fixed(self, hist):
        if self._fit_end is not None and hist["period"].iloc[-1] != self._fit_end:
            raise NotApplicable("此 statsmodels 模型不支援「固定參數、不重新訓練」模式。")

    def _clean(self, hist, need, what):
        y = _y(hist)
        if len(y) < need:
            raise NotApplicable(f"{what}需要至少 {need} 期歷史，目前 {len(y)} 期。")
        if np.isnan(y).any():
            raise NotApplicable(f"{what}不接受缺漏期間（資料有缺口）。")
        return y


class SES(_SMBase):
    key = "ses"

    def fit(self, hist, ctx):
        super().fit(hist, ctx)
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        y = self._clean(hist, 6, "指數平滑")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            self.res = ExponentialSmoothing(y, trend=None, seasonal=None, initialization_method="estimated").fit()
        self.diag["warnings"] = sorted({str(x.message)[:160] for x in w})
        self.diag["converged"] = _converged(self.res)
        self.diag["coefficients"] = {"smoothing_level(alpha)": float(self.res.params["smoothing_level"])}
        self.diag["complexity"] = 2
        return self

    def predict(self, hist, h, ctx):
        self._check_fixed(hist)
        return np.asarray(self.res.forecast(h), float)

    def in_sample(self, hist, ctx):
        return np.asarray(self.res.fittedvalues, float)


class HoltWinters(_SMBase):
    key = "holt_winters"

    def fit(self, hist, ctx):
        super().fit(hist, ctx)
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        y = self._clean(hist, 2 * ctx.m + 2, "Holt-Winters")
        seasonal = self.params.get("seasonal", "mul")
        if seasonal == "mul" and np.any(y <= 0):
            raise NotApplicable("乘法季節需要目標值全部為正數。")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            self.res = ExponentialSmoothing(y, trend=self.params.get("trend", "add"), seasonal=seasonal,
                                            seasonal_periods=ctx.m, damped_trend=bool(self.params.get("damped", False)),
                                            initialization_method="estimated").fit()
        self.diag["warnings"] = sorted({str(x.message)[:160] for x in w})
        self.diag["converged"] = _converged(self.res)
        p = self.res.params
        self.diag["coefficients"] = {k: float(p[k]) for k in ("smoothing_level", "smoothing_trend", "smoothing_seasonal", "damping_trend")
                                     if k in p and p[k] is not None and np.isfinite(p[k])}
        self.diag["complexity"] = 3 + ctx.m
        return self

    def predict(self, hist, h, ctx):
        self._check_fixed(hist)
        return np.asarray(self.res.forecast(h), float)

    def in_sample(self, hist, ctx):
        return np.asarray(self.res.fittedvalues, float)


class SARIMA(_SMBase):
    key = "sarima"

    def fit(self, hist, ctx):
        super().fit(hist, ctx)
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        y = self._clean(hist, 3 * ctx.m, "SARIMA")
        self.log = bool(self.params.get("log", True))
        if self.log and np.any(y <= 0):
            raise NotApplicable("log 轉換需要目標值全部為正數。")
        z = np.log(y) if self.log else y
        order = (int(self.params.get("p", 1)), int(self.params.get("d", 1)), int(self.params.get("q", 0)))
        sorder = (int(self.params.get("P", 0)), int(self.params.get("D", 1)), int(self.params.get("Q", 1)), ctx.m)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            self.res = SARIMAX(z, order=order, seasonal_order=sorder, enforce_stationarity=False,
                               enforce_invertibility=False).fit(disp=False, maxiter=200)
        self.diag["warnings"] = sorted({str(x.message)[:160] for x in w})
        self.diag["converged"] = _converged(self.res)
        self.diag["coefficients"] = {str(k): float(v) for k, v in zip(self.res.model.param_names, self.res.params)}
        self.diag["complexity"] = int(len(self.res.params))
        self.diag["aic"] = float(self.res.aic)
        return self

    def predict(self, hist, h, ctx):
        self._check_fixed(hist)
        f = np.asarray(self.res.forecast(h), float)
        return np.exp(f) if self.log else f

    def in_sample(self, hist, ctx):
        f = np.asarray(self.res.fittedvalues, float)
        out = np.exp(f) if self.log else f
        out[: ctx.m + 1] = np.nan            # differencing burn-in is not a real fit
        return out


# ---------------------------------------------------------------- ML on lag features
def _sk_model(key, params, seed):
    from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import ElasticNet, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    base = key.replace("global_", "")
    if base == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=float(params.get("alpha", 1.0))))
    if base == "elastic_net":
        return make_pipeline(StandardScaler(), ElasticNet(alpha=float(params.get("alpha", 0.01)),
                                                          l1_ratio=float(params.get("l1_ratio", 0.5)), max_iter=20000, random_state=seed))
    if base == "random_forest":
        return RandomForestRegressor(n_estimators=int(params.get("n_estimators", 200)), max_depth=params.get("max_depth", 4) or None,
                                     min_samples_leaf=int(params.get("min_samples_leaf", 2)), random_state=seed, n_jobs=1)
    if base == "hist_gb":
        return HistGradientBoostingRegressor(max_iter=int(params.get("max_iter", 100)), learning_rate=float(params.get("learning_rate", 0.05)),
                                             max_depth=params.get("max_depth", 3) or None, min_samples_leaf=int(params.get("min_samples_leaf", 5)),
                                             early_stopping=False, random_state=seed)
    if base == "gbr":
        return GradientBoostingRegressor(n_estimators=int(params.get("n_estimators", 100)), learning_rate=float(params.get("learning_rate", 0.05)),
                                         max_depth=int(params.get("max_depth", 2)), subsample=1.0, random_state=seed)
    raise ValueError(key)


def _min_rows(key):
    base = key.replace("global_", "")
    return RESEARCH_SETTINGS["ml_min_rows_linear"] if base in ("ridge", "elastic_net") else RESEARCH_SETTINGS["ml_min_rows_tree"]


def _pairs(frame, spec, ctx, h=1):
    """Training pairs: X at row t (data <= t-1), target at row t+h-1 relative to y[t-1]."""
    X = build_features(frame, spec, ctx.freq, ctx.m)
    if spec.scale_mode == "relative":
        anchor = frame["y"].shift(1)
        target = frame["y"].shift(-(h - 1)) / anchor - 1
    else:
        target = frame["y"].shift(-(h - 1))
    ok = X.notna().all(axis=1) & target.notna() & np.isfinite(target)
    return X[ok], target[ok]


class MLForecaster(Forecaster):
    def _spec(self, hist, ctx):
        spec = ctx.feature_spec or default_spec(int(hist["y"].notna().sum()), ctx.m)
        if spec.has_leakage(ctx.m):
            raise NotApplicable("特徵設定含資料洩漏（LEAKAGE），已阻擋訓練。")
        return spec

    def _train_frames(self, hist, ctx):
        return [hist]

    def fit(self, hist, ctx):
        super().fit(hist, ctx)
        self.spec = self._spec(hist, ctx)
        H = 1 if ctx.strategy != "direct" else int(self.params.get("_horizon", 1))
        self.models = {}
        frames = self._train_frames(hist, ctx)
        for k in range(1, H + 1):
            parts = [_pairs(f, self.spec, ctx, k) for f in frames]
            X = pd.concat([p[0] for p in parts]) if parts else pd.DataFrame()
            yt = pd.concat([p[1] for p in parts]) if parts else pd.Series(dtype=float)
            need = _min_rows(self.key) * (2 if self.key.startswith("global_") else 1)
            if len(X) < need:
                raise NotApplicable(f"有效訓練樣本 {len(X)} 列，少於 {self.key} 所需 {need} 列（扣除滯後與缺漏後）。")
            mdl = _sk_model(self.key, self.params, ctx.seed)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                mdl.fit(X.to_numpy(float), yt.to_numpy(float))
            self.diag["warnings"] = sorted(set(self.diag["warnings"]) | {str(x.message)[:160] for x in w})
            self.models[k] = mdl
            if k == 1:
                self.cols = list(X.columns)
                self.diag["n_train"] = int(len(X))
                self._diagnose(mdl, X, yt)
        return self

    def _diagnose(self, mdl, X, yt):
        est = mdl.steps[-1][1] if hasattr(mdl, "steps") else mdl
        if hasattr(est, "feature_importances_"):
            self.diag["feature_importance"] = dict(zip(self.cols, map(float, est.feature_importances_)))
        elif hasattr(est, "coef_"):
            self.diag["feature_importance"] = dict(zip(self.cols, map(lambda c: float(abs(c)), est.coef_)))
            self.diag["coefficients"] = {"(standardized) " + c: float(v) for c, v in zip(self.cols, est.coef_)}
        # Loss curve ONLY when the estimator really records it (GBR.train_score_).
        ts = getattr(est, "train_score_", None)
        if ts is not None and len(ts) > 0:
            self.diag["loss_curve"] = {"label": "訓練集損失（squared error，轉換後目標；sklearn train_score_）", "values": [float(v) for v in ts]}
        n_iter, max_iter = getattr(est, "n_iter_", None), getattr(est, "max_iter", None)
        if n_iter is not None and max_iter is not None and not hasattr(est, "estimators_") and hasattr(est, "coef_"):
            # iterative linear solver (e.g. ElasticNet coordinate descent): converged if it stopped before max_iter
            self.diag["converged"] = bool(int(np.max(n_iter)) < int(max_iter))
        n_feat = len(self.cols)
        if hasattr(est, "estimators_") and hasattr(est, "n_estimators"):
            self.diag["complexity"] = int(est.n_estimators) * int(getattr(est, "max_depth", 0) or 8)
        elif getattr(est, "n_iter_", None) is not None and not hasattr(est, "coef_"):
            self.diag["complexity"] = int(np.max(est.n_iter_)) * int(getattr(est, "max_depth", 0) or 8)
        else:
            self.diag["complexity"] = n_feat + 1

    def predict(self, hist, h, ctx):
        if ctx.strategy == "direct" and h > 1:
            if max(self.models) < h:
                raise NotApplicable("Direct 策略需以相同 horizon 訓練。")
            ext = self._extend(hist, ctx, 1)
            X = build_features(ext, self.spec, ctx.freq, ctx.m)[self.cols].iloc[[-1]]
            if X.isna().any(axis=1).iloc[0]:
                raise NotApplicable("預測期所需特徵不可用（例如外部特徵尚未發布）。")
            anchor = float(hist["y"].iloc[-1])
            return np.array([float(inverse_target(self.models[k].predict(X.to_numpy(float)), np.array([anchor]), self.spec)[0]) for k in range(1, h + 1)])
        frame = hist.copy()
        out = []
        for _ in range(h):
            frame = self._extend(frame, ctx, 1)
            X = build_features(frame, self.spec, ctx.freq, ctx.m)[self.cols].iloc[[-1]]
            if X.isna().any(axis=1).iloc[0]:
                raise NotApplicable("預測期所需特徵不可用（外部特徵未發布或滯後不足以遞迴預測）。")
            anchor = float(frame["y"].iloc[-2])
            if not np.isfinite(anchor):
                raise NotApplicable("前一期目標值缺漏，無法計算相對尺度特徵。")
            p = float(inverse_target(self.models[1].predict(X.to_numpy(float)), np.array([anchor]), self.spec)[0])
            out.append(p)
            frame.loc[frame.index[-1], "y"] = p
        return np.array(out)

    @staticmethod
    def _extend(frame, ctx, k):
        rows = []
        last = frame["period"].iloc[-1]
        for i in range(k):
            rows.append({"period": shift_period(last, i + 1, ctx.freq)})
        return pd.concat([frame, pd.DataFrame(rows)], ignore_index=True)

    def in_sample(self, hist, ctx):
        X = build_features(hist, self.spec, ctx.freq, ctx.m)[self.cols]
        ok = X.notna().all(axis=1)
        out = np.full(len(hist), np.nan)
        if ok.any():
            pred = self.models[1].predict(X[ok].to_numpy(float))
            anchor = hist["y"].shift(1)[ok].to_numpy(float)
            out[ok.to_numpy()] = inverse_target(pred, anchor, self.spec)
        return out


class GlobalML(MLForecaster):
    """Pooled model across all series (scale-free relative features), predicting each series."""

    def _train_frames(self, hist, ctx):
        if not ctx.panel or len(ctx.panel) < 2:
            raise NotApplicable("Global 模型需要同一資料集中至少 2 個序列。")
        return list(ctx.panel.values())



class BottomUp(Forecaster):
    """Bottom-up: target (total) series = sum of the other (component) series in an additive
    dataset; each component is forecast with a base method and the forecasts are summed."""
    key = "bottom_up"

    def _components(self, ctx):
        comps = {k: v for k, v in (ctx.panel or {}).items() if k != ctx.series_id}
        if len(comps) < 2:
            raise NotApplicable("由下而上需要至少 2 個組成序列。")
        return comps

    def fit(self, hist, ctx):
        super().fit(hist, ctx)
        comps = self._components(ctx)
        tot = hist.set_index("period")["y"]
        summed = sum(f.set_index("period")["y"] for f in comps.values())
        both = pd.concat([tot, summed], axis=1, keys=["t", "s"]).dropna()
        if both.empty or not np.all((both["t"] - both["s"]).abs() <= 1e-6 * both["t"].abs().clip(lower=1)):
            raise NotApplicable("組成序列加總不等於目標序列（不可加總或口徑不一致），拒絕由下而上。")
        base = self.params.get("base", "seasonal_naive")
        bp = {"k": int(self.params.get("k", 3))} if base == "moving_average" else {}
        self.parts = {}
        for sid, f in comps.items():
            if len(f) < min_history(base, bp, ctx.m):
                raise NotApplicable(f"組成序列 {sid} 歷史不足以使用 {base}。")
            self.parts[sid] = make(base, bp).fit(f.reset_index(drop=True), ctx)
        self.diag["complexity"] = sum((m.diag.get("complexity") or 0) for m in self.parts.values())
        self.diag["components"] = list(self.parts)
        return self

    def predict(self, hist, h, ctx):
        comps = self._components(ctx)
        paths = {sid: self.parts[sid].predict(comps[sid].reset_index(drop=True), h, ctx) for sid in self.parts}
        self.last_components = {k: v.tolist() for k, v in paths.items()}
        return np.sum(list(paths.values()), axis=0)

class Decomposition(Forecaster):
    """Revenue = count × average value; each driver forecast with a base method (DRV01 style)."""
    key = "decomposition"

    def fit(self, hist, ctx):
        super().fit(hist, ctx)
        cc, ac = self.params.get("count_col"), self.params.get("avg_col")
        if not cc or not ac or cc not in hist.columns or ac not in hist.columns:
            raise NotApplicable("營收分解需要交易數欄位與平均交易金額欄位（count_col / avg_col）。")
        prod = hist[cc] * hist[ac]
        rel = (prod - hist["y"]).abs() / hist["y"].abs()
        if not np.all(rel.dropna() < 1e-6) or rel.isna().all():
            raise NotApplicable("交易數 × 平均交易金額 不等於目標值，口徑不一致，拒絕分解。")
        base = self.params.get("base", "linear_trend")
        bp = {"k": int(self.params.get("k", 3))} if base == "moving_average" else {}
        win = self.params.get("window")
        self.parts = {}
        for col in (cc, ac):
            f = hist[["period", col]].rename(columns={col: "y"})
            if win:
                f = f.tail(int(win)).reset_index(drop=True)
            self.parts[col] = make(base, bp).fit(f, ctx)
        self.diag["complexity"] = 2 * (self.parts[cc].diag.get("complexity") or 0)
        self.diag["coefficients"] = {f"{c}:{k}": v for c, mdl in self.parts.items() for k, v in (mdl.diag.get("coefficients") or {}).items()}
        return self

    def predict(self, hist, h, ctx):
        cc, ac = self.params["count_col"], self.params["avg_col"]
        win = self.params.get("window")
        paths = {}
        for col in (cc, ac):
            f = hist[["period", col]].rename(columns={col: "y"})
            if win:
                f = f.tail(int(win)).reset_index(drop=True)
            paths[col] = self.parts[col].predict(f, h, ctx)
        self.last_components = {k: v.tolist() for k, v in paths.items()}
        return paths[cc] * paths[ac]


# ---------------------------------------------------------------- registry
def _ml_space(key):
    base = key.replace("global_", "")
    return {
        "ridge": {"alpha": ("float", 1e-3, 100.0, True)},
        "elastic_net": {"alpha": ("float", 1e-4, 1.0, True), "l1_ratio": ("float", 0.05, 0.95, False)},
        "random_forest": {"n_estimators": ("int", 50, 400, False), "max_depth": ("int", 2, 8, False), "min_samples_leaf": ("int", 1, 8, False)},
        "hist_gb": {"max_iter": ("int", 30, 300, False), "learning_rate": ("float", 0.01, 0.3, True), "max_depth": ("int", 2, 6, False), "min_samples_leaf": ("int", 3, 15, False)},
        "gbr": {"n_estimators": ("int", 30, 300, False), "learning_rate": ("float", 0.01, 0.3, True), "max_depth": ("int", 1, 4, False)},
    }[base]


SPECS: dict[str, ModelSpec] = {}


def _reg(spec: ModelSpec):
    SPECS[spec.key] = spec


_reg(ModelSpec("last_value", "上期值", "Last Value", "baseline", 0, {}, {}, "直接以最近一期實際值作為下一期預測；最簡單、必備的比較基準。", LastValue))
_reg(ModelSpec("moving_average", "移動平均", "Moving Average", "baseline", 1, {"k": 3}, {"k": ("int", 2, 12, False)}, "以最近 k 期平均作預測；平滑短期波動。", MovingAverage))
_reg(ModelSpec("seasonal_naive", "季節性單純法", "Seasonal Naive", "baseline", 2, {}, {}, "以去年同期（m 期前）實際值作預測；需至少一個完整季節。", SeasonalNaive))
_reg(ModelSpec("linear_trend", "線性趨勢 OLS", "Linear Trend (OLS)", "statistical", 10, {}, {}, "用普通最小平方法擬合「營收 = a + b × 時間」並外推。", LinearTrend))
_reg(ModelSpec("seasonal_log_trend", "log 趨勢＋季節 OLS", "Log-linear Trend + Seasonal Dummies", "statistical", 11, {}, {}, "log(營收) 對時間序號與季節虛擬變數回歸（TW01 B3），可捕捉成長與固定季節型態。", SeasonalLogTrend))
_reg(ModelSpec("ses", "簡單指數平滑", "Simple Exponential Smoothing", "statistical", 12, {}, {}, "越近期資料權重越大的加權平均；不含趨勢與季節。", SES))
_reg(ModelSpec("holt_winters", "Holt-Winters", "Holt-Winters Exponential Smoothing", "statistical", 13, {"trend": "add", "seasonal": "mul", "damped": False},
               {"seasonal": ("cat", ["add", "mul"]), "damped": ("cat", [False, True])}, "同時估計水準、趨勢與季節的指數平滑；需至少兩個完整季節。", HoltWinters))
_reg(ModelSpec("sarima", "SARIMA", "Seasonal ARIMA", "statistical", 14, {"p": 1, "d": 1, "q": 0, "P": 0, "D": 1, "Q": 1, "log": True},
               {"p": ("int", 0, 2, False), "q": ("int", 0, 2, False), "P": ("int", 0, 1, False), "Q": ("int", 0, 1, False)},
               "以差分與自我回歸/移動平均描述序列相關結構；參數多、需較長歷史（≥3 個季節）。", SARIMA))
for _k, _zh, _en, _rank, _d, _ex in [
    ("ridge", "Ridge 回歸", "Ridge Regression", 20, {"alpha": 1.0}, "以 L2 正則化線性回歸學習「滯後特徵 → 下期成長率」。"),
    ("elastic_net", "Elastic Net", "Elastic Net", 21, {"alpha": 0.01, "l1_ratio": 0.5}, "結合 L1/L2 正則化，可把不重要特徵係數壓到 0。"),
    ("random_forest", "隨機森林", "Random Forest", 22, {"n_estimators": 200, "max_depth": 4, "min_samples_leaf": 2}, "多棵決策樹平均，可捕捉非線性；小樣本易過度擬合。"),
    ("hist_gb", "直方圖梯度提升", "Histogram Gradient Boosting", 23, {"max_iter": 100, "learning_rate": 0.05, "max_depth": 3, "min_samples_leaf": 5}, "逐步修正殘差的樹模型；未啟用 early stopping 時不提供 loss curve。"),
    ("gbr", "梯度提升樹", "Gradient Boosting Regressor", 24, {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 2}, "逐棵樹修正前一輪殘差；sklearn 實際記錄每輪訓練損失（loss curve）。"),
]:
    _cls = type(f"ML_{_k}", (MLForecaster,), {"key": _k, "__module__": __name__})
    globals()[_cls.__name__] = _cls            # module-level name so fitted models can be pickled
    _reg(ModelSpec(_k, _zh, _en, "ml", _rank, _d, _ml_space(_k), _ex, _cls))
def _gcls(k):
    c = type(f"G_{k}", (GlobalML,), {"key": k, "__module__": __name__})
    globals()[c.__name__] = c
    return c


for _k, _zh, _rank, _d in [("global_ridge", "Global Ridge", 30, {"alpha": 1.0}), ("global_gbr", "Global 梯度提升樹", 31, {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 2})]:
    _reg(ModelSpec(_k, _zh, _zh.replace("Global ", "Global "), "advanced", _rank, _d, _ml_space(_k),
                   "Global Forecasting：同一資料集多個序列以尺度無關特徵共同訓練一個模型，再分別預測各序列；Local 則各序列單獨訓練。", _gcls(_k)))
_reg(ModelSpec("decomposition", "營收驅動分解", "Revenue Driver Decomposition", "advanced", 32, {"base": "linear_trend", "count_col": None, "avg_col": None, "window": 7}, {},
               "營收 = 交易數 × 平均交易金額；分別預測兩個驅動因子後相乘（DRV01）。", Decomposition))
_reg(ModelSpec("bottom_up", "由下而上加總", "Bottom-up Forecasting", "advanced", 33, {"base": "seasonal_naive"}, {},
               "先對各組成序列（例如商品類別）分別預測，再加總成總量預測（AG01）；僅適用不重疊、可加總的資料。", BottomUp))

FAMILY_ZH = {"baseline": "基準方法", "statistical": "統計模型", "ml": "機器學習", "advanced": "進階方法"}


def make(key: str, params: Optional[dict] = None) -> Forecaster:
    spec = SPECS[key]
    p = dict(spec.defaults)
    p.update(params or {})
    return spec.factory(**p)


def min_history(key: str, params: dict, m: int, spec: Optional[FeatureSpec] = None, n_obs: int = 0) -> int:
    p = dict(SPECS[key].defaults)
    p.update(params or {})
    if key == "last_value":
        return 1
    if key == "moving_average":
        return int(p.get("k", 3))
    if key == "seasonal_naive":
        return m
    if key == "linear_trend":
        return 3
    if key == "seasonal_log_trend":
        return 2 * m
    if key == "ses":
        return 6
    if key == "holt_winters":
        return 2 * m + 2
    if key == "sarima":
        return 3 * m
    if key == "decomposition":
        return 3
    if key == "bottom_up":
        b = p.get("base", "seasonal_naive")
        return min_history(b, {"k": p.get("k", 3)} if b == "moving_average" else {}, m)
    fs = spec or default_spec(n_obs, m)
    return fs.max_lookback(m) + 1 + _min_rows(key)


def applicable(ds, sid: str, key: str, params: Optional[dict] = None, window: Optional[int] = None,
               spec: Optional[FeatureSpec] = None) -> tuple[bool, str]:
    m = ds.meta.season_length
    s = ds.series(sid)
    n_train = int(sum(1 for p in s["period"] if ds.split_label(p) == "train")) if ds.meta.validation_start else int(len(s))
    n_avail = min(n_train, window) if window else n_train
    p = dict(SPECS[key].defaults)
    p.update(params or {})
    if key.startswith("global_") and len(ds.series_ids()) < 2:
        return False, "Global 模型需要至少 2 個序列；此資料集只有 1 個。"
    if key == "bottom_up":
        if not ds.meta.additive:
            return False, "資料集未宣告為「不重疊、可加總」（additive），不可由下而上加總。"
        if len(ds.series_ids()) < 3:
            return False, "由下而上需要 1 個總量序列與至少 2 個組成序列。"
        if p.get("base") not in ("last_value", "moving_average", "seasonal_naive", "linear_trend", "seasonal_log_trend"):
            return False, "基礎方法須為 last_value / moving_average / seasonal_naive / linear_trend / seasonal_log_trend。"
    if key == "decomposition":
        cols = ds.feature_cols
        if not p.get("count_col") or not p.get("avg_col") or p["count_col"] not in cols or p["avg_col"] not in cols:
            return False, "需要交易數與平均交易金額欄位（本資料集未提供或未指定）。"
    if key in ("seasonal_log_trend", "holt_winters", "sarima") and (s["y"] <= 0).any():
        if key != "holt_winters" or p.get("seasonal") == "mul":
            return False, "此模型使用 log 或乘法季節，需要目標值全部為正。"
    need = min_history(key, p, m, spec, n_avail)
    if n_avail < need:
        win_txt = f"（歷史視窗限制 {window} 期）" if window else ""
        return False, f"首個驗證期前可用歷史 {n_avail} 期{win_txt}，少於此模型所需 {need} 期。"
    return True, "適用"


def applicability_table(ds, sid: str) -> list[dict]:
    rows = []
    for key, sp in SPECS.items():
        params = {}
        if key == "decomposition":
            cols = ds.feature_cols
            cc = next((c for c in cols if "count" in c.lower()), None)
            ac = next((c for c in cols if "avg" in c.lower()), None)
            params = {"count_col": cc, "avg_col": ac}
        ok, why = applicable(ds, sid, key, params)
        rows.append({"model": key, "name": f"{sp.name_zh} {sp.name_en}", "family": FAMILY_ZH[sp.family], "applicable": ok, "reason": why})
    return rows


def learning_curve(hist: pd.DataFrame, key: str, params: dict, ctx: FitContext, points: int = 6) -> Optional[pd.DataFrame]:
    """Time-ordered learning curve for ML models: train on first n pairs, evaluate on the
    last block of the training period (never on validation/test). None for non-ML."""
    if SPECS[key].family not in ("ml",):
        return None
    spec = ctx.feature_spec or default_spec(int(hist["y"].notna().sum()), ctx.m)
    X, yt = _pairs(hist, spec, ctx, 1)
    n = len(X)
    hold = max(6, n // 5)
    if n - hold < _min_rows(key) // 2 + 2:
        return None
    Xtr, ytr, Xev, yev = X.iloc[: n - hold], yt.iloc[: n - hold], X.iloc[n - hold:], yt.iloc[n - hold:]
    lo = max(6, _min_rows(key) // 2)
    sizes = sorted(set(np.linspace(lo, len(Xtr), points).astype(int)))
    rows = []
    for s in sizes:
        mdl = _sk_model(key, {**SPECS[key].defaults, **params}, ctx.seed)
        mdl.fit(Xtr.iloc[-s:].to_numpy(float), ytr.iloc[-s:].to_numpy(float))
        tr = float(np.mean(np.abs(mdl.predict(Xtr.iloc[-s:].to_numpy(float)) - ytr.iloc[-s:].to_numpy(float))))
        ev = float(np.mean(np.abs(mdl.predict(Xev.to_numpy(float)) - yev.to_numpy(float))))
        rows.append({"train_size": int(s), "train_mae_growth_pp": tr * 100, "holdout_block_mae_growth_pp": ev * 100})
    return pd.DataFrame(rows)


def run_fit(key: str, params: dict, hist: pd.DataFrame, ctx: FitContext) -> tuple[Forecaster, float]:
    t0 = time.perf_counter()
    mdl = make(key, params).fit(hist, ctx)
    mdl.fit_seconds = time.perf_counter() - t0
    return mdl, mdl.fit_seconds


def clip(path):
    return _clip(path)

"""Read-only catalog of existing research work packages (F01).

Statuses are evidence-based assessments recorded here with their reasons; every
metric is read live from the original output files (nothing hard-coded).
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from ..config import PROJECT_ROOT, PROTOTYPE_ROOT, RESEARCH_ROOT

STATUS_ZH = {
    "COMPLETED": "已完成", "EXPLORATORY": "探索性研究", "PENDING_VALIDATION": "待驗證",
    "FAILED_ACCEPTANCE": "驗收未通過", "NOT_APPLICABLE": "不適用", "DEPLOYMENT_APPROVED": "已核准部署",
}
TW01 = RESEARCH_ROOT / "ML-RESEARCH-TW01"
TW05 = TW01 / "tw01_05_output" / "20261223T063558240526Z"
TW06 = TW01 / "tw01_06_output" / "20261223T064022347962Z"
PI01 = RESEARCH_ROOT / "ML-RESEARCH-PI01"
PI01_01 = PI01 / "pi01_01_output" / "20261223T065629029770Z"
AD01 = RESEARCH_ROOT / "ML-RESEARCH-AD01"


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jread(p: Path) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def cread(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, encoding="utf-8-sig")


def rel(p: Path) -> str:
    try:
        return str(Path(p).relative_to(PROJECT_ROOT))
    except ValueError:
        return str(p)


def _mtime(paths) -> Optional[str]:
    ts = [Path(p).stat().st_mtime for p in paths if Path(p).exists()]
    return datetime.fromtimestamp(max(ts)).strftime("%Y-%m-%d %H:%M") if ts else None


def latest_batch(folder: Path) -> Optional[Path]:
    if not folder.exists():
        return None
    bs = sorted([p for p in folder.iterdir() if p.is_dir()])
    return bs[-1] if bs else None


def _check(label, path, expected) -> dict:
    p = Path(path)
    if not p.exists():
        return {"check": label, "path": rel(p), "result": "MISSING"}
    got = sha(p)
    return {"check": label, "path": rel(p), "expected": expected[:12] + "…", "actual": got[:12] + "…", "result": "PASS" if got == expected else "FAIL"}


# --------------------------------------------------------------- loaders
def _tw01():
    sel = jread(TW05 / "selection_frozen.json")
    man = jread(TW06 / "manifest.json")
    vm = cread(TW05 / "validation_metrics.csv")
    hm = cread(TW06 / "holdout_metrics.csv")
    checks = [_check("validation_predictions.csv vs selection_frozen", TW05 / "validation_predictions.csv", sel["artifact_sha256"]["validation_predictions.csv"]),
              _check("validation_metrics.csv vs selection_frozen", TW05 / "validation_metrics.csv", sel["artifact_sha256"]["validation_metrics.csv"])]
    for f, h in man["artifacts"].items():
        checks.append(_check(f"{f} vs TW01-06 manifest", TW06 / f, h))
    best = "; ".join(f"{c} {g}: {v['method']}（驗證 WAPE {v['validation_wape_pct']:.2f}%）" for c, d in sel["selected"].items() for g, v in d.items())
    hold = hm[(hm["selected_A"]) | (hm["selected_B"])]
    hold_txt = "; ".join(f"{r.company} {r.method}: WAPE {r.wape_pct:.2f}%" for r in hold.itertuples())
    return {"metrics": {"驗證期 (2021–2023)": vm, "保留期 (2024–2025，已使用)": hm}, "best": best, "holdout": hold_txt,
            "version": f"selection {man['selection_sha256'][:12]}… / batch {TW06.name}", "checks": checks,
            "paths": [TW05 / "selection_frozen.json", TW06 / "manifest.json", TW06 / "holdout_metrics.csv"]}


def _pi01():
    cal = jread(PI01_01 / "calibration_frozen.json")
    cdf = cread(PI01_01 / "calibration.csv")
    checks = [_check(f"{f} vs calibration_frozen", PI01_01 / f, h) for f, h in cal["artifact_sha256"].items()]
    out = {"metrics": {"PI01-01 凍結校準（q＝半寬）": cdf}, "checks": checks, "paths": [PI01_01 / "calibration_frozen.json"],
           "version": f"PI01-01 batch {PI01_01.name}", "best": "不適用（區間研究）", "holdout": "PI01-02 尚未執行"}
    b2 = latest_batch(PI01 / "pi01_02_output")
    if b2 and (b2 / "manifest.json").exists():
        m2 = jread(b2 / "manifest.json")
        ev = cread(b2 / "interval_evaluation.csv")
        out["metrics"]["PI01-02 保留期區間評估（已使用期間，延伸探索）"] = ev
        for f, h in m2.get("artifacts", {}).items():
            checks.append(_check(f"{f} vs PI01-02 manifest", b2 / f, h))
        out["holdout"] = "; ".join(f"{r.company} {r.method} {r.target_coverage_pct}%: 覆蓋 {r.coverage_pct:.1f}%" for r in ev.itertuples())
        out["version"] += f"; PI01-02 batch {b2.name}"
        out["paths"].append(b2 / "manifest.json")
    return out


def _p02():
    sel = jread(PROTOTYPE_ROOT / "ML-PROTOTYPE-02" / "p02_04_validation" / "selection.json")
    hf = jread(PROTOTYPE_ROOT / "ML-PROTOTYPE-02" / "p02_05_holdout_forecast" / "holdout_and_forecast.json")
    sc = pd.DataFrame([{"method": k, "validation_mae_gbp": float(v)} for k, v in sel["scores_exact_decimal"].items()])
    return {"metrics": {"驗證 MAE (2011-04..06)": sc}, "best": f"{sel['selected_method']}（MAE £{float(sel['scores_exact_decimal'][sel['selected_method']]):,.2f}）",
            "holdout": f"2011-07 APE {float(hf['holdout']['absolute_percentage_error']):.2f}%（單月）；2011-08 預測 £{float(hf['next_forecast']['prediction']):,.2f}",
            "version": sel["spec"], "checks": [_check("p02_03_features.csv vs selection input", PROTOTYPE_ROOT / "ML-PROTOTYPE-02" / "p02_03_features.csv", sel["input_sha256"])],
            "paths": [PROTOTYPE_ROOT / "ML-PROTOTYPE-02" / "p02_04_validation" / "selection.json", PROTOTYPE_ROOT / "ML-PROTOTYPE-02" / "p02_05_holdout_forecast" / "holdout_and_forecast.json"]}


def _r01():
    d = RESEARCH_ROOT / "ML-RESEARCH-01" / "r01_output"
    mc = cread(d / "mae_comparison.csv")
    best = mc.sort_values("mae").iloc[0]
    return {"metrics": {"MAE 比較（2011-08..11，視窗 3/5/7）": mc}, "best": f"{best['method']} 視窗 {best['history_months']}（MAE £{best['mae']:,.2f}）",
            "holdout": "無獨立測試", "version": jread(d / "research_manifest.json")["spec"], "checks": [], "paths": [d / "research_manifest.json", d / "mae_comparison.csv"]}


def _li01():
    d = RESEARCH_ROOT / "ML-RESEARCH-LI01" / "li01_03_validation"
    s = cread(d / "summary.csv")
    best = s.sort_values("mae_gbp").iloc[0]
    return {"metrics": {"滾動驗證 (2011-06..11)": s}, "best": f"{best['method']}（MAE £{best['mae_gbp']:,.2f}）",
            "holdout": "無（已探索資料）", "version": jread(d / "manifest.json")["spec"], "checks": [], "paths": [d / "manifest.json", d / "summary.csv"]}


def _gf01():
    d = RESEARCH_ROOT / "ML-RESEARCH-GF01" / "gf01_03_validation"
    mt = cread(d / "metrics.csv")
    man = jread(d / "manifest.json")
    a = mt[mt["subset"] == "all"]
    best = a.sort_values("mae_gbp").iloc[0]
    return {"metrics": {"商品層 4 折 (2011-08..11)": mt}, "best": f"{best['method']}（MAE £{best['mae_gbp']:.2f}；Global 未勝基準）",
            "holdout": "無獨立測試", "version": man["spec"], "checks": [], "paths": [d / "manifest.json", d / "metrics.csv"]}


def _ag01():
    d = RESEARCH_ROOT / "ML-RESEARCH-AG01" / "ag01_02_output"
    s = cread(d / "summary.csv")
    best = s.sort_values("mae_gbp").iloc[0]
    return {"metrics": {"直接 vs bottom-up 聚合": s, "聚合前後": cread(RESEARCH_ROOT / "ML-RESEARCH-AG01" / "ag01_01_output" / "summary.csv")},
            "best": f"{best['method']}（聚合 WAPE {best['wape_pct']:.2f}%）", "holdout": "無獨立測試", "version": jread(d / "manifest.json")["spec"],
            "checks": [], "paths": [d / "manifest.json", d / "summary.csv"]}


def _drv01():
    d = RESEARCH_ROOT / "ML-RESEARCH-DRV01" / "drv01_02_validation"
    s = cread(d / "summary.csv")
    best = s.sort_values("mae_gbp").iloc[0]
    return {"metrics": {"直接 vs 分解 (2011-08..11)": s}, "best": f"{best['method']} {best['approach']}（MAE £{best['mae_gbp']:,.2f}）",
            "holdout": "無獨立測試", "version": jread(d / "manifest.json")["spec"], "checks": [], "paths": [d / "manifest.json", d / "summary.csv"]}


def _ad01():
    b = latest_batch(AD01 / "ad01_output")
    if not b or not (b / "manifest.json").exists():
        return {"metrics": {}, "best": "尚未執行", "holdout": "—", "version": "—", "checks": [], "paths": []}
    man = jread(b / "manifest.json")
    s = cread(b / "summary.csv")
    checks = [_check(f"{f} vs AD01 manifest", b / f, h) for f, h in man.get("artifacts", {}).items()]
    dec = cread(b / "decisions.csv")
    return {"metrics": {"AD01 方法比較": s, "AD01 預先登錄決策": dec}, "checks": checks,
            "best": "; ".join(f"{r.company} {r.base_method}: {r.decision}" for r in dec.itertuples()),
            "holdout": "2024–2025 為已使用期間之延伸觀察", "version": f"{man['spec']} / batch {b.name}", "paths": [b / "manifest.json"]}


def _missing():
    return {"metrics": {}, "best": "—", "holdout": "—", "version": "—", "checks": [], "paths": []}


CATALOG = [
    {"id": "DAILY-SALES", "title": "每日商品銷量預測實驗", "status": "NOT_APPLICABLE",
     "status_reason": "本專案（ecom-ai-ml-lab）內未找到任何每日預測程式或輸出；DA-P01 個人專案依規定不得混用，因此不重建、不推測。",
     "sources": "—", "models": "—", "folder": None, "loader": _missing,
     "limitations": "若此實驗存在於其他專案，需使用者另行確認其歸屬與授權後才可整合。"},
    {"id": "ML-PROTOTYPE-02", "title": "七個月月度營收預測", "status": "COMPLETED",
     "status_reason": "p02_02–p02_06 輸出完整；選模於保留月前凍結；保留期單月評估完成（探索性原型）。Spec 檔被引用但資料夾中不存在。",
     "sources": "UCI Online Retail", "models": "last_month / mean_last_3 / linear_trend", "folder": PROTOTYPE_ROOT / "ML-PROTOTYPE-02", "loader": _p02,
     "limitations": "僅 1 個保留月；銷售代理金額非淨營收；不可推論其他企業。"},
    {"id": "ML-RESEARCH-01", "title": "歷史資料長度比較", "status": "EXPLORATORY",
     "status_reason": "3/5/7 月視窗 × 3 方法 × 4 折已完成；無獨立外部測試；Spec 檔不存在於資料夾。",
     "sources": "UCI Online Retail", "models": "last_month / mean_last_3 / linear_trend", "folder": RESEARCH_ROOT / "ML-RESEARCH-01", "loader": _r01,
     "limitations": "4 個共同目標月；季節旺季（9–11 月）影響大。"},
    {"id": "ML-RESEARCH-LI01", "title": "營運領先指標", "status": "PENDING_VALIDATION",
     "status_reason": "LI01-01..03 輸出存在；order_growth_ols 未勝上月值；LI01-04 結案報告不存在。",
     "sources": "UCI Online Retail", "models": "last_month / mean_last_3 / order_growth_ols", "folder": RESEARCH_ROOT / "ML-RESEARCH-LI01", "loader": _li01,
     "limitations": "9 組配對、6 折；已探索資料；非因果。"},
    {"id": "ML-RESEARCH-GF01", "title": "Global Forecasting", "status": "FAILED_ACCEPTANCE",
     "status_reason": "REPORT：Global OLS 未同時勝過 Local 與兩基準，採用條件 FAIL（探索性結案）。",
     "sources": "UCI Online Retail（商品層）", "models": "Local OLS / Global OLS / 兩基準", "folder": RESEARCH_ROOT / "ML-RESEARCH-GF01", "loader": _gf01,
     "limitations": "4 折、相依商品月；零代理金額 ≠ 零需求。"},
    {"id": "ML-RESEARCH-AG01", "title": "彙總層級預測", "status": "EXPLORATORY",
     "status_reason": "REPORT：Global bottom-up 聚合 WAPE 最低（候選，未核准）。",
     "sources": "UCI Online Retail", "models": "bottom-up / direct OLS / 基準", "folder": RESEARCH_ROOT / "ML-RESEARCH-AG01", "loader": _ag01,
     "limitations": "同四個已研究月份；商品集合隨折變動；覆蓋 54–65% 全店。"},
    {"id": "ML-RESEARCH-DRV01", "title": "營收驅動因子拆解", "status": "EXPLORATORY",
     "status_reason": "REPORT：分解線性趨勢 MAE 改善 2.39%（有限改善，Spec pending）。",
     "sources": "UCI Online Retail", "models": "直接 vs 分解（3 方法）", "folder": RESEARCH_ROOT / "ML-RESEARCH-DRV01", "loader": _drv01,
     "limitations": "4 折；驅動因子本身未優於上月值。"},
    {"id": "ML-RESEARCH-TW01", "title": "台灣電商長期月營收預測", "status": "PENDING_VALIDATION",
     "status_reason": "TW01-01..06 完成；保留期已評估（HOLDOUT_EVALUATED_NOT_DEPLOYMENT_APPROVED）；TW01-07 結案報告不存在；發布時點與口徑語意驗收未完成。",
     "sources": "momo、PChome 月營收；NCCC（僅探索）", "models": "A1/A2/A3/B1/B2/B3；C1/C2 探索", "folder": TW01, "loader": _tw01,
     "limitations": "2024–2025 保留期已使用，不得再宣稱全新獨立測試；回溯模擬；兩家公司非大量企業。"},
    {"id": "ML-RESEARCH-PI01", "title": "預測區間及不確定性", "status": "EXPLORATORY",
     "status_reason": "PI01-01 校準凍結；PI01-02 由 ML-LAB-UI01 依已核准 v0.1 規格補執行（延伸探索）；PI01-03 研究報告未完成。",
     "sources": "TW01 凍結點預測", "models": "絕對殘差經驗分位數（秩規則）", "folder": PI01, "loader": _pi01,
     "limitations": "校準期即選模期（選擇偏差）；評估期已被觀察；無覆蓋保證。"},
    {"id": "ML-RESEARCH-AD01", "title": "自適應學習與誤差修正", "status": "EXPLORATORY",
     "status_reason": "ML-LAB-UI01 新建獨立研究工作包；預先登錄方法與決策規則後執行。",
     "sources": "momo、PChome（TW01 資料）", "models": "EW bias / residual / RLS / ensemble / champion-challenger / fixed vs rolling", "folder": AD01, "loader": _ad01,
     "limitations": "驗證期亦為 TW01 選模期；2024–2025 為已使用期間；回溯模擬。"},
]


def catalog(load: bool = True) -> list[dict]:
    out = []
    for item in CATALOG:
        d = {k: v for k, v in item.items() if k != "loader"}
        d["status_zh"] = STATUS_ZH[item["status"]]
        d["exists"] = bool(item["folder"] and Path(item["folder"]).exists())
        d["folder_rel"] = rel(item["folder"]) if item["folder"] else "—"
        if load and d["exists"]:
            try:
                info = item["loader"]()
                d.update(info)
                d["last_run"] = _mtime(info.get("paths", []))
                d["paths"] = [rel(p) for p in info.get("paths", [])]
            except Exception as e:  # noqa: BLE001
                d["load_error"] = f"{type(e).__name__}: {e}"
        out.append(d)
    return out

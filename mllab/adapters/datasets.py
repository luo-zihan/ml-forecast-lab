"""Read-only loaders for the real datasets produced by earlier research.

Never writes to research folders. NCCC 2024–2025 market_holdout.csv is sealed (never
read by TW01) and is NOT opened here.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pandas as pd

from ..config import RESEARCH_ROOT
from ..dataset import Dataset, DatasetMeta

TW_NORM = RESEARCH_ROOT / "ML-RESEARCH-TW01" / "tw01_02b_output" / "20261223T062026431059Z"
UCI_MONTHLY = RESEARCH_ROOT / "ML-RESEARCH-01" / "r01_output" / "monthly_sales.csv"
UCI_INDICATORS = RESEARCH_ROOT / "ML-RESEARCH-LI01" / "li01_01_output" / "monthly_indicators.csv"
SEALED = {TW_NORM / "market_holdout.csv"}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _read(p: Path) -> pd.DataFrame:
    if Path(p).resolve() in {s.resolve() for s in SEALED}:
        raise PermissionError(f"{p.name} 為封存保留期資料，工作台不得讀取。")
    return pd.read_csv(p, encoding="utf-8-sig")


def _verify_tw(files: list[str]) -> dict:
    man = json.loads((TW_NORM / "manifest.json").read_text(encoding="utf-8"))
    out = {}
    for f in files:
        exp = man["artifacts"][f]["sha256"]
        got = sha256_file(TW_NORM / f)
        out[f] = {"expected": exp, "actual": got, "match": exp == got}
        if exp != got:
            raise ValueError(f"{f} SHA-256 與 TW01-02B manifest 不符，拒絕載入。")
    return out


def load_tw_company(include_nccc: bool = True) -> Dataset:
    files = ["company_train.csv", "company_validation.csv", "company_holdout.csv", "market_train.csv", "market_validation.csv"]
    checks = _verify_tw(files)
    comp = pd.concat([_read(TW_NORM / f) for f in files[:3]], ignore_index=True)
    df = pd.DataFrame({"series_id": comp["company"], "period": pd.to_datetime(comp["month"] + "-01"), "y": comp["revenue_twd"].astype(float)})
    meta = DatasetMeta(
        name="台灣電商公司月營收（momo、PChome）", dataset_id="tw_company",
        source="TW01-02B 正規化批次 20261223T062026431059Z（官網月營收）", frequency="M", currency="TWD", unit="元",
        metric_definition="momo：富邦媒公司合併營收（官網仟元換算）；PChome：網路家庭公司月營收（官網百萬元換算）。非電商平台 GMV、非商品銷售額、非淨營收。",
        validation_start="2021-01-01", test_start="2024-01-01", test_status="previously_used",
        notes=["2024–2025 已於 TW01-06 保留期評估與 PI01 使用，非全新獨立測試", "兩家公司為獨立序列，不可拼接為同一企業歷史",
               "發布時點未驗證：回溯模擬假設前月已公布", f"來源 SHA 驗證：{all(v['match'] for v in checks.values())}"],
    )
    if include_nccc:
        mk = pd.concat([_read(TW_NORM / f) for f in files[3:]], ignore_index=True)
        mk = mk[mk["region"] == "臺灣"]
        mk = pd.DataFrame({"period": pd.to_datetime(mk["month"] + "-01"), "nccc_card_transactions": mk["card_transactions"].astype(float),
                           "nccc_card_amount_twd": mk["card_amount_twd"].astype(float)})
        df = df.merge(mk, on="period", how="left")
        meta.feature_pub_lags = {"nccc_card_transactions": 3, "nccc_card_amount_twd": 3}
        meta.notes.append("NCCC 外部特徵僅至 2023-12（2024+ 封存未讀，測試期不可用）；發布時點未驗證，預設發布落後 3 期，僅供探索")
    return Dataset(df=df, meta=meta)


def load_nccc_market() -> Dataset:
    _verify_tw(["market_train.csv", "market_validation.csv"])
    mk = pd.concat([_read(TW_NORM / f) for f in ("market_train.csv", "market_validation.csv")], ignore_index=True)
    mk = mk[mk["region"] == "臺灣"]
    df = pd.DataFrame({"series_id": "nccc_ec_card_amount", "period": pd.to_datetime(mk["month"] + "-01"),
                       "y": mk["card_amount_twd"].astype(float), "card_transactions": mk["card_transactions"].astype(float)})
    meta = DatasetMeta(
        name="NCCC 網購信用卡刷卡金額（臺灣）", dataset_id="nccc_market",
        source="TW01-02B 正規化批次（金管會銀行局／data.gov.tw 25363）", frequency="M", currency="TWD", unit="元",
        metric_definition="聯卡中心處理之網購信用卡刷卡金額；不是全市場電商營收或企業訂單。",
        validation_start="2021-01-01", test_start="2023-01-01", test_status="previously_used",
        notes=["2024–2025 market_holdout 封存，工作台不讀取", "2021–2023 曾於 TW01-03 EDA 觀察，測試期非全新獨立測試"],
    )
    return Dataset(df=df, meta=meta)


def load_uci_store() -> Dataset:
    ms = _read(UCI_MONTHLY)
    ind = _read(UCI_INDICATORS)
    merged = ms.merge(ind, on="month", how="inner")
    if not (merged["revenue_gbp"].astype(float) - merged["sales_proxy_gbp"].astype(float)).abs().max() < 1e-6:
        raise ValueError("R01 月銷售與 LI01 指標金額不一致，拒絕載入。")
    df = pd.DataFrame({
        "series_id": "uci_online_retail_store", "period": pd.to_datetime(merged["month"] + "-01"),
        "y": merged["revenue_gbp"].astype(float),
        "invoice_count": merged["candidate_invoice_count"].astype(float),
        "avg_invoice_gbp": merged["avg_candidate_invoice_gbp"].astype(float),
        "identified_customers": merged["identified_customer_count"].astype(float),
        "units": merged["candidate_units"].astype(float),
    })
    meta = DatasetMeta(
        name="UCI Online Retail 全店月銷售代理金額", dataset_id="uci_store",
        source="R01 monthly_sales.csv + LI01 monthly_indicators.csv（UCI Online Retail, DOI 10.24432/C5BW33, CC BY 4.0）",
        frequency="M", currency="GBP", unit="英鎊",
        metric_definition="正數量 × 正單價、非取消發票之銷售代理金額；非淨營收。",
        validation_start="2011-04-01", test_start="2011-08-01", test_status="previously_used",
        feature_pub_lags={"invoice_count": 1, "avg_invoice_gbp": 1, "identified_customers": 1, "units": 1},
        notes=["僅 11 個月，季節模型與多數 ML 模型不適用", "2011-08–11 已於 R01/GF01/AG01/DRV01 探索，非獨立測試"],
    )
    return Dataset(df=df, meta=meta)


def load_synthetic() -> Dataset:
    """Generate a deterministic dataset for the standalone workbench."""
    periods = pd.date_range("2017-01-01", periods=96, freq="MS")
    rows = [
        (series, period, round(level + trend * i + 90 * math.sin(i * math.tau / 12), 2))
        for series, level, trend in (("demo-a", 800, 6), ("demo-b", 1200, 4))
        for i, period in enumerate(periods)
    ]
    meta = DatasetMeta(
        name="合成示例（月資料）", source="工作台內建的合成月序列", dataset_id="synthetic_demo",
        frequency="M", currency="TWD", unit="元", metric_definition="模擬的每月銷售金額",
        is_synthetic=True, validation_start="2022-01-01", test_start="2024-01-01",
    )
    return Dataset(pd.DataFrame(rows, columns=["series_id", "period", "y"]), meta)


BUILTIN = {
    "tw_company": ("台灣電商公司月營收（momo、PChome）", load_tw_company),
    "nccc_market": ("NCCC 網購信用卡刷卡金額", load_nccc_market),
    "uci_store": ("UCI Online Retail 全店月銷售", load_uci_store),
    "synthetic_demo": ("合成示例（月資料）", load_synthetic),
}


def available_builtins() -> dict[str, str]:
    required = {
        "tw_company": tuple(TW_NORM / f for f in (
            "manifest.json", "company_train.csv", "company_validation.csv",
            "company_holdout.csv", "market_train.csv", "market_validation.csv",
        )),
        "nccc_market": tuple(TW_NORM / f for f in (
            "manifest.json", "market_train.csv", "market_validation.csv",
        )),
        "uci_store": (UCI_MONTHLY, UCI_INDICATORS),
        "synthetic_demo": (),
    }
    return {
        key: label for key, (label, _) in BUILTIN.items()
        if all(path.is_file() for path in required[key])
    }


def load_builtin(key: str) -> Dataset:
    return BUILTIN[key][1]()

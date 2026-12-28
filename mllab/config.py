"""Paths and research settings for ML Forecast Lab (ML-LAB-UI01)."""
from __future__ import annotations

import os
from pathlib import Path

LAB_ROOT = Path(__file__).resolve().parents[1]          # research/ML-LAB-UI01
RESEARCH_ROOT = LAB_ROOT.parent                          # research/
PROJECT_ROOT = RESEARCH_ROOT.parent                      # ecom-ai-ml-lab/
PROTOTYPE_ROOT = PROJECT_ROOT / "prototypes"
DATA_ROOT = PROJECT_ROOT / "data"
STORE_ROOT = Path(os.environ.get("ML_LAB_STORE", LAB_ROOT / "lab_store"))
SPEC_PATH = LAB_ROOT / "spec" / "ML-LAB-UI01-SPEC-v1.0.md"
SPEC_VERSION = "ML-LAB-UI01-SPEC-v1.0"
LAB_VERSION = "1.0.0"

SEASON_LENGTH = {"M": 12, "W": 52, "D": 7}
PANDAS_FREQ = {"M": "MS", "W": "W-MON", "D": "D"}
FREQ_LABEL = {"M": "月 Monthly", "W": "週 Weekly", "D": "日 Daily"}

# 研究設定（Research settings）— 非正式商業門檻，可於 UI 調整
RESEARCH_SETTINGS = {
    "min_series_length": 4,
    "ml_min_rows_linear": 18,
    "ml_min_rows_tree": 24,
    "generalization_warning_ratio": 1.5,   # test WAPE / validation WAPE
    "psi_warning": 0.10,
    "psi_alert": 0.25,
    "ks_alpha": 0.05,
    "rolling_window": 6,
    "degradation_ratio": 1.5,              # rolling WAPE / reference WAPE
    "degradation_consecutive": 3,
    "anomaly_robust_z": 3.5,
    "tuning_timeout_default": 60,
    "tuning_timeout_max": 300,
    "seed": 20261223,
}

DISCLAIMERS = {
    "retro": "回溯模擬（retrospective simulation）：假設預測當時已取得前一期資料；歷史發布時點未經驗證，不代表部署可用。",
    "previously_used": "此測試期已在既有研究中使用（例如 TW01-06／PI01），不得宣稱為全新獨立測試。",
    "disclosed_in_lab": "此資料版本的測試期已在本工作台評估過（依實驗庫 test 階段紀錄判定），非全新獨立測試；之後的測試期結果不得宣稱為全新獨立測試。",
    "wape": "WAPE 是加權絕對百分比誤差，不是準確率；不得以 100%−WAPE 稱為準確率。",
    "interval": "預測區間（prediction interval）描述未來單期實際值的可能範圍，不是參數的信賴區間（confidence interval）；歷史覆蓋率不是未來保證。",
    "corr": "相關係數只描述共同變動，不代表因果關係。",
    "scope": "營收口徑以資料契約為準；公司合併營收不等同電商平台 GMV、商品銷售額或淨營收。",
    "synthetic": "SYNTHETIC：合成資料僅供工程測試，不構成任何真實企業預測能力證據。",
    "not_official": "個人研究工作台結果；非小組正式模型、非部署核准。",
}

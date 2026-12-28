# TRACEABILITY_MATRIX｜ML-LAB-UI01 v1.0

需求 → 模組 → UI 頁 → 驗收案例。驗收結果見 docs/FINAL_REPORT.md §2（G4 判定）。

| 功能 | 需求 | 核心模組 | UI 頁 | 驗收 |
|---|---|---|---|---|
| F01 研究總覽 | REQ-F01-01..04 | mllab/adapters/research.py | 1 研究總覽 | AC-F01-1, AC-F01-2 |
| F02 資料管理 | REQ-F02-01..04 | mllab/contract.py, dataset.py, adapters/datasets.py | 2 資料管理 | AC-F02-1, AC-F02-2 |
| F03 EDA | REQ-F03-01..03 | mllab/eda.py | 3 探索性分析 | AC-F03-1 |
| F04 特徵工程 | REQ-F04-01..04 | mllab/features.py | 4 特徵工程 | AC-F04-1, AC-F04-2 |
| F05 模型訓練 | REQ-F05-01..05 | mllab/models.py, backtest.py | 5 模型訓練 | AC-F05-1..3 |
| F06 自動調參 | REQ-F06-01..04 | mllab/tuning.py | 6 自動調參 | AC-F06-1 |
| F07 模型比較 | REQ-F07-01..05 | mllab/metrics.py, backtest.py | 7 模型競賽 | AC-F07-1..3 |
| F08 預測區間 | REQ-F08-01..04 | mllab/intervals.py, adapters/research.py；research/ML-RESEARCH-PI01/pi01_02_evaluate.py | 8 預測與區間 | AC-F08-1, AC-F08-2 |
| F09 自適應 | REQ-F09-01..03 | mllab/adaptive.py；research/ML-RESEARCH-AD01 | 9 自適應學習 | AC-F09-1, AC-F09-2 |
| F10 監控 | REQ-F10-01..03 | mllab/monitoring.py | 10 模型監控 | AC-F10-1 |
| F11 實驗管理 | REQ-F11-01..03 | mllab/tracking.py | 11 實驗與版本 | AC-F11-1 |
| F12 通用引擎 | REQ-F12-01..03 | mllab/engine.py | 5/7/8（管線一鍵執行） | AC-F12-1 |
| F13 學習輔助 | REQ-F13-01 | mllab/explain.py | 全部頁面「📘 學習輔助」 | AC-F13-1 |
| F14 報告 | REQ-F14-01..02 | mllab/reporting.py | 12 報告中心 | AC-F14-1 |
| F15 服務介面 | REQ-F15-01..03 | mllab/services.py, docs/SERVICE_API.md | 12 報告中心（服務預覽） | AC-F15-1 |
| NFR UI | NFR-01 | app/ | 全部 | AC-UI-1 |
| NFR 完整性 | NFR-03 | scripts/verify_integrity.py | 1 研究總覽 | AC-INT-1 |

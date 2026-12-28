# IMPLEMENTATION_PLAN｜ML-LAB-UI01 v1.0

| 步驟 | 內容 | 產出 | 完成條件 |
|---|---|---|---|
| G0 | 環境/資料/工作包盤點、SHA 基準 | docs/G0_INVENTORY_REPORT.md、evidence/g0 | 完成 |
| G1 | 規格凍結 | spec/*.md | 完成 |
| G2-1 | 隔離環境、鎖定依賴 | ml-lab-ui01、requirements-lock.txt、environment.yml | import 成功 |
| G2-2 | 核心：dataset/contract/eda/features/metrics/models/backtest | mllab/ | 單元測試 |
| G2-3 | 適配器：研究目錄、真實資料 | mllab/adapters | 讀檔 + SHA 驗證 |
| G2-4 | PI01-02 依已核准規格執行（新批次） | research/ML-RESEARCH-PI01/pi01_02_* | 288 筆、自測 PASS |
| G2-5 | tuning/intervals/adaptive/monitoring/tracking/engine | mllab/ | 單元/整合測試 |
| G2-6 | AD01 規格與執行 | research/ML-RESEARCH-AD01/ | 批次輸出 |
| G2-7 | explain/reporting/services | mllab/ | 測試 |
| G2-8 | Streamlit 12 頁 | app/ | AppTest |
| G3 | 全部測試、啟動驗證、缺陷修復、完整性檢查 | evidence/g3、docs/TEST_REPORT.md | 0 失敗或如實記錄 |
| G4 | 驗收文件、啟動腳本 | docs/*、start_lab.bat | 追溯矩陣逐項判定 |

依賴最小化：不安裝 MLflow、Evidently、River、TensorBoard、深度學習框架（理由見 ARCHITECTURE §5）。

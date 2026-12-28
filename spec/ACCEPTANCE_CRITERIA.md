# ACCEPTANCE_CRITERIA｜ML-LAB-UI01 v1.0

勘誤 v1.0.1（2026-12-23）：AC-F05-3 筆數更正為 432；部分證據測試檔合併至 tests/test_misc.py。驗收條件本身未變更。

判定：PASS（自動測試或實際操作證據通過）／FAIL／BLOCKED（環境或資料限制）／N/A（不適用並說明）。未執行者不得標 PASS。

| AC | 對應需求 | 驗收條件 | 證據 |
|---|---|---|---|
| AC-F01-1 | REQ-F01-01 | 目錄含 10 個工作包（含每日實驗、AD01），狀態皆屬六類之一 | tests/test_misc.py（原 test_adapters） |
| AC-F01-2 | REQ-F01-02/04 | TW01 選模與 holdout 指標由 CSV 讀出且與 manifest SHA 相符；AG01/DRV01 summary 數字可讀 | tests/test_misc.py（原 test_adapters） |
| AC-F02-1 | REQ-F02-03/04 | 缺目標、重複衝突、負值、無法解析日期 → ERROR 且 trainable=False；缺月 → WARNING 不補值 | tests/test_contract.py |
| AC-F02-2 | REQ-F02-01 | CSV 與 XLSX 匯入可解析並產生相同 SHA 的標準化資料 | tests/test_contract.py |
| AC-F03-1 | REQ-F03-01 | MoM/YoY/季節指數計算與手算一致 | tests/test_misc.py::test_eda_mom_yoy |
| AC-F04-1 | REQ-F04-03 | lag 0 外部特徵、rolling 未 shift → LEAKAGE 阻擋 | tests/test_features_leakage.py |
| AC-F04-2 | REQ-F04-04 | 修改 t 及之後的 y 不改變 t 期特徵列 | tests/test_features_leakage.py |
| AC-F05-1 | REQ-F05-02 | 11 個月序列：holt_winters/sarima/seasonal_naive/ML → REJECTED；last_value/MA/linear_trend 可用 | tests/test_models.py |
| AC-F05-2 | REQ-F05-04/05 | GBR 回傳 loss_curve；Ridge/RF/基準 loss_curve 為 None；SARIMA 回傳收斂旗標 | tests/test_models.py |
| AC-F05-3 | 重現性 | 引擎重算 TW01 A1/A2/A3/B1/B2/B3 驗證期 432 筆預測（勘誤 v1.0.1：原誤植 576，見 CHANGELOG）與 validation_predictions.csv 相對誤差 < 1e-8；P02 mean_last_3 MAE 與 R01 linear_trend 3/5/7 MAE 相符 | tests/test_reproduce_research.py |
| AC-F06-1 | REQ-F06-03 | 調參資料含驗證/測試期 → 例外；試驗數超過樣本上限被截斷；固定種子兩次結果相同 | tests/test_tuning.py |
| AC-F07-1 | REQ-F07-01 | 指標手算一致；MAPE 在含 0 實際值時為 None | tests/test_validation_metrics.py |
| AC-F07-2 | REQ-F07-02 | 無 SelectionLock 或 lock 與資料 SHA 不符 → 拒絕測試期評估 | tests/test_validation_metrics.py |
| AC-F07-3 | REQ-F07-03 | 視窗比較僅用共同目標月份 | tests/test_validation_metrics.py |
| AC-F08-1 | REQ-F08-02/04 | n=36 時 k=30/34/36；n=3 時 80% 拒絕；L 截 0；IS 公式 | tests/test_intervals.py |
| AC-F08-2 | REQ-F08-03 | PI01-02 批次輸出 288 筆、12 組，來源 SHA 驗證通過，未覆寫 PI01-01 | research/ML-RESEARCH-PI01/pi01_02_output + tests/test_misc.py（原 test_adapters） |
| AC-F09-1 | REQ-F09-03 | 修改 y[t] 不影響 t 期修正後預測；未改善時 decision=KEEP_BASELINE | tests/test_adaptive.py |
| AC-F09-2 | REQ-F09-01 | AD01 批次輸出 momo/PChome 各方法結果與決策 | research/ML-RESEARCH-AD01/ad01_output |
| AC-F10-1 | REQ-F10-02 | 單一極端值不觸發更新建議；持續劣化觸發 | tests/test_monitoring.py |
| AC-F11-1 | REQ-F11-02/03 | 儲存→重新載入預測一致；SHA 被竄改時載入失敗；重寫同 run 目錄失敗；DB UPDATE 被拒；回滾後啟用版本改變且事件保留 | tests/test_tracking.py |
| AC-F12-1 | REQ-F12-01/03 | momo、PChome 以同一管線完成，模型選擇各自獨立；合成資料標記 SYNTHETIC | tests/test_engine_cross_dataset.py |
| AC-F13-1 | REQ-F13-01 | 10 主題皆有中文說明且含英文術語 | tests/test_misc.py::test_explain_topics |
| AC-F14-1 | REQ-F14-01/02 | 四種格式皆產生、含必要章節、無「準確率 = 100−WAPE」 | tests/test_misc.py::test_report_formats |
| AC-F15-1 | REQ-F15-01/02 | 8 個服務函式回傳 JSON 可序列化且含必要欄位 | tests/test_misc.py::test_services_contract |
| AC-UI-1 | NFR-01 | 12 頁 AppTest 執行無例外；實際啟動伺服器 health=ok | tests/test_ui_smoke.py + evidence/g3 |
| AC-INT-1 | NFR-03 | 113 個既有檔案 SHA 與 G0 基準相同 | tests/test_misc.py::test_existing_research_unchanged |

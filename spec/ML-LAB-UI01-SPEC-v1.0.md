# ML-LAB-UI01-SPEC v1.0｜ML Forecast Lab 機器學習實驗與監控工作台
2026-12-23｜狀態：**FROZEN（內部實作規格）**｜個人研究工作台；非小組正式規格、非正式模型、非部署核准

## 1. 目的與範圍
建立繁體中文、本機運行的 Streamlit 工作台，以 GUI 完成資料品質檢查、EDA、特徵工程、模型訓練/調參/比較、預測區間、自適應學習、漂移監控、實驗版本管理、報告匯出及未來 MCP 服務介面準備。
- 範圍內：`research/ML-LAB-UI01/`（工作台）、`research/ML-RESEARCH-AD01/`（新研究工作包）、`research/ML-RESEARCH-PI01/pi01_02_*`（依已核准 PI01 v0.1 補完 PI01-02，新批次）。
- 範圍外：小組正式資料、介面、MCP Server、LLM API、Skill；DA-P01；修改任何既有檔案。

## 2. 授權依據
使用者 2026-12-23 指令（ML-LAB-UI01）授權自主完成 G0–G4、建立並凍結本內部規格；PI01 v0.1 已於 2026-12-23 由使用者核准（記錄於 calibration_frozen.json）。

## 3. 核心原則（不可違反）
1. 時間序列切分：train < validation < test，所有預測只用目標期之前（或依發布落後更早）的資料。
2. 選模、調參只用 train/validation；test 只能在選模鎖定（SelectionLock，含 SHA）後評估一次；不得依 test 重選。
3. 既有研究成果唯讀；新結果寫入新批次資料夾，禁止覆寫（exclusive create）。
4. 資料不足即拒絕（REJECTED + 中文原因），不得靜默補值或捏造曲線/指標。
5. 所有回溯結果標示「假設前一期已公布之回溯模擬」；TW01 2024–2025 期間標示「已使用之保留期，非全新獨立測試」。
6. WAPE 不得以 100%−WAPE 稱準確率；預測區間 ≠ 信賴區間；歷史覆蓋率 ≠ 未來保證；相關 ≠ 因果。
7. 合成資料僅限工程測試，UI 與報告標示 SYNTHETIC。

## 4. 系統組成
見 ARCHITECTURE.md。核心套件 `mllab`（與 UI 無關、可測試）＋ Streamlit UI `app/`＋ SQLite 實驗庫 `lab_store/`。

## 5. 預測任務定義（通用）
- 單一序列 s 在期間 t 的目標 Y[s,t]（正數金額，單位與口徑由資料契約定義）。
- 一步預測（one-step-ahead）回溯：對每個評估期間 t，以 ≤ t−1 的歷史擬合並預測 Y[t]（rolling origin, refit each step）。
- 未來預測：以全部已知歷史，遞迴（recursive）或直接（direct，每個 horizon 一個模型）預測 h 期。
- 歷史視窗：可限制最近 W 期（3/5/7/12/24/全部）。

## 6. 模型與適用性（最少訓練觀測數；m = 季節週期，月資料 m=12）
| 代碼 | 名稱 | 家族 | 最少歷史 |
|---|---|---|---|
| last_value | 上期值 Last Value | 基準 | 1 |
| moving_average | 移動平均 Moving Average(k) | 基準 | k |
| seasonal_naive | 季節性單純法 Seasonal Naive | 基準 | m |
| linear_trend | 線性趨勢 OLS | 統計 | 3 |
| seasonal_log_trend | log 趨勢＋月份 dummy OLS（TW01 B3） | 統計 | 2m |
| ses | 指數平滑 Simple Exponential Smoothing | 統計 | 6 |
| holt_winters | Holt-Winters（加法趨勢＋乘法季節） | 統計 | 2m+2 |
| sarima | SARIMA(1,1,0)(0,1,1)m 預設 | 統計 | 3m |
| ridge / elastic_net | 正則化線性回歸（lag 特徵） | ML | 有效樣本 ≥ 18 |
| random_forest / hist_gb / gbr | 樹模型（lag 特徵） | ML | 有效樣本 ≥ 24 |
| global_ridge / global_gbr | Global（多序列共同訓練、尺度正規化） | 進階 | 每序列有效樣本 ≥ 18 且 ≥ 2 序列 |
| decomposition | 營收驅動分解 R=N×A | 進階 | 需交易數與平均交易額欄位 |
| bottom_up | 由下而上（類別預測加總） | 進階 | 需不重疊、可加總類別欄位 |
不適用模型列為 REJECTED 並顯示原因；不強迫所有模型適用所有資料。

## 7. 選模規則
同一序列、同一評估期間、同一共同目標月份；以驗證期 WAPE（未四捨五入）最低者選出；同分依複雜度順序（基準 < 統計 < ML < 進階）。必同時報告最佳基準模型及差異；若 ML 不優於基準，結果即為基準，不因複雜度偏好 ML。

## 8. 預測區間
沿用 PI01 v0.1 秩規則：s=|y−ŷ|（驗證期殘差），k=ceil((n+1)p)，k>n 則 INSUFFICIENT_CALIBRATION，不提供有限區間；L=max(0,ŷ−q)、U=ŷ+q。評估：覆蓋率、平均/相對寬度、Interval Score、上下界漏出數。

## 9. 自適應學習
見 ML-RESEARCH-AD01-SPEC-v0.1。更新只能使用已揭露的實際值（t 之前）；保留無修正基準；未改善則拒絕替換。

## 10. 漂移監控
PSI（分位數分箱）、KS 檢定、滾動 MAE/WAPE/方向正確率、季節指數變化、MoM 穩健 z 分數異常。門檻可設定且標示研究設定；需連續 ≥ k 期才建議更新。

## 11. 實驗管理
SQLite `lab_store/experiments.db`（僅 INSERT）＋ `lab_store/runs/<run_id>/`（exclusive create）；啟用/回滾為附加事件。記錄資料 SHA、程式 SHA、Spec SHA、特徵 SHA、參數、種子、範圍、指標、模型檔 SHA、錯誤。

## 12. 驗收
見 ACCEPTANCE_CRITERIA.md 與 TRACEABILITY_MATRIX.md。

## 13. 變更控制
v1.0 凍結後之修改需新增版本並記錄於 CHANGELOG；不得以結果回頭修改選模規則。

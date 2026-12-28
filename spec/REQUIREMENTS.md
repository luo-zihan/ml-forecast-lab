# REQUIREMENTS｜ML-LAB-UI01 v1.0（FROZEN）

格式：`REQ-Fxx-nn`｜需求｜優先序（M=必要、S=應有、C=可選）

## F01 研究首頁與總覽
- REQ-F01-01 列出全部工作包（含不存在者），狀態限定六類：已完成／探索性研究／待驗證／驗收未通過／不適用／已核准部署（M）
- REQ-F01-02 資料來源、模型類型、實際評估結果、最佳驗證模型、保留期結果皆由適配器從原始輸出檔即時讀取，不硬編碼數字（M）
- REQ-F01-03 顯示研究限制、最近執行時間（manifest 檔時間）、可追溯原始路徑（M）
- REQ-F01-04 以 manifest 中 SHA 交叉驗證成果檔完整性並顯示 PASS/FAIL（S）

## F02 資料管理與品質檢查
- REQ-F02-01 CSV 匯入；Excel (.xlsx) 匯入（openpyxl）（M/S）
- REQ-F02-02 欄位映射：日期、目標、序列（公司/平台/類別）、數值特徵、週期、幣別、單位、口徑、預測期間（M）
- REQ-F02-03 型態、缺漏、重複（序列×期間）、異常值（IQR/穩健 z）、歷史長度、有效訓練樣本、粒度、時間連續性檢查（M）
- REQ-F02-04 資料不足警告與可訓練性判斷；違反必要契約（ERROR）時阻擋訓練並以中文說明（M）

## F03 探索性資料分析
- REQ-F03-01 趨勢、MoM、YoY、季節指數、移動平均、波動（滾動 CV）、異常期間（M）
- REQ-F03-02 相關係數、特徵分布、多序列比較、類別比較（具備時）（M）
- REQ-F03-03 顯示「相關不等於因果」警語（M）

## F04 特徵工程
- REQ-F04-01 Lag、Rolling Mean/Std（shift 1）、成長率、月份/季節、年度同期、外部指標（含發布落後設定）（M）
- REQ-F04-02 X/Y 定義表與時間對齊圖（M）
- REQ-F04-03 任何使用 t 期（或發布落後內）資訊的特徵一律阻擋並標記 LEAKAGE（M）
- REQ-F04-04 擾動未來值不影響過去特徵之自動洩漏測試（M）

## F05 模型訓練中心
- REQ-F05-01 提供 SPEC §6 之基準、統計、ML、進階模型（M）
- REQ-F05-02 適用性檢查，不適用者 REJECTED 並附中文原因（M）
- REQ-F05-03 UI 選擇模型、訓練區間、參數（M）
- REQ-F05-04 顯示進度、步驟、時間、參數、訓練/驗證誤差、Learning Curve（ML）、Loss Curve（僅模型實際提供，如 GBR train_score_）、收斂狀態（statsmodels）、特徵重要性、錯誤與警告（M）
- REQ-F05-05 不得對無 epoch/loss 的模型捏造曲線（M）

## F06 自動超參數最佳化
- REQ-F06-01 Optuna TPE（固定種子），可調搜尋空間、試驗數、目標指標（M）
- REQ-F06-02 Trial 歷史、參數、成績、最佳參數、參數重要性（≥ 足夠試驗時）、最佳化過程圖、調參前後比較（M）
- REQ-F06-03 依樣本數設試驗上限與逾時；調參僅用訓練期內層滾動折，驗證期用於前後比較，測試期不可見（程式斷言）（M）
- REQ-F06-04 記錄種子與環境；顯示「最佳化不保證提升未來預測」（M）

## F07 模型比較與自動選擇
- REQ-F07-01 MAE、RMSE、WAPE、MAPE（分母全為正時）、Bias、方向正確率、訓練時間、複雜度、評估樣本數、覆蓋率（M）
- REQ-F07-02 驗證期與測試期分開；測試期須在 SelectionLock 之後（M）
- REQ-F07-03 不同序列獨立比較；歷史視窗 3/5/7/12/24/全部 比較（共同目標月份）（M）
- REQ-F07-04 自動選擇、與基準比較、泛化下降警示（測試 WAPE > 驗證 WAPE × 門檻）（M）
- REQ-F07-05 禁止把 100%−WAPE 稱為準確率（M）

## F08 預測結果與預測區間
- REQ-F08-01 歷史實際/回溯預測/未來預測/偏差/方向互動圖（M）
- REQ-F08-02 80/90/95% 區間、覆蓋率、寬度、Interval Score、上下漏出（M）
- REQ-F08-03 整合 PI01-01 凍結校準及 PI01-02 結果（M）
- REQ-F08-04 樣本不足拒絕有限區間；區分預測區間與信賴區間；不得解讀為保證（M）

## F09 自適應學習（AD01）
- REQ-F09-01 方法：EW Bias Correction、Residual Correction、Online Learning（RLS）、Rolling vs Fixed Retraining、Adaptive Ensemble（動態權重）、Champion/Challenger（M）
- REQ-F09-02 視覺化：原始/修正預測、每期誤差、累積誤差、調整係數、權重變化、更新前後參數與指標、是否改善（M）
- REQ-F09-03 保留無修正基準；僅用已揭露實際值更新（程式斷言）；未改善拒絕替換（M）

## F10 漂移監控
- REQ-F10-01 目標/特徵分布變化（PSI、KS）、誤差變化、Rolling WAPE/MAE、方向正確率變化、季節性變化、異常變動（M）
- REQ-F10-02 可設定門檻（研究設定標示）、樣本數不足提示、單一異常不判失效（連續期數規則）（M）
- REQ-F10-03 模型更新建議（M）

## F11 模型版本與實驗管理
- REQ-F11-01 記錄 Experiment/Run ID、資料版本與 SHA、Spec/程式/特徵版本、參數、種子、範圍、指標、模型檔、時間、錯誤、適用性、啟用狀態（M）
- REQ-F11-02 儲存、重新載入（SHA 驗證）、重現、版本切換、回滾（M）
- REQ-F11-03 禁止覆寫（M）

## F12 通用化訓練引擎
- REQ-F12-01 單一管線：檢查→映射→特徵→比較→選模→驗證→預測→監控（M）
- REQ-F12-02 各序列獨立模型/參數/紀錄；不依名稱硬編碼（M）
- REQ-F12-03 至少兩份真實序列（momo、PChome）驗證；合成資料僅工程測試（M）

## F13 學習輔助
- REQ-F13-01 涵蓋指令所列 10 項主題，中文＋英文術語（M）

## F14 報告匯出
- REQ-F14-01 CSV、JSON、Markdown、HTML（M）
- REQ-F14-02 內容含資料摘要、任務、模型比較、特徵、表現、誤差與區間、自適應、限制、驗收證據、版本與重現步驟（M）

## F15 MCP/Skill/LLM 準備
- REQ-F15-01 服務函式：get_dataset_profile、list_models、get_model_metrics、run_forecast、get_prediction_interval、get_model_health、compare_models、get_experiment_summary（M）
- REQ-F15-02 輸出含模型版本、目標單位、預測時間、資料截止、誤差指標、限制；JSON 可序列化（M）
- REQ-F15-03 不正式串接 MCP/LLM（M）

## NFR
- NFR-01 繁中 UI、左側導覽、12 頁、資料集/序列切換、時間範圍、深淺主題（Streamlit 內建設定）
- NFR-02 免費本機開源；隔離環境；Windows 啟動腳本
- NFR-03 既有研究成果 SHA 不變

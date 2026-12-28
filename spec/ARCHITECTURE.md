# ARCHITECTURE｜ML-LAB-UI01 v1.0

## 1. 分層
```
app/ (Streamlit UI，僅呈現與互動，不含演算法)
  app.py                 st.navigation 左側導覽（12 頁）
  ui_common.py           共用：側邊欄資料集/序列/時間範圍、警語、圖表樣式
  pages/p01_overview.py … p12_reports.py
        │ 呼叫
        ▼
mllab/ (核心套件，UI 無關、可 pytest)
  config.py        路徑、唯讀根目錄、研究門檻設定
  adapters/
    research.py    既有工作包唯讀適配器（讀檔、SHA 交叉驗證、狀態目錄）
    datasets.py    真實資料載入（momo/PChome/NCCC/UCI），封存保留期規則
  dataset.py       Dataset 資料結構（長表 series_id, period, y, 特徵）+ SHA
  contract.py      資料契約與品質檢查（F02）
  eda.py           探索分析計算（F03）
  features.py      FeatureSpec、特徵建構、洩漏檢查（F04）
  models.py        模型註冊表、適用性、擬合/預測、診斷（F05）
  metrics.py       點預測與區間指標（F07/F08）
  backtest.py      rolling-origin 回溯、視窗比較、SelectionLock、測試期評估（F07）
  tuning.py        Optuna 調參（F06）
  intervals.py     PI01 秩規則區間（F08）
  adaptive.py      AD01 自適應方法（F09）
  monitoring.py    漂移監控（F10）
  tracking.py      SQLite + 不可覆寫批次（F11）
  engine.py        通用管線（F12）
  explain.py       學習輔助文字（F13）
  reporting.py     CSV/JSON/MD/HTML 匯出（F14）
  services.py      MCP-ready 服務函式（F15）
        │ 唯讀
        ▼
既有研究成果（prototypes/、research/ML-RESEARCH-*、data/raw）
```

## 2. 資料流（F12 管線）
`Dataset` → `contract.profile()`（ERROR 阻擋）→ `features.FeatureSpec.validate()`（洩漏阻擋）→ `backtest.run_backtest()`（驗證期、各模型）→ `backtest.select()` → `SelectionLock`（SHA、時間）→ `backtest.evaluate_test(lock)` → `intervals.calibrate/evaluate` → `monitoring.health()` → `engine.forecast_future()` → `tracking.log_run()`。

## 3. 防洩漏設計
- 回溯迴圈每一步僅將 `period < t` 的列傳入模型（`history = df[df.period < t]`），模型從未看到 t 期列。
- 外部特徵以 `lag ≥ publication_lag (≥1)` 取得；lag 0 只允許 `known_in_advance=True`（日曆類）。
- 調參函式接收的資料先截斷於 validation_start 之前（assert）；測試期評估需 SelectionLock 物件且其 data_sha 與 cutoff 相符。
- 自適應更新在預測 t 之後才讀取 y[t]（序列化迴圈＋斷言）。

## 4. 實驗儲存
- `lab_store/experiments.db`：tables `runs`、`run_metrics`、`activation_events`、`selection_locks`；只 INSERT（觸發器禁止 UPDATE/DELETE）。
- `lab_store/runs/<run_id>/`：`model.pkl`、`params.json`、`predictions.csv`、`manifest.json`（每檔 SHA）；以 `mkdir(exist_ok=False)` 與 `open('x')` 建立。
- `lab_store/uploads/<sha256>.csv`：匯入資料不可變複本。

## 5. 技術選型與理由
| 需求 | 選用 | 不選 / 理由 |
|---|---|---|
| UI | Streamlit 1.69 + Plotly 7.2 | 免費本機；內建深淺主題 |
| 統計模型 | statsmodels 0.15 | ETS/Holt-Winters/SARIMA |
| ML | scikit-learn 1.10 | Ridge/EN/RF/HistGB/GBR |
| 調參 | Optuna 5.1（TPE，seed） | — |
| 實驗管理 | SQLite + 檔案批次 | MLflow：依賴重且需伺服器概念；本機單人研究不必要 |
| 漂移 | scipy KS + 自寫 PSI | Evidently：月資料 120 點，報表框架過重 |
| Online | 自寫 RLS（遺忘因子） | River：只需一個線上線性模型，不值得新增依賴 |
| 深度學習 / TensorBoard | 不採用 | 單序列 ≤120 月，不具適用資料量 |
| 測試 | pytest 9.2 + streamlit.testing AppTest | — |

## 6. 環境
`ml-lab-ui01`（Python 3.12.16、numpy 2.5.5、pandas 3.1.2 與既有研究一致）；鎖定檔 `requirements-lock.txt`、`environment.yml`。

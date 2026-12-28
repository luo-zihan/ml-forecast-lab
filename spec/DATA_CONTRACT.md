# DATA_CONTRACT｜ML-LAB-UI01 v1.0

## 1. 標準內部格式（長表）
| 欄位 | 型態 | 必要 | 規則 |
|---|---|---|---|
| series_id | str | 是 | 公司/平台/類別/商品代碼；無則單一序列 `default` |
| period | pandas Timestamp（期間起日） | 是 | 依 frequency 正規化：M=月初、W=週一、D=日 |
| y | float | 是 | 預測目標；有限值；營收研究口徑要求 ≥ 0（負值 ERROR，除非契約允許） |
| 特徵欄 | float | 否 | 數值；每欄需宣告 publication_lag（預設 1） |

## 2. 中繼資料（DatasetMeta）
name、source、frequency（M/W/D）、season_length（12/52/7）、currency、unit_multiplier、metric_definition（口徑，例如「公司合併營收，非 GMV」）、is_synthetic、split（validation_start、test_start）、test_status（`fresh` / `previously_used` / `sealed`）、sha256（標準化 CSV 位元組）。

## 3. 檢查與嚴重度
| 檢查 | ERROR（阻擋訓練） | WARNING |
|---|---|---|
| 必要欄位 | 日期或目標未映射、無法解析 | — |
| 型態 | 目標非數值比例 > 0 | 特徵含非數值 |
| 缺漏 | 目標缺漏 | 特徵缺漏 |
| 重複 | 同 series×period 重複且數值不同 | 完全重複列 |
| 連續性 | — | 期間缺口（列出缺月，不補值） |
| 粒度 | 期間無法對應宣告週期（如月資料含多筆同月不同日） | — |
| 負值 | 目標 < 0（營收口徑） | — |
| 長度 | 序列長度 < 4 | < 2×season_length（季節模型不可用）、< 24（樹模型不可用） |
| 異常 | — | 穩健 z（MAD）> 3.5 的 MoM 變動 |
| 切分 | validation/test 起點不在資料範圍 | 驗證期 < 6 期 |

## 4. 可訓練性判斷
`trainable = 無 ERROR 且 至少一個模型適用`；輸出 per-model 適用清單。

## 5. 內建真實資料（唯讀適配）
| ID | 來源 | 期間 | 切分 | test_status |
|---|---|---|---|---|
| tw_company（momo, pchome） | TW01-02B 正規化 company_*.csv | 2016-01–2025-12 | val 2021-01、test 2024-01 | previously_used（TW01-06、PI01 已用） |
| nccc_market | TW01-02B market_train/validation | 2016-01–2023-12（2024+ 封存不讀） | val 2021-01、test 2023-01 | previously_used（2023 曾於 TW01-03 EDA 觀察） |
| uci_store | R01 monthly_sales.csv ＋ LI01 指標 | 2011-01–2011-11 | val 2011-04、test 2011-08 | previously_used |
金額口徑：momo「公司合併營收（官網仟元→TWD）」、PChome「公司月營收（百萬元→TWD）」、NCCC「聯卡中心網購刷卡金額」、UCI「正數量×正單價非取消銷售代理（GBP，非淨營收）」。皆不等同電商平台 GMV、商品銷售額或淨營收。

## 6. 匯入檔案
CSV（UTF-8/UTF-8-SIG/Big5 嘗試）或 XLSX；匯入後保存不可變複本於 `lab_store/uploads/<sha>.csv`，標記 is_synthetic 由使用者勾選（預設 False，若檔名含 synthetic 自動提示）。

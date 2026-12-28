# SERVICE_API｜ML-LAB-UI01 服務介面（MCP-ready，未串接）

模組：`mllab/services.py`，版本 `ml-lab-services/1.0`。服務註冊表：`services.SERVICES`。

設計原則：
- 每個服務都是純 Python 函式，回傳可 JSON 序列化（`allow_nan=False`）的 dict，未來可直接包成 MCP tool。
- **LLM 只負責解讀這些工具的輸出，不自行產生預測數字。**
- 本版本**未**串接小組 MCP Server、LLM API 或 Skill。

## 共同封套（每個回傳都有）

| 欄位 | 說明 |
|---|---|
| tool | 服務名稱 |
| service_version | `ml-lab-services/1.0` |
| generated_utc | 產生時間（UTC ISO-8601） |
| status | `OK`／`REFUSED`／`REJECTED`／`BLOCKED`／`ERROR` |
| lab_version | 工作台版本 |
| model_version | `模型鍵:{參數JSON}@data:資料SHA前12碼` 或 null |
| target_unit | 目標單位，例如 `TWD 元` |
| metric_definition | 金額口徑說明（例如「非 GMV」） |
| data_cutoff | 資料截止月份（YYYY-MM） |
| dataset、data_sha256 | 資料集名稱與標準化資料 SHA-256 |
| validation_metrics 等 | 依服務而定，例如 run_forecast 附驗證期 MAE／RMSE／WAPE／方向正確率，並附 forecast_time_utc |
| limitations | 限制清單（必有），例如回溯模擬、保留期已使用、SYNTHETIC、WAPE 非準確率 |

## 服務

| 名稱 | 簽章 | 用途 |
|---|---|---|
| get_dataset_profile | `(dataset)` | 資料品質與可訓練性 |
| list_models | `(dataset=None, series_id=None)` | 模型清單；給定序列時附適用性與拒絕原因 |
| get_model_metrics | `(dataset, series_id, model, params=None, phase="validation")` | 驗證期指標。`phase="test"` 一律 **REFUSED**，必須走 UI 的鎖定流程 |
| run_forecast | `(dataset, series_id, model, params=None, horizon=3)` | 未來 horizon 期點預測 |
| get_prediction_interval | `(dataset, series_id, model, params=None, horizon=3, levels=(80,90,95))` | 依 PI01 規則以驗證期殘差校準；樣本不足的等級回傳 INSUFFICIENT_CALIBRATION |
| get_model_health | `(dataset, series_id, model, params=None)` | 滾動誤差與健康狀態 |
| compare_models（函式名 `compare_models_service`） | `(dataset, series_id, models=None)` | 驗證期排行榜與選模 |
| get_experiment_summary | `(tracker=None, limit=20)` | 最近的 Run、啟用版本、鎖 |

`dataset` 可以傳 `Dataset` 物件，或內建鍵（`tw_company`、`nccc_market`、`uci_store`）。

## 範例

```python
from mllab import services
r = services.run_forecast("tw_company", "pchome", "seasonal_naive", horizon=3)
r["data_cutoff"], r["model_version"], r["forecasts"], r["limitations"]
```

測試：`tests/test_misc.py::test_services_contract`。

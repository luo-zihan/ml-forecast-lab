# ML Forecast Lab

繁體中文的本機時間序列工作台。支援資料品質檢查、特徵工程、滾動驗證、模型比較、預測區間、漂移監控及實驗版本紀錄。

## 快速開始

```powershell
conda env create -f environment.yml
conda activate ml-lab-ui01
python -m streamlit run app\app.py --server.address 127.0.0.1
```

開啟 [本機工作台](http://127.0.0.1:8501)，選擇「合成示例（月資料）」。從探索性分析查看季節性，接著到模型訓練做滾動驗證，再到報告中心匯出結果。亦可在資料管理匯入自己的 CSV 或 Excel，設定日期欄、目標欄、資料週期及驗證期起點。

## 核心測試

```powershell
python -B -m pytest -q tests/test_contract.py tests/test_features_leakage.py tests/test_tracking.py
```

此指令涵蓋合成資料的匯入契約、時間對齊和實驗紀錄。原研究重現測試需要另行取得原始研究資產。規格見 [功能規格](docs/SPEC.md) 與 [原始規格](spec/ML-LAB-UI01-SPEC-v1.0.md)。

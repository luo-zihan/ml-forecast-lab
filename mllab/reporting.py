"""Reproducible report export: CSV / JSON / Markdown / HTML (F14)."""
from __future__ import annotations

import html
import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .config import DISCLAIMERS, LAB_ROOT, LAB_VERSION, SPEC_VERSION, STORE_ROOT
from .models import SPECS
from .tracking import STATUS_BASIS_ZH


def _jsonable(o):
    if isinstance(o, pd.DataFrame):
        return o.replace({np.nan: None}).to_dict(orient="records")
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if hasattr(o, "isoformat"):
        return o.isoformat()
    return o


def build_report(pipe: dict, adaptive: Optional[dict] = None, reproduction: Optional[list] = None) -> dict:
    """Assemble a report dict from an engine.run_pipeline result."""
    sel = pipe.get("selection", {})
    lb = pipe.get("leaderboard")
    # R01 BUG-04: effective status after this run, status before it, and the basis of the judgement
    t_after = pipe["test_status"]
    t_before = pipe.get("test_status_before", t_after)
    t_basis = list(pipe.get("test_status_basis", ["declared"]))
    t_declared = (pipe.get("test_status_detail") or {}).get("declared", t_after)
    if t_after == "previously_used":
        status_limits = [DISCLAIMERS["previously_used"] if t_declared == "previously_used" else DISCLAIMERS["disclosed_in_lab"]]
    else:
        status_limits = []
    rep = {
        "title": f"ML Forecast Lab 研究報告｜{pipe['dataset']}｜{pipe['series_id']}",
        "generated_utc": datetime.now(timezone.utc).isoformat(), "lab_version": LAB_VERSION, "spec_version": SPEC_VERSION,
        "data_summary": {"dataset": pipe["dataset"], "series_id": pipe["series_id"], "data_sha256": pipe["data_sha256"],
                         "is_synthetic": pipe["is_synthetic"], "test_status": t_after,
                         "test_status_before": t_before, "test_status_basis": t_basis,
                         # R01 G1 addendum A1 (OI-4): explicit before/after semantics
                         "test_status_after": t_after,
                         "test_status_semantics": {"test_status": "after_run", "test_status_after": "after_run", "test_status_before": "before_run"},
                         "series": [s for s in pipe["profile"]["series"] if s["series_id"] == pipe["series_id"]],
                         "metric_definition": pipe["profile"]["meta"].get("metric_definition"), "currency": pipe["profile"]["meta"].get("currency"),
                         "issues": [i for i in pipe["profile"]["issues"] if i["severity"] != "INFO" and i.get("series_id") in (None, pipe["series_id"])]},
        "task": {"target": "下一期（one-step-ahead）目標值", "validation_start": pipe["profile"]["meta"].get("validation_start"),
                 "test_start": pipe["profile"]["meta"].get("test_start"), "selection_rule": sel.get("rule")},
        "steps": pipe.get("steps", []),
        "model_comparison": lb.drop(columns=[c for c in ("rank",) if c in lb.columns]) if lb is not None else None,
        "selection": sel, "lock": pipe.get("lock"),
        "features": "預設滯後特徵（lag 1–3、rolling mean/std 3、growth、月份 sin/cos；長序列另含 lag m 與年增率），相對上期尺度；僅使用 t−1 以前資料。",
        "test": {"metrics": pipe["test"]["metrics"], "warnings": pipe["test"]["warnings"], "generalization_ratio": pipe["test"].get("generalization_ratio")} if "test" in pipe else None,
        "calibration": pipe.get("calibration"), "interval_eval": pipe.get("interval_eval"),
        "health": pipe.get("health"), "future": pipe.get("future"), "adaptive": adaptive,
        "limitations": [DISCLAIMERS[k] for k in ("retro", "wape", "interval", "scope", "not_official")]
                       + status_limits
                       + ([DISCLAIMERS["synthetic"]] if pipe["is_synthetic"] else [])
                       + ["工作台在多個候選模型中選模，屬探索性比較；驗證期亦曾用於既有研究選模（TW01），選模結果可能含選擇偏誤。"],
        "acceptance_evidence": reproduction or [],
    }
    # R01 BUG-06: actual configuration, candidate pool and a runnable reproduction script (no placeholders)
    cfg = pipe.get("config")
    rep["config"] = cfg
    rep["candidate_pool"] = [k for k, _ in cfg["candidates"]] if cfg else (list(lb["model"]) if lb is not None else [])
    rep["candidate_pool_source"] = (cfg or {}).get("candidates_source", "leaderboard")
    rep["reproduce_expected"] = _expected(pipe) if cfg else None
    rep["reproduce_script"] = _reproduce_script(cfg, rep["reproduce_expected"], pipe) if cfg and cfg["dataset_source"] != "in_memory" and pipe.get("status") == "COMPLETED" else None
    rep["reproduce"] = _reproduce_steps(pipe, cfg, rep["reproduce_script"] is not None)
    return rep


def _expected(pipe: dict) -> dict:
    sel = pipe.get("selection") or {}
    return _jsonable({"status": pipe.get("status"), "selected": sel.get("selected"), "validation_wape_pct": sel.get("wape_pct"),
                      "test_wape_pct": pipe["test"]["metrics"].get("wape_pct") if "test" in pipe else None,
                      "data_sha256": pipe["data_sha256"], "code_sha256": pipe["config"]["code_sha256"],
                      "run_id": pipe.get("run_id"), "test_run_id": pipe.get("test_run_id")})


def _reproduce_steps(pipe: dict, cfg: Optional[dict], has_script: bool) -> list:
    steps = ["conda 環境：ml-lab-ui01（requirements-lock.txt）",
             f"cd research\\{LAB_ROOT.name}（或設定環境變數 ML_LAB_ROOT 指向工作台目錄）"]
    src = (cfg or {}).get("dataset_source", "in_memory")
    if src == "builtin":
        steps.append(f"資料：內建資料集 load_builtin('{cfg['dataset_key']}')，序列 {cfg['series_id']}")
    elif src == "upload":
        steps.append(f"資料：lab_store/uploads/{cfg['dataset_id']}.csv 與 {cfg['dataset_id']}.meta.json，序列 {cfg['series_id']}"
                     "（實驗庫不在預設位置時，設定環境變數 ML_LAB_STORE）")
    if has_script:
        steps.append("將下方「重現腳本」存成 reproduce.py 後執行 python reproduce.py；腳本不寫入實驗庫。"
                     "結束碼 0＝REPRODUCED（選模與 WAPE 相符）、1＝MISMATCH、2＝資料不符或不存在")
    elif pipe.get("status") != "COMPLETED":
        steps.append("管線未完成，不提供重現腳本。")
    else:
        steps.append("資料來源為記憶體中的 Dataset（未提供可對應檔案的 dataset_key），無法由檔案重建；本報告不提供重現腳本，也不宣稱可重現。")
    steps.append(f"資料 SHA-256 應為 {pipe['data_sha256']}")
    if cfg:
        steps.append(f"程式版本 code SHA-256：{cfg['code_sha256']}")
    steps.append(f"驗證期 run_id：{pipe.get('run_id') or '未記錄（管線未連接實驗庫）'}；測試期 run_id："
                 f"{pipe.get('test_run_id') or ('未記錄（管線未連接實驗庫）' if 'test' in pipe else '無（未評估測試期）')}")
    return steps


_SCRIPT = '''"""ML Forecast Lab reproduction script (R01 BUG-06), generated __GENERATED__.
Run from the workbench folder (or set ML_LAB_ROOT); set ML_LAB_STORE if lab_store is elsewhere.
Rebuilds the recorded pipeline configuration and compares the result. Never writes to the experiment store."""
import json
import os
import sys
from pathlib import Path

LAB = Path(os.environ.get("ML_LAB_ROOT", ".")).resolve()
sys.path.insert(0, str(LAB))
import pandas as pd  # noqa: E402
from mllab.config import STORE_ROOT  # noqa: E402
from mllab.dataset import Dataset, DatasetMeta  # noqa: E402
from mllab.engine import run_pipeline  # noqa: E402
from mllab.features import FeatureSpec  # noqa: E402
from mllab.tracking import code_sha256  # noqa: E402

CONFIG = json.loads(__CONFIG__)
EXPECTED = json.loads(__EXPECTED__)


def load_dataset():
    if CONFIG["dataset_source"] == "builtin":
        from mllab.adapters.datasets import load_builtin
        return load_builtin(CONFIG["dataset_key"])
    up = STORE_ROOT / "uploads"
    csv, meta = up / (CONFIG["dataset_id"] + ".csv"), up / (CONFIG["dataset_id"] + ".meta.json")
    if not (csv.exists() and meta.exists()):
        print("DATA_MISSING:", csv)
        sys.exit(2)
    return Dataset(df=pd.read_csv(csv), meta=DatasetMeta(**json.loads(meta.read_text(encoding="utf-8"))))


def close(a, b):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= 1e-9 * max(1.0, abs(b))


ds = load_dataset()
if ds.sha256() != EXPECTED["data_sha256"]:
    print("DATA_MISMATCH: data SHA-256", ds.sha256(), "!= recorded", EXPECTED["data_sha256"])
    sys.exit(2)
if code_sha256() != EXPECTED["code_sha256"]:
    print("WARNING: code SHA-256 differs from the recorded run; results may legitimately differ.")
fs = FeatureSpec.from_dict(CONFIG["feature_spec"]) if CONFIG["feature_spec"] else None
out = run_pipeline(ds, CONFIG["series_id"], [(k, p) for k, p in CONFIG["candidates"]], CONFIG["window"], fs,
                   CONFIG["horizon"], None, "reproduce", dataset_key=CONFIG["dataset_key"])
sel = out.get("selection") or {}
got = {"status": out.get("status"), "selected": sel.get("selected"), "validation_wape_pct": sel.get("wape_pct"),
       "test_wape_pct": out["test"]["metrics"].get("wape_pct") if "test" in out else None,
       "candidates": [r["model"] for _, r in out["leaderboard"].iterrows()] if "leaderboard" in out else None}
ok = (got["status"] == EXPECTED["status"] and got["selected"] == EXPECTED["selected"]
      and close(got["validation_wape_pct"], EXPECTED["validation_wape_pct"]) and close(got["test_wape_pct"], EXPECTED["test_wape_pct"]))
print(json.dumps({"result": "REPRODUCED" if ok else "MISMATCH", "expected": EXPECTED, "got": got}, ensure_ascii=False, indent=1))
sys.exit(0 if ok else 1)
'''


def _reproduce_script(cfg: dict, expected: dict, pipe: dict) -> str:
    return (_SCRIPT.replace("__GENERATED__", datetime.now(timezone.utc).isoformat())
            .replace("__CONFIG__", repr(json.dumps(_jsonable(cfg), sort_keys=True)))
            .replace("__EXPECTED__", repr(json.dumps(expected, sort_keys=True))))


def to_json(rep: dict) -> str:
    return json.dumps(_jsonable(rep), ensure_ascii=False, indent=2, allow_nan=False)


def _md_table(df: pd.DataFrame, cols=None, n=40) -> str:
    if df is None or len(df) == 0:
        return "_（無資料）_\n"
    d = df[cols] if cols else df
    d = d.head(n).copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else (f"{v:,.2f}" if abs(v) >= 100 else f"{v:.4g}"))
    head = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n"
    return head + "".join("| " + " | ".join("" if (isinstance(v, float) and pd.isna(v)) else str(v).replace("|", "/") for v in row) + " |\n" for row in d.itertuples(index=False))


def to_markdown(rep: dict) -> str:
    s = rep["selection"] or {}
    md = [f"# {rep['title']}", f"產生時間（UTC）：{rep['generated_utc']}｜工作台 {rep['lab_version']}｜{rep['spec_version']}", ""]
    ds = rep["data_summary"]
    md += ["## 1. 資料摘要", f"- 資料集：{ds['dataset']}｜序列：{ds['series_id']}｜幣別：{ds['currency']}",
           f"- 口徑：{ds['metric_definition']}", f"- 資料 SHA-256：`{ds['data_sha256']}`",
           f"- 合成資料：{'是（SYNTHETIC，僅工程測試）' if ds['is_synthetic'] else '否'}｜測試期狀態：{ds['test_status']}"
           f"（本次執行後）；評估前：{ds.get('test_status_before', ds['test_status'])}（本次執行前）"
           f"；依據：{'＋'.join(STATUS_BASIS_ZH.get(b, b) for b in ds.get('test_status_basis', ['declared']))}"
           + ("｜本次為此資料版本測試期的首次評估" if ds.get("test_status_before") == "fresh" and "this_run" in ds.get("test_status_basis", []) else "")]
    if ds["series"]:
        md.append(_md_table(pd.DataFrame(ds["series"])))
    if ds["issues"]:
        md += ["資料品質提醒："] + [f"- [{i['severity']}] {i['message']}" for i in ds["issues"]]
    t = rep["task"]
    md += ["", "## 2. 預測任務", f"- 目標：{t['target']}；驗證期起：{t['validation_start']}；測試期起：{t['test_start']}", f"- 選模規則：{t['selection_rule']}", "",
           "## 3. 執行步驟", _md_table(pd.DataFrame(rep["steps"])), "## 4. 特徵工程", rep["features"], "",
           "## 5. 模型比較（驗證期）", _md_table(rep["model_comparison"], [c for c in ("model", "name", "family", "status", "n", "mae", "rmse", "wape_pct", "mape_pct", "bias", "direction_acc_pct", "fit_seconds", "reason") if rep["model_comparison"] is not None and c in rep["model_comparison"].columns]),
           f"- 選出：**{s.get('selected')}**（驗證 WAPE {s.get('wape_pct', float('nan')):.2f}%）；最佳基準：{s.get('best_baseline')}（{s.get('best_baseline_wape_pct', float('nan')):.2f}%）；是否優於基準：{s.get('beats_baseline')}",
           f"- 鎖定：`{(rep['lock'] or {}).get('lock_id')}`（{(rep['lock'] or {}).get('created_utc')}）",
           f"- 候選模型池（本次實際使用，{len(rep.get('candidate_pool') or [])} 個；來源："
           f"{ {'caller': '呼叫端指定', 'engine_default': '引擎預設 FAST_DEFAULT', 'leaderboard': '依模型比較表'}.get(rep.get('candidate_pool_source'), rep.get('candidate_pool_source')) }）："
           f"{', '.join(rep.get('candidate_pool') or [])}", ""]
    md += ["## 6. 預測表現（測試期，鎖定後一次）"]
    if rep["test"]:
        m = rep["test"]["metrics"]
        md += [f"- n={m.get('n')}｜MAE={m.get('mae'):,.2f}｜RMSE={m.get('rmse'):,.2f}｜WAPE={m.get('wape_pct'):.2f}%｜Bias={m.get('bias'):,.2f}｜方向正確率={m.get('direction_acc_pct') or 0:.1f}%"]
        md += [f"- ⚠ {w}" for w in rep["test"]["warnings"]]
    else:
        md.append("_未設定測試期_")
    md += ["", "## 7. 誤差及預測區間", _md_table(pd.DataFrame(rep["calibration"] or [])), _md_table(rep["interval_eval"]) if rep["interval_eval"] is not None else "",
           "## 8. 監控", f"- {(rep['health'] or {}).get('status_zh')}：{(rep['health'] or {}).get('recommendation')}", "",
           "## 9. 未來預測", _md_table(rep["future"]), "## 10. 自適應學習結果"]
    if rep["adaptive"]:
        md.append(_md_table(pd.DataFrame(rep["adaptive"])))
    else:
        md.append("_本報告未包含自適應實驗（見 ML-RESEARCH-AD01）_")
    md += ["", "## 11. 限制"] + [f"- {x}" for x in rep["limitations"]]
    md += ["", "## 12. 驗收證據"] + ([f"- {x}" for x in rep["acceptance_evidence"]] or ["- 見 docs/TEST_REPORT.md"])
    md += ["", "## 13. 模型版本與可重現步驟"] + [f"{i+1}. {x}" for i, x in enumerate(rep["reproduce"])]
    if rep.get("reproduce_script"):
        md += ["", "重現腳本（reproduce.py）：", "", "```python", rep["reproduce_script"].rstrip("\n"), "```"]
    return "\n".join(md) + "\n"


def to_html(rep: dict, figure_html: str = "") -> str:
    md = to_markdown(rep)
    body = []
    in_table = False
    in_code = False
    for line in md.splitlines():
        if line.startswith("```"):                 # R01 BUG-06: fenced code (reproduction script) -> <pre><code>
            if in_table:
                body.append("</table>")
                in_table = False
            body.append("</code></pre>" if in_code else "<pre><code>")
            in_code = not in_code
            continue
        if in_code:
            body.append(html.escape(line) + "\n")
            continue
        if line.startswith("|"):
            cells = [html.escape(c.strip()) for c in line.strip("|").split("|")]
            if set("".join(cells)) <= {"-"}:
                continue
            if not in_table:
                body.append("<table>")
                in_table = True
                body.append("<tr>" + "".join(f"<th>{c}</th>" for c in cells) + "</tr>")
            else:
                body.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
            continue
        if in_table:
            body.append("</table>")
            in_table = False
        if line.startswith("# "):
            body.append(f"<h1>{html.escape(line[2:])}</h1>")
        elif line.startswith("## "):
            body.append(f"<h2>{html.escape(line[3:])}</h2>")
        elif line.startswith("- "):
            body.append(f"<li>{html.escape(line[2:]).replace('**', '')}</li>")
        elif line.strip():
            body.append(f"<p>{html.escape(line).replace('**', '')}</p>")
    if in_table:
        body.append("</table>")
    css = ("body{font-family:'Microsoft JhengHei','Noto Sans TC',sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#1f2937}"
           "table{border-collapse:collapse;margin:8px 0;font-size:13px}td,th{border:1px solid #d1d5db;padding:3px 6px;text-align:right}"
           "th{background:#f3f4f6}h2{border-bottom:2px solid #2563eb;padding-bottom:4px;margin-top:28px}"
           "@media (prefers-color-scheme: dark){body{background:#111827;color:#e5e7eb}th{background:#1f2937}td,th{border-color:#374151}}")
    return f"<!DOCTYPE html><html lang='zh-Hant'><head><meta charset='utf-8'><title>{html.escape(rep['title'])}</title><style>{css}</style></head><body>{''.join(body)}{figure_html}</body></html>"


def to_csv_zip(rep: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("model_comparison", "interval_eval", "future"):
            df = rep.get(name)
            if df is not None and len(df):
                z.writestr(f"{name}.csv", df.to_csv(index=False))
        if rep.get("calibration"):
            z.writestr("calibration.csv", pd.DataFrame(rep["calibration"]).to_csv(index=False))
        z.writestr("steps.csv", pd.DataFrame(rep["steps"]).to_csv(index=False))
    return buf.getvalue()


def export_all(rep: dict, out_dir: Optional[Path] = None, figure_html: str = "") -> dict:
    """Write all formats into a new immutable export folder."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    d = Path(out_dir or (STORE_ROOT / "exports")) / stamp
    d.mkdir(parents=True, exist_ok=False)
    files = {"report.json": to_json(rep).encode("utf-8"), "report.md": to_markdown(rep).encode("utf-8"),
             "report.html": to_html(rep, figure_html).encode("utf-8"), "tables_csv.zip": to_csv_zip(rep)}
    for n, b in files.items():
        with open(d / n, "xb") as f:
            f.write(b)
    return {"folder": str(d), "files": list(files)}

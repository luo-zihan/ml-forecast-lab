"""Integrity check of pre-existing research artifacts against the G0 SHA-256 baseline (NFR-03)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from .config import LAB_ROOT, PROJECT_ROOT

BASELINE = LAB_ROOT / "evidence" / "g0" / "baseline_sha256.txt"


def verify(baseline: Path = BASELINE) -> pd.DataFrame:
    rows = []
    for line in Path(baseline).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        h, path = line.split(maxsplit=1)
        path = path.lstrip("*")
        p = PROJECT_ROOT / path
        if not p.exists():
            rows.append({"path": path, "result": "MISSING"})
            continue
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        rows.append({"path": path, "result": "UNCHANGED" if got == h else "MODIFIED"})
    return pd.DataFrame(rows)


def summary(baseline: Path = BASELINE) -> dict:
    df = verify(baseline)
    return {"files": int(len(df)), "unchanged": int((df["result"] == "UNCHANGED").sum()),
            "modified": df[df["result"] == "MODIFIED"]["path"].tolist(), "missing": df[df["result"] == "MISSING"]["path"].tolist(),
            "pass": bool((df["result"] == "UNCHANGED").all())}

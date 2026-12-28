import os
import sys
import tempfile
from pathlib import Path

# Isolated store for every test session (never touches lab_store/)
_TMP = tempfile.mkdtemp(prefix="mllab_test_store_")
os.environ["ML_LAB_STORE"] = _TMP
LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
sys.path.insert(0, str(LAB / "app"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from mllab.dataset import Dataset, DatasetMeta  # noqa: E402


def make_synth(n=96, series=("s1", "s2"), seed=0, start="2015-01-01", with_exog=False, val="2020-01-01", test="2022-01-01"):
    """SYNTHETIC monthly data for engineering tests only."""
    rng = np.random.default_rng(seed)
    rows = []
    for j, s in enumerate(series):
        t = np.arange(n)
        level = 1000 * (j + 1) * (1 + 0.01 * t) * (1 + 0.15 * np.sin(2 * np.pi * t / 12)) * np.exp(rng.normal(0, 0.03, n))
        for i, p in enumerate(pd.date_range(start, periods=n, freq="MS")):
            r = {"series_id": s, "period": p, "y": float(level[i])}
            if with_exog:
                r["ex1"] = float(level[i] * 0.3 + rng.normal(0, 5))
            rows.append(r)
    meta = DatasetMeta(name="synthetic", is_synthetic=True, validation_start=val, test_start=test, currency="XXX", dataset_id="synth")
    if with_exog:
        meta.feature_pub_lags = {"ex1": 1}
    return Dataset(df=pd.DataFrame(rows), meta=meta)


@pytest.fixture
def synth():
    return make_synth()


@pytest.fixture(scope="session")
def tw():
    from mllab.adapters.datasets import available_builtins, load_tw_company
    if "tw_company" not in available_builtins():
        pytest.skip("Original TW01 research assets not supplied")
    return load_tw_company(include_nccc=False)


@pytest.fixture(scope="session")
def uci():
    from mllab.adapters.datasets import available_builtins, load_uci_store
    if "uci_store" not in available_builtins():
        pytest.skip("Original UCI research assets not supplied")
    return load_uci_store()


@pytest.fixture
def tracker(tmp_path):
    from mllab.tracking import Tracker
    return Tracker(tmp_path / "store")

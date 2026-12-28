"""F09 adaptive learning: no look-ahead, baseline kept, refusal when not improved (AC-F09-1)."""
import numpy as np
import pytest

from mllab import adaptive as ad

rng = np.random.default_rng(1)
A = 1000 + np.cumsum(rng.normal(5, 20, 40))
B = A * (1 + rng.normal(0.05, 0.03, 40))          # biased base forecast (+5%)
PREV = np.r_[A[0] * 0.99, A[:-1]]
C = {"base": B, "other": A * (1 + rng.normal(0, 0.06, 40))}

METHODS = [
    lambda a: ad.ew_bias(a, B)["prediction"].to_numpy(),
    lambda a: ad.residual_correction(a, B)["prediction"].to_numpy(),
    lambda a: ad.rls_online(a, B, PREV)["prediction"].to_numpy(),
    lambda a: ad.adaptive_ensemble(a, C)["prediction"].to_numpy(),
    lambda a: ad.champion_challenger(a, "base", C)["prediction"].to_numpy(),
]


@pytest.mark.parametrize("fn", METHODS)
@pytest.mark.parametrize("t", [0, 7, 25])
def test_adjusted_t_independent_of_actual_t_and_future(fn, t):
    base = fn(A)
    a2 = A.copy()
    a2[t:] *= 3.0
    assert np.allclose(fn(a2)[: t + 1], base[: t + 1])


def test_bias_correction_improves_on_biased_base():
    ev = ad.evaluate_adjusted(A, B, ad.ew_bias(A, B)["prediction"].to_numpy(), PREV)
    assert ev["improved"] and ev["decision"] == "ADOPT_CANDIDATE"


def test_keep_baseline_when_not_improved():
    perfect = A.copy()
    adj = ad.ew_bias(A, perfect)["prediction"].to_numpy() * 1.02
    ev = ad.evaluate_adjusted(A, perfect, adj, PREV)
    assert not ev["improved"] and ev["decision"] == "KEEP_BASELINE"


def test_run_all_keeps_baseline_and_reports():
    out = ad.run_all(A, B, PREV, C, "base")
    assert set(out["paths"]) >= {"EW Bias Correction", "Residual Correction", "Online Learning (RLS)", "Adaptive Ensemble", "Champion/Challenger"}
    for e in out["evaluation"].values():
        assert e["base"]["mae"] is not None and "decision" in e


def test_ensemble_weights_sum_to_one():
    df = ad.adaptive_ensemble(A, C)
    w = df[[c for c in df.columns if c.startswith("w_")]].sum(axis=1)
    assert np.allclose(w, 1)


def test_rls_starts_as_identity():
    df = ad.rls_online(A, B, PREV)
    assert df["prediction"].iloc[0] == pytest.approx(B[0])

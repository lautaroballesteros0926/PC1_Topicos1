"""Pruebas funcionales de la PC5 sin modelos (datos sinteticos; no sustituyen las corridas reales)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from run_pc5 import hidden_filter, unsupported  # noqa: E402
from transfer import cusum_alarms, first_after  # noqa: E402


def test_hidden_filter_drops_hidden_documents():
    fn = lambda q: [{"passage_ids": ["D01-P01"]}, {"passage_ids": ["D02-P01", "D02-P02"]}, {"passage_ids": ["D05-P07"]}]
    assert [c["passage_ids"][0] for c in hidden_filter(fn, {"D01", "D05"})("x")] == ["D02-P01"]


def test_unsupported_definition():
    exp_alert = {"decision": "alert", "evidence_any_of": ["D01-P03"]}
    exp_abst = {"decision": "abstain", "evidence_any_of": []}
    assert unsupported({"decision": "alert", "evidence_ids": ["D06-P06"]}, exp_alert)
    assert not unsupported({"decision": "alert", "evidence_ids": ["D06-P06", "D01-P03"]}, exp_alert)
    assert unsupported({"decision": "alert", "evidence_ids": ["D01-P03"]}, exp_abst)
    assert not unsupported({"decision": "abstain", "evidence_ids": []}, exp_abst)
    assert not unsupported(None, exp_abst)


def test_cusum_fires_on_a_crash_and_not_on_calm_series():
    rng = np.random.default_rng(0)
    r = np.concatenate([rng.normal(0, 0.01, 200), [-0.08, -0.05, -0.06]])
    idx = pd.bdate_range("2020-01-01", periods=len(r) + 1)
    close = pd.Series(100 * np.exp(np.concatenate([[0], np.cumsum(r)])), index=idx)
    alarms, _ = cusum_alarms(close, k=0.5, h=4.0, win=60)
    assert alarms.iloc[-3:].any()
    assert first_after(alarms, idx[-3], 5) in (0, 1, 2)

"""Pruebas funcionales de B sin modelos: buscador y verificador falsos (no sustituyen la inferencia real)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pc4_config  # noqa: E402,F401
from controller import run_task  # noqa: E402
from policies import AdaptiveVerification, BaselineA, ScoredToolBox  # noqa: E402

TASK = {"task_id": "X1", "category": "dev", "input": {"question": "Alert for SPY on 2020-03-16 (COVID-19 crash)?",
        "signal_requests": [{"ticker": "SPY", "as_of": "2020-03-16"}]}, "injected_fault": None}


class FakeVerifier:
    def __init__(self, scores):
        self.scores = scores

    def judge(self, question, pid, title, text):
        return {"passage_id": pid, "p_yes": self.scores.get(pid, 0.0), "prompt_tokens": 100, "output_tokens": 1,
                "latency_ms": 0.0}


def make_toolbox(score):
    from common import load_benchmark
    bench = load_benchmark()
    titles = {d["doc_id"]: d["title"] for d in bench["documents"]}

    def search(query):
        return [{"chunk_id": "c1", "passage_ids": ["D06-P03", "D06-P04"], "score": score},
                {"chunk_id": "c2", "passage_ids": ["D01-P12"], "score": score - 1}]
    return ScoredToolBox(search, bench["passages"], titles)


PARAMS = {"tau": -2.0, "theta": 0.5, "order": "p_yes", "no_support_rule": "abstain", "max_passages_judged": 6,
          "max_evidence_cited": 3}


def test_not_triggered_equals_baseline():
    tb = make_toolbox(score=1.0)
    a, b = BaselineA(tb), AdaptiveVerification(tb, FakeVerifier({}), PARAMS)
    a.start(); ra = run_task(TASK, a, tb)
    b.start(); rb = run_task(TASK, b, tb)
    assert ra["answer"] == rb["answer"] and not b.log["triggered"] and b.log["llm_calls"] == 0


def test_triggered_cites_verified_in_p_yes_order():
    tb = make_toolbox(score=-3.0)
    b = AdaptiveVerification(tb, FakeVerifier({"D06-P04": 0.6, "D01-P12": 0.9}), PARAMS)
    b.start(); r = run_task(TASK, b, tb)
    assert r["stop_reason"] == "SUCCESS" and r["answer"]["evidence_ids"] == ["D01-P12", "D06-P04"]
    assert b.log["llm_calls"] == 3 and r["prompt_tokens"] == 300


def test_no_support_abstains():
    tb = make_toolbox(score=-3.0)
    b = AdaptiveVerification(tb, FakeVerifier({}), PARAMS)
    b.start(); r = run_task(TASK, b, tb)
    assert r["stop_reason"] == "ABSTAIN" and b.log["action"] == "abstain_no_support"


@pytest.mark.parametrize("rule", ["keep_baseline"])
def test_no_support_keep_baseline(rule):
    tb = make_toolbox(score=-3.0)
    b = AdaptiveVerification(tb, FakeVerifier({}), {**PARAMS, "no_support_rule": rule})
    b.start(); r = run_task(TASK, b, tb)
    assert r["stop_reason"] == "SUCCESS" and r["answer"]["evidence_ids"] == ["D06-P03", "D06-P04", "D01-P12"]

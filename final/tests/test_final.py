"""Pruebas funcionales del examen final, sin modelos (los datos sinteticos no son resultados de desempeno)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import final_config as C  # noqa: E402
from analyze import bootstrap, score, unsupported_workflow, utility  # noqa: E402
from conditions import parse_answer  # noqa: E402

TASKS = {t["task_id"]: t for t in C.read_jsonl(C.TASKS_FILE)}


def test_task_set_meets_the_exam_requirements():
    new = [t for t in TASKS.values() if t["tipo"] == "nueva"]
    assert len(TASKS) == 12 and len(new) >= 8
    for key in ("dificil", "requiere_abstencion"):
        assert sum(t[key] for t in TASKS.values()) >= 3 and sum(t[key] for t in new) >= 2
    for comp in ("reranker", "fusion_hibrida"):
        assert sum(comp in t["sensible_a"] for t in TASKS.values()) >= 3
    rel = [TASKS[i] for i in C.RELIABILITY_TASKS]
    assert len(rel) == 6 and sum(t["tipo"] == "nueva" for t in rel) >= 4


def test_new_tasks_do_not_repeat_previous_asset_date_pairs():
    old = set()
    for f in ("pc3/data/tasks.jsonl", "pc3/data/dev_tasks.jsonl", "pc4/data/dev_tasks.jsonl", "pc4/data/test_tasks.jsonl", "pc5/data/cases.jsonl"):
        old |= {(r["ticker"], r["as_of"]) for t in C.read_jsonl(C.REPO / f) for r in t["input"]["signal_requests"]}
    for t in TASKS.values():
        if t["tipo"] == "nueva":
            assert not {(r["ticker"], r["as_of"]) for r in t["input"]["signal_requests"]} & old, t["task_id"]


def test_parse_answer():
    a = parse_answer("DECISION: NO_ALERT; SEVERITY: low. Calm [D05-P04].")
    assert a == {"decision": "no_alert", "severity": "low", "evidence_ids": ["D05-P04"]}
    assert parse_answer("INSUFFICIENT EVIDENCE")["decision"] == "abstain"
    assert parse_answer("The market fell.")["decision"] is None
    assert parse_answer("DECISION: ALERT, NO_ALERT or ABSTAIN\nSEVERITY: low")["decision"] is None     # copia las opciones
    assert parse_answer("**DECISION: ALERT**\n**SEVERITY: high**") == {"decision": "alert", "severity": "high", "evidence_ids": []}


def test_score_requires_evidence_and_flags_unsupported_alerts():
    t = TASKS["N01"]
    base = {"condition": "S0", "stop_reason": "SUCCESS"}
    ans = {"decision": "alert", "ticker": "SPY", "as_of": "2020-03-09", "severity": "high"}
    good, bad = {**base, "answer": {**ans, "evidence_ids": ["D01-P07"]}}, {**base, "answer": {**ans, "evidence_ids": ["D07-P01"]}}
    assert score(t, good)["exito"] and not unsupported_workflow(t, good)
    assert not score(t, bad)["exito"] and unsupported_workflow(t, bad)
    assert unsupported_workflow(TASKS["N07"], good)


def test_bootstrap_is_paired_reproducible_and_degenerate_when_differences_are_equal():
    d = np.array([1, 0, 0, 1, -1, 1, 0, 1.0])
    assert bootstrap(d) == bootstrap(d)
    b = bootstrap(np.ones(8))
    assert b["p2_5"] == b["p97_5"] == 1.0
    assert abs(utility(0.8, 2.1, 2.0, 0.05) - 0.7475) < 1e-9          # reproduce U_A de la PC4

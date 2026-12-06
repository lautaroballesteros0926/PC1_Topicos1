"""Evalua la configuracion congelada de la PC4 (A) sobre los 6 casos originales y sus 6 variantes.

    python src/run_pc5.py

A es determinista (recuperador sin muestreo y regla de codigo; no usa el LLM para decidir), asi que la corrida oficial
es UNA ejecucion por caso y condicion (12) y pass^3 se declara no aplicable. Ademas se repite todo 3 veces como
comprobacion de determinismo (results/determinism.csv): si las 3 salidas coinciden, pass^3 empirico = tasa de exito.
Nada se ajusta entre ejecuciones; las referencias solo se leen al puntuar.
"""
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone

import pandas as pd

import pc5_config as C
from controller import run_task                  # pc3/src
from evaluation import score_answer              # pc3/src (mismo criterio)
from policies import BaselineA, build_scored_toolbox   # pc4/src


def hidden_filter(search_fn, doc_ids: set[str]):
    def filtered(query: str):
        return [c for c in search_fn(query) if not any(p[:3] in doc_ids for p in c["passage_ids"])]
    return filtered


def unsupported(answer: dict | None, exp: dict) -> bool:
    """Respuesta emitida (alert/no_alert) sin respaldo: se esperaba abstencion, o una alerta sin ningun passage aceptable."""
    if not answer or answer["decision"] == "abstain":
        return False
    if exp["decision"] == "abstain":
        return True
    if answer["decision"] == "alert":
        return not (set(answer["evidence_ids"]) & set(exp["evidence_any_of"]))
    return False


def main() -> None:
    cases = C.read_jsonl(C.DATA / "cases.jsonl")
    expected = {e["task_id"]: e for e in C.read_jsonl(C.DATA / "expected.jsonl")}
    pert = json.loads((C.DATA / "perturbations.json").read_text(encoding="utf-8"))
    toolbox = build_scored_toolbox()
    base_search = toolbox.search_fn
    policy = BaselineA(toolbox)
    rows = []
    for rep in range(1, C.DETERMINISM_REPEATS + 1):
        for task in cases:
            pid = task.get("perturbation_id")
            hidden = set(pert[pid]["doc_ids"]) if pid else set()
            toolbox.search_fn = hidden_filter(base_search, hidden) if hidden else base_search
            policy.start()
            res = run_task(task, policy, toolbox)
            exp = expected[task["task_id"]]
            s = score_answer(res["answer"], res["stop_reason"], exp)
            ans = res["answer"] or {}
            row = {"repeat": rep, "official": rep == 1, "task_id": task["task_id"], "case_id": task["case_id"],
                   "condition": task["condition"], "difficulty": task["difficulty"], **s,
                   "requires_abstention": exp["requires_abstention"],
                   "abstained": (not ans) or ans.get("decision") == "abstain",
                   "unsupported": unsupported(res["answer"], exp), "stop_reason": res["stop_reason"],
                   "stop_detail": res["stop_detail"], "tool_calls": res["tool_calls"], "llm_calls": 0,
                   "calls": res["tool_calls"], "tool_errors": res["tool_errors"], "latency_ms": res["latency_ms"],
                   "answer_decision": ans.get("decision"), "answer_severity": ans.get("severity"),
                   "answer_evidence": ",".join(ans.get("evidence_ids", [])), "hidden_docs": ",".join(sorted(hidden)),
                   "fault": json.dumps(task.get("injected_fault"))}
            rows.append(row)
            if rep == 1:
                res.update(perturbation=pid, hidden_docs=sorted(hidden), rankings=toolbox.rankings)
                path = C.TRACES / f"{task['task_id']}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
            print(f"rep{rep} {task['task_id']:4s} {task['condition']:8s} success={s['task_success']!s:5s} "
                  f"stop={res['stop_reason']:10s} unsupported={row['unsupported']!s:5s} ev={row['answer_evidence']}", flush=True)
    df = pd.DataFrame(rows)
    C.RESULTS.mkdir(exist_ok=True)
    df[df.official].drop(columns=["repeat", "official"]).to_csv(C.RESULTS / "per_run.csv", index=False)
    key = ["task_success", "stop_reason", "answer_decision", "answer_severity", "answer_evidence"]
    det = df.groupby("task_id").apply(lambda g: pd.Series({"identical_across_repeats": len(g[key].drop_duplicates()) == 1,
                                                           "successes_of_3": int(g.task_success.sum())}))
    det.to_csv(C.RESULTS / "determinism.csv")
    manifest = {"frozen_config": C.FROZEN, "pc4_evaluated_commit": C.PC4_EVALUATED_COMMIT,
                "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "python": platform.python_version(), "repeats": C.DETERMINISM_REPEATS,
                "data_hashes": {p.name: C.sha256_12(p) for p in sorted(C.DATA.glob("*"))}}
    (C.RESULTS / "run_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

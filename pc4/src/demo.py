"""Demostracion para la defensa: ejecuta A y B en vivo sobre una tarea y muestra la traza paso a paso.

    python src/demo.py            # T01: el unico caso de prueba donde B se activa
    python src/demo.py T04        # un fallo de A que B no ve (s_max por encima de tau)

Usa los mismos modelos, herramientas, controlador y parametros congelados que la corrida de prueba.
"""
from __future__ import annotations

import json
import sys

import pc4_config as C
from controller import run_task
from evaluation import score_answer
from policies import AdaptiveVerification, BaselineA, build_scored_toolbox
from verifier import QwenVerifier


def show(res: dict, log: dict) -> None:
    for st in res["trace"]:
        obs = st.get("observation") or {}
        if "passage_ids" in obs:
            obs = {"passage_ids": obs["passage_ids"]}
        print(f"  paso {st['step']}: {st['selected_tool']:15s} {json.dumps(st['arguments'], ensure_ascii=False)[:90]}")
        if obs:
            print(f"           -> {json.dumps(obs, ensure_ascii=False)[:120]}")
    print(f"  s_max = {log.get('s_max')}  disparo = {log['triggered']}  inferencias LLM = {log['llm_calls']}")
    for j in log["judgments"]:
        print(f"     Qwen p(Yes) {j['passage_id']} = {j['p_yes']}")
    a = res["answer"] or {}
    print(f"  final: {res['stop_reason']} {a.get('decision')} {a.get('ticker')} {a.get('as_of')} {a.get('severity')} "
          f"evidencia={a.get('evidence_ids')}  ({res['latency_ms']:.0f} ms, {res['tool_calls'] + log['llm_calls']} llamadas)")


def main() -> None:
    tid = sys.argv[1] if len(sys.argv) > 1 else "T01"
    task = next(t for t in C.read_jsonl(C.DATA / "test_tasks.jsonl") + C.read_jsonl(C.DATA / "dev_tasks.jsonl")
                if t["task_id"] == tid)
    print(f"{tid}: {task['input']['question']}\n")
    toolbox = build_scored_toolbox()
    params = C.load_verify_params()
    for policy in (BaselineA(toolbox), AdaptiveVerification(toolbox, QwenVerifier(), params)):
        policy.start()
        res = run_task(task, policy, toolbox)
        print(f"== {policy.name}")
        show(res, policy.log)
        exp = {e["task_id"]: e for e in C.read_jsonl(C.DATA / "test_expected.jsonl") + C.read_jsonl(C.DATA / "dev_expected.jsonl")}
        print(f"  exito segun la referencia: {score_answer(res['answer'], res['stop_reason'], exp[tid])['task_success']}\n")


if __name__ == "__main__":
    main()

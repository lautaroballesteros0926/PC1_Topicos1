"""Demostracion para la defensa: ejecuta UNA tarea y condicion en vivo y muestra configuracion, evidencia, acciones y respuesta.

    python src/demo.py --task N01                          # S0 con la configuracion registrada
    python src/demo.py --task N01 --condition A1           # sin el Cross-Encoder
    python src/demo.py --task N01 --top-k 1 --cited 1      # modificacion temporal: top-k y numero de citas
    python src/demo.py --task N01 --max-steps 2            # modificacion temporal: criterio de parada
    python src/demo.py --task N01 --condition B1           # RAG del parcial con Qwen (mas lento)
    python src/demo.py --question "..." --ticker SPY --as-of 2020-03-20    # tarea propuesta por el docente

No escribe en results/ ni cambia archivos: las modificaciones viven solo en esta ejecucion.
"""
from __future__ import annotations

import argparse
import dataclasses
import json

import final_config as C
from policies import BaselineA


def modified_policy(top_k: int, cited: int):
    class Demo(BaselineA):
        def decide(self, view):
            out = super().decide(view)
            d = out["decision"]
            if d["action"] == "search_evidence":
                d["arguments"]["top_k"] = top_k
            elif d["action"] == "finish" and d["arguments"]["decision"] == "alert":
                d["arguments"]["evidence_ids"] = view["seen_passages"][:cited]
            return out
    return Demo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="N01")
    ap.add_argument("--condition", choices=C.CONDITIONS, default="S0")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--cited", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=C.LIMITS.max_steps)
    ap.add_argument("--question"); ap.add_argument("--ticker"); ap.add_argument("--as-of")
    a = ap.parse_args()

    ref = None
    if a.question:
        tid, inp = "LIBRE", {"question": a.question, "signal_requests": [{"ticker": a.ticker, "as_of": a.as_of}]}
    else:
        t = next(t for t in C.read_jsonl(C.TASKS_FILE) if t["task_id"] == a.task)
        tid, inp, ref = t["task_id"], t["input"], t
    C.LIMITS = dataclasses.replace(C.LIMITS, max_steps=a.max_steps)
    import controller
    controller.run_task.__defaults__ = (C.LIMITS,) + controller.run_task.__defaults__[1:]
    from conditions import System
    sys_ = System()
    sys_.warmup()
    print(f"CONFIGURACION  condicion={a.condition}  top_k={a.top_k}  citas={a.cited}  max_steps={a.max_steps}")
    print(f"ENTRADA        {tid}: {inp['question']}\n               {inp['signal_requests']}\n")
    res = sys_.run(a.condition, tid, inp, policy=modified_policy(a.top_k, a.cited))
    if a.condition in ("S0", "A1", "A2"):
        for st in res["trace"]:
            print(f"paso {st['step']}: {st['selected_tool']}  {json.dumps(st['arguments'], ensure_ascii=False)[:150]}")
            if st.get("observation"):
                print("        ->", json.dumps(st["observation"], ensure_ascii=False)[:230])
    print("\nEVIDENCIA VISTA")
    for p in res["seen_passages"]:
        print(f"  {p}  {sys_.titles[p[:3]][:48]:48s} | {sys_.passages[p][:95]}...")
    print("\nRESPUESTA     ", res["answer_text"] or json.dumps(res["answer"], ensure_ascii=False))
    print("PARADA        ", res["stop_reason"], res["stop_detail"], f"| {res['latency_ms']:.0f} ms |", res["counters"], "\nETAPAS (ms)   ", res["retrieval_stage_ms"])
    if ref:
        from analyze import score
        print("REFERENCIA    ", {k: ref["referencia"][k] for k in ("decision", "severity", "evidencia_aceptable")}, "-> exito:", score(ref, res)["exito"])


if __name__ == "__main__":
    main()

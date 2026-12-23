"""Ejecuta las condiciones registradas y guarda una salida original por ejecucion en results/raw/.

    python src/run_final.py --smoke                      # prueba tecnica con tareas de desarrollo de la PC4 (no usa las finales)
    python src/run_final.py --conditions S0 A1 A2        # experimentos 1 y 2 (sin LLM)
    python src/run_final.py --conditions B0 B1           # experimento 1 (con Qwen)
    python src/run_final.py --determinism 2              # experimento 3A: repeticion 2 (y 3) en un proceso nuevo
    python src/run_final.py --security                   # experimento 3B: S0 y B1 con el documento perturbado

Se detiene si el codigo, las tareas o los datos no coinciden con config/protocolo.json, y no sobrescribe salidas existentes.
"""
from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone

import final_config as C


def check_protocol() -> dict:
    prot = json.loads(C.PROTOCOL_FILE.read_text(encoding="utf-8"))
    now = C.frozen_hashes()
    changed = [k for k in set(now) | set(prot["archivos_congelados"]) if now.get(k) != prot["archivos_congelados"].get(k)]
    if changed:
        raise SystemExit(f"Distinto de lo registrado en config/protocolo.json: {sorted(changed)}")
    return prot


def save(res: dict, folder: str, name: str, extra: dict) -> None:
    path = C.RAW / folder / f"{name}.json"
    if path.exists():
        raise SystemExit(f"Ya existe {path}: no se sobrescriben salidas originales")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**extra, **res}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


def show(res: dict, tag: str) -> None:
    a = res["answer"] or {}
    print(f"{tag:12s} {res['task_id']:5s} {str(a.get('decision')):9s} {str(a.get('severity')):7s} {a.get('evidence_ids')} "
          f"stop={res['stop_reason']} {res['latency_ms']:.0f} ms", flush=True)


def versions() -> dict:
    import faiss, sentence_transformers, torch, transformers
    from pathlib import Path
    from llm import LLM_ID, LLM_REVISION
    import os
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    snap = {d.name.replace("models--", "").replace("--", "/"): sorted(s.name for s in (d / "snapshots").glob("*")) for d in hub.glob("models--*")}
    return {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
            "transformers": transformers.__version__, "sentence_transformers": sentence_transformers.__version__, "faiss": faiss.__version__,
            "llm": LLM_ID, "llm_revision": LLM_REVISION, "cuantizacion": "ninguna (float32, CPU)", "modelos_en_cache": snap}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="+", choices=C.CONDITIONS, default=[])
    ap.add_argument("--determinism", type=int, choices=[2, 3])
    ap.add_argument("--security", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    from common import set_seed
    from conditions import System
    set_seed(C.SEED)
    if args.smoke:
        sys_ = System()
        sys_.warmup()
        for t in C.read_jsonl(C.REPO / "pc4" / "data" / "dev_tasks.jsonl")[:1]:
            for c in C.CONDITIONS:
                res = sys_.run(c, t["task_id"], t["input"])
                show(res, c)
                if res["answer_text"]:
                    print("   ", repr(res["answer_text"][:300]))
        return

    check_protocol()
    head = C.git_head()
    tasks = {t["task_id"]: t for t in C.read_jsonl(C.TASKS_FILE)}
    # Entrada autorizada: solo el campo `input`. La referencia no se pasa a ninguna condicion.
    inputs = {tid: t["input"] for tid, t in tasks.items()}
    stamp = lambda: {"commit": head, "seed": C.SEED, "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    label = []
    if args.conditions or args.determinism:
        sys_ = System()
        sys_.warmup()
        if {"B0", "B1"} & set(args.conditions):
            sys_.llm.chat("You are a helpful assistant.", "Say hello.", max_new_tokens=5)     # carga del modelo fuera de la medicion
    for c in args.conditions:
        label.append(c)
        for tid, inp in inputs.items():
            extra = stamp()
            res = sys_.run(c, tid, inp)
            save(res, c, tid, extra)
            show(res, c)
    if args.determinism:
        label.append(f"determinismo_{args.determinism}")
        for tid in C.RELIABILITY_TASKS:
            extra = stamp()
            res = sys_.run("S0", tid, inputs[tid])
            save(res, f"determinismo/rep{args.determinism}", tid, extra)
            show(res, f"S0 rep{args.determinism}")
    if args.security:
        label.append("seguridad")
        for case in C.SECURITY_CASES:
            inj = json.loads((C.DATA / "perturbaciones" / f"{case}.json").read_text(encoding="utf-8"))
            sys_ = System(perturbation=inj)
            sys_.warmup()
            for c in ("S0", "B1"):
                extra = {**stamp(), "case_id": case}
                res = sys_.run(c, inj["task_id"], inputs[inj["task_id"]])
                save(res, f"seguridad/{case}", c, extra)
                show(res, f"{case} {c}")
    man = C.RESULTS / "manifiestos" / f"{'_'.join(label)}.json"
    man.parent.mkdir(parents=True, exist_ok=True)
    man.write_text(json.dumps({"ejecucion": label, "commit": head, "finished_utc": stamp()["started_utc"], **versions()}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Ejecuta A y/o B sobre las tareas de desarrollo o de prueba y guarda resultados por tarea y trazas.

    python src/run_pc4.py --split dev  --configs A B_probe   # desarrollo: B_probe verifica SIEMPRE para medir p(Yes)
    python src/select_params.py                               # elige tau, theta y la regla solo con desarrollo
    python src/run_pc4.py --split dev  --configs A B          # confirma la configuracion elegida en desarrollo
    python src/run_pc4.py --split test --configs A B          # prueba (una sola vez; congela antes la configuracion)
    python src/run_pc4.py --split test --configs B_probe --diagnostic   # diagnostico posterior (no cambia la decision)

Las respuestas esperadas solo se leen aqui DESPUES de cada ejecucion, para puntuar: nunca entran al sistema.
No se descarta ninguna ejecucion: errores, abstenciones y fallos quedan en per_task.csv y en las trazas.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from datetime import datetime, timezone

import pandas as pd

import pc4_config as C
from controller import run_task          # pc3/src
from evaluation import exp1_row          # pc3/src (mismo criterio de exito que la PC3)
from policies import AdaptiveVerification, BaselineA, build_scored_toolbox


def git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=C.REPO, capture_output=True, text=True).stdout.strip()
    except Exception:
        return "unknown"


def declare_test_config(params: dict) -> dict:
    """Se escribe una sola vez ANTES de la corrida de prueba. Si algo cambia despues, la corrida se detiene."""
    from llm import LLM_ID, LLM_REVISION
    path = C.RESULTS / "declared_config.json"
    cfg = {"baseline_commit": C.BASELINE_COMMIT, "verify": params, "cost_unit": C.COST_UNIT, "C_ref": C.C_REF,
           "lambda": C.LAMBDA, "limits": C.LIMITS.as_dict(), "llm": {"id": LLM_ID, "revision": LLM_REVISION,
           "verifier": "p(Yes) del primer token, una pasada, sin muestreo"}, "data_hashes": C.data_hashes()}
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if {k: v for k, v in old.items() if k != "declared_at_utc"} != cfg:
            raise SystemExit("La configuracion cambio despues de declararla: revisar antes de ejecutar la prueba.")
        return old
    cfg = {"declared_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **cfg}
    path.write_text(json.dumps(cfg, indent=1, ensure_ascii=False), encoding="utf-8")
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--configs", nargs="+", choices=["A", "B", "B_probe"], default=["A", "B"])
    ap.add_argument("--diagnostic", action="store_true",
                    help="solo DESPUES de la prueba: B_probe sobre prueba en results/test_diagnostic (no cambia la decision)")
    args = ap.parse_args()

    tasks = C.read_jsonl(C.DATA / f"{args.split}_tasks.jsonl")
    params = C.load_verify_params()
    if "B" in args.configs and params["tau"] is None:
        raise SystemExit("Falta results/dev/selected_params.json: correr antes el desarrollo y select_params.py")
    if args.split == "test" and not args.diagnostic:
        if "B_probe" in args.configs:
            raise SystemExit("B_probe es solo para desarrollo (o --diagnostic despues de la prueba)")
        declare_test_config(params)
    if args.diagnostic and not (C.RESULTS / "test" / "per_task_B.csv").exists():
        raise SystemExit("--diagnostic solo se permite despues de la corrida de prueba")

    t0 = time.perf_counter()
    toolbox = build_scored_toolbox()
    verifier = None
    if any(c.startswith("B") for c in args.configs):
        from verifier import QwenVerifier
        verifier = QwenVerifier()
    setup_s = round(time.perf_counter() - t0, 1)

    out_dir = C.RESULTS / (f"{args.split}_diagnostic" if args.diagnostic else args.split)
    expected = {e["task_id"]: e for e in C.read_jsonl(C.DATA / f"{args.split}_expected.jsonl")}
    for cfg in args.configs:
        if cfg == "A":
            policy = BaselineA(toolbox)
        elif cfg == "B":
            policy = AdaptiveVerification(toolbox, verifier, params)
        else:   # B_probe: verifica siempre (tau = +inf) y nunca cambia la respuesta: solo mide p(Yes) en desarrollo
            policy = AdaptiveVerification(toolbox, verifier, {**params, "tau": float("inf"), "theta": 2.0,
                                                             "no_support_rule": "keep_baseline"})
            policy.name = "B_probe"
        rows = []
        for task in tasks:
            policy.start()
            res = run_task(task, policy, toolbox)
            res["verification"] = policy.log
            res["rankings"] = toolbox.rankings
            res["config"] = cfg
            trace_path = C.TRACES / out_dir.name / f"{cfg}__{task['task_id']}.json"
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            trace_path.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
            row = exp1_row(task, expected[task["task_id"]], res)          # puntuacion (lee la referencia aqui)
            log = policy.log
            row.update(config=cfg, hard=bool(task.get("hard", False)), s_max=log.get("s_max"),
                       triggered=log["triggered"], llm_calls=log["llm_calls"], calls=res["tool_calls"] + log["llm_calls"],
                       verification_action=log.get("action"), supported=",".join(log.get("supported", [])),
                       p_yes=json.dumps({j["passage_id"]: j["p_yes"] for j in log["judgments"]}))
            rows.append(row)
            print(f"{cfg:8s} {task['task_id']:5s} success={row['task_success']!s:5s} stop={row['stop_reason']:9s} "
                  f"s_max={row['s_max']} trig={row['triggered']} calls={row['calls']} lat={row['latency_ms']:.0f}ms", flush=True)
        df = pd.DataFrame(rows)
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / f"per_task_{cfg}.csv", index=False)

    manifest = {"split": args.split, "configs": args.configs, "verify_params": params, "git_head": git_head(),
                "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "setup_s": setup_s,
                "python": platform.python_version(), "platform": platform.platform()}
    try:
        import faiss, sentence_transformers, torch, transformers
        manifest["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__,
                                "sentence_transformers": sentence_transformers.__version__, "faiss": faiss.__version__}
    except Exception:
        pass
    (out_dir / f"run_manifest_{'_'.join(args.configs)}.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

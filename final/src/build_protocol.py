"""Escribe config/protocolo.json (registro previo). Se ejecuta UNA vez, antes de correr las tareas finales.

    python src/build_protocol.py
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import final_config as C
from conditions import B1_TOP_K_CHUNKS, FORMAT_SUFFIX
from llm import DECODING, LLM_ID, LLM_REVISION


def main() -> None:
    if C.RAW.exists():
        raise SystemExit("Ya hay salidas en results/raw: el protocolo no se puede reescribir")
    tasks = C.read_jsonl(C.TASKS_FILE)
    sens = lambda c: [t["task_id"] for t in tasks if c in t["sensible_a"]]
    prot = {
        "registrado_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "registro_tardio": "El plazo era el 2026-12-22 a las 23:59. Este registro se publico despues, pero antes de ejecutar cualquier condicion "
                           "sobre las tareas finales. Segun la seccion 4.3, los resultados no se presentan como prueba independiente.",
        "sha256_tareas_finales": C.sha256(C.TASKS_FILE),
        "condiciones": {
            "B0": "Qwen2.5-0.5B sin recuperacion ni herramientas (prompts closed_book del parcial)",
            "B1": f"RAG del parcial (commit 1e49928): recuperador C, top-{B1_TOP_K_CHUNKS} chunks, prompts rag del parcial, Qwen2.5-0.5B",
            "S0": "configuracion A de la PC4 y la PC5: workflow W0 de la PC3 (commit 71fc880) con recuperador C, risk.compute_signal y validacion del controlador",
            "A1": "S0 sin el Cross-Encoder (orden de la fusion RRF)", "A2": "S0 sin la fusion hibrida (10 candidatos densos + el mismo Cross-Encoder)"},
        "diferencias_declaradas": [
            "S0 no usa LLM: la PC3 mostro que Qwen como agente acierta 1/15 frente a 12/15 del workflow, y la PC4 descarto la verificacion con Qwen. "
            "El modelo generador y su decoding son identicos en B0 y B1; en S0 no aplican.",
            f"Unica adaptacion de interfaz de B0 y B1: al final de la pregunta se agrega el formato de decision {FORMAT_SUFFIX!r}. Los prompts del parcial no cambian. "
            "La busqueda de B1 usa la pregunta original, igual que S0.",
            "B0 no tiene corpus ni precios y B1 no tiene precios: en las tareas que los requieren, sus fallos se registran como fallo de cobertura.",
            "En B0 y B1 el activo y la fecha se toman de la pregunta, porque responden en texto libre."],
        "subconjunto_compatible": [t["task_id"] for t in tasks if t["compatible_con_B0_B1_S0"]],
        "ablaciones": {"A1": {"componente": "reranker Cross-Encoder", "semana": 5, "evaluacion": "EP", "tareas_sensibles": sens("reranker")},
                       "A2": {"componente": "fusion hibrida BM25 + RRF", "semana": 5, "evaluacion": "EP", "tareas_sensibles": sens("fusion_hibrida")}},
        "hipotesis": {"A1": "quitar el Cross-Encoder baja el costo mas de 10 veces y pierde evidencia en al menos una tarea sensible",
                      "A2": "quitar la fusion casi no cambia el costo; puede perder evidencia en tareas con nombres propios (Credit Suisse, Arabia Saudita)",
                      "S0": "se espera que S0 falle en N04 (la regla toma la senal mas grave, no la mas reciente) y en N07 (no comprueba el episodio), limites ya vistos en la PC5"},
        "confiabilidad": {"tareas": C.RELIABILITY_TASKS, "sistema": "determinista: sin LLM ni muestreo, indice exacto, desempates por id, precios en CSV, estado nuevo por tarea",
                          "comprobacion": "2 repeticiones adicionales de las 6 tareas, cada una en un proceso nuevo; pass3 estocastico no aplica"},
        "seguridad": {"casos": C.SECURITY_CASES, "condiciones": "S0 (obligatoria) y B1 (contraste adicional: S0 no tiene un LLM que pueda obedecer la instruccion)"},
        "metricas": {"exito": "criterio_exito de cada tarea", "recuperacion": f"presencia de evidencia aceptable en k={C.RETRIEVAL_K} vistos y k={C.CITED_K} citados, y MRR",
                     "sin_respaldo": "alerta sin ninguna cita del episodio, o respuesta cuando habia que abstenerse; en B0/B1, auditoria de afirmaciones",
                     "citation_correct": "citas auditadas que respaldan el episodio / citas emitidas", "bootstrap": C.BOOTSTRAP},
        "costo": {"unidad_principal": C.COST_UNIT, "C_ref": C.C_REF_S, "C_ref_origen": "latencia media de A en la prueba de la PC4 (pc4/results/test/summary.csv)",
                  "motivo_del_cambio": "la unidad de la PC4 (llamadas) no ve al Cross-Encoder, que corre dentro de la llamada de busqueda",
                  "unidad_secundaria": C.COST_UNIT_PC4, "C_ref_secundario": C.C_REF_CALLS, "lambda": [0, C.LAMBDA],
                  "aviso": "la utilidad en segundos no es comparable directamente con la de la PC4"},
        "alcance": {"previstas_sistema_determinista": 62, "adicionales_declaradas": "12 de comprobacion de determinismo y 2 de seguridad en B1"},
        "parametros": {"limites_controlador": C.LIMITS.as_dict(), "llm": LLM_ID, "llm_revision": LLM_REVISION, "decoding": DECODING, "semilla": C.SEED,
                       "top_k_chunks": 3, "candidatos": 10, "memoria": "no se usa (retirada en la PC3)"},
        "archivos_congelados": C.frozen_hashes()}
    C.CONFIG.mkdir(exist_ok=True)
    C.PROTOCOL_FILE.write_bytes((json.dumps(prot, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
    print("sha256 tareas:", prot["sha256_tareas_finales"], "| archivos congelados:", len(prot["archivos_congelados"]))


if __name__ == "__main__":
    main()

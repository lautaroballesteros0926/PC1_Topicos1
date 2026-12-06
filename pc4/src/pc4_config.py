"""(pc4_config: no se llama config.py para no tapar el config de la PC3 que importan sus modulos.)
Rutas, parametros fijos y enlace con la PC3 y el examen parcial.

La PC4 NO copia codigo anterior: importa el controlador, las herramientas y el workflow W0 de `../pc3/src`
(commit evaluado 71fc880) y, a traves de ellos, el recuperador C y risk.compute_signal de `../parcial/src`.
Lo unico nuevo es la verificacion adaptativa (src/verifier.py y src/policies.py).
Los valores de este archivo se copian a results/declared_config.json antes de la corrida de prueba.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

PC4 = Path(__file__).resolve().parents[1]
REPO = PC4.parent
PC3_SRC = REPO / "pc3" / "src"
PARCIAL = REPO / "parcial"
DATA = PC4 / "data"
RESULTS = PC4 / "results"
PROMPTS = PC4 / "prompts"
TRACES = RESULTS / "traces"

for p in (str(PC3_SRC), str(PARCIAL / "src")):      # reutilizacion explicita (no se modifican)
    if p not in sys.path:
        sys.path.append(p)

import config as pc3_config  # noqa: E402  (pc3/src/config.py: LIMITS, STOP_REASONS, read_jsonl...)

LIMITS = pc3_config.LIMITS              # mismos presupuestos que la PC3 (A y B)
STOP_REASONS = pc3_config.STOP_REASONS
read_jsonl = pc3_config.read_jsonl
write_jsonl = pc3_config.write_jsonl

BASELINE_COMMIT = "71fc88041868f680e24ba382adef857abc458904"   # PC3 evaluada (repositorio lautaroballesteros0926/PC1_Topicos1)

# ------------------------------------------------------------------ intervencion: verificacion adaptativa
# Condicion de disparo (observable antes de responder): el mejor score del Cross-Encoder en la busqueda de evidencia
# es menor que TAU. Solo entonces Qwen revisa cada passage visto (Si/No) y la alerta cita los que pasan.
# TAU, THETA, NO_SUPPORT_RULE y ORDER se eligen SOLO con las 6 tareas de desarrollo (src/run_pc4.py --split dev).
VERIFY = {
    "trigger": "max_rerank_score < tau",
    "tau": None,                        # se fija en desarrollo
    "theta": None,                      # p(Yes) minima para aceptar un passage; se fija en desarrollo
    "max_passages_judged": 6,           # = max_passages_per_search de la PC3
    "max_evidence_cited": 3,            # = W0
    "no_support_rule": None,            # "abstain" o "keep_baseline"; se fija en desarrollo
    "order": None,                      # "retriever" o "p_yes": orden de los passages citados; se fija en desarrollo
}

# ------------------------------------------------------------------ costo y utilidad (fijados antes de la prueba)
COST_UNIT = "llamadas por tarea = llamadas a herramientas + inferencias del LLM"
C_REF = 2.0       # costo del plan minimo de W0 (buscar + calcular una senal)
LAMBDA = 0.05     # aceptamos pagar el doble de llamadas (C = 2 C_ref) a cambio de 5 puntos porcentuales de exito


def sha256_12(path: Path) -> str:
    """Hash con saltos de linea normalizados (git en Windows puede reescribir LF como CRLF al hacer checkout)."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12]


def data_hashes() -> dict[str, str]:
    files = sorted(DATA.glob("*.json*")) + sorted(PROMPTS.glob("*.txt"))
    files += [PARCIAL / "data" / "corpus_parcial.jsonl"] + sorted((PARCIAL / "data" / "prices").glob("*.csv"))
    files += sorted(PC3_SRC.glob("*.py"))
    return {str(p.relative_to(REPO)).replace("\\", "/"): sha256_12(p) for p in files if p.exists()}


def load_verify_params() -> dict[str, Any]:
    """Parametros elegidos en desarrollo (results/dev/selected_params.json); sin ese archivo B no puede correr en prueba."""
    path = RESULTS / "dev" / "selected_params.json"
    if not path.exists():
        return dict(VERIFY)
    return {**VERIFY, **json.loads(path.read_text(encoding="utf-8"))["selected"]}

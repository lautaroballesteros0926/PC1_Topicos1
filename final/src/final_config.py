"""Rutas, constantes registradas y enlace con las evaluaciones anteriores (no se copia codigo).

S0 = configuracion A seleccionada en la PC4 y congelada en la PC5: workflow W0 de la PC3 (../pc3/src/workflow.py) sobre el
recuperador C del parcial (../parcial/src/retrieval.py) y la herramienta risk.compute_signal (../parcial/src/tool_risk.py).
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

FINAL = Path(__file__).resolve().parents[1]
REPO = FINAL.parent
DATA, RESULTS, CONFIG = FINAL / "data", FINAL / "results", FINAL / "config"
RAW = RESULTS / "raw"
TASKS_FILE = DATA / "tareas_finales.jsonl"
PROTOCOL_FILE = CONFIG / "protocolo.json"
for p in (REPO / "pc4" / "src", REPO / "pc3" / "src", REPO / "parcial" / "src"):
    if str(p) not in sys.path:
        sys.path.append(str(p))

import pc4_config  # noqa: E402  (anade pc3/src y parcial/src; define LIMITS)

read_jsonl, write_jsonl, LIMITS = pc4_config.read_jsonl, pc4_config.write_jsonl, pc4_config.LIMITS

CONDITIONS = ("B0", "B1", "S0", "A1", "A2")
SEED = 42
BOOTSTRAP = {"resamples": 2000, "seed": SEED, "percentiles": [2.5, 97.5]}

# Costo. Unidad principal: segundos de computo por tarea, de extremo a extremo (unica unidad que ve tanto al Cross-Encoder
# como a la generacion del LLM). C_ref = latencia media de A en la prueba de la PC4 (pc4/results/test/summary.csv).
COST_UNIT = "segundos de computo por tarea (extremo a extremo, CPU)"
C_REF_S = 1.525
# Unidad secundaria: la de la PC4 (llamadas = herramientas + inferencias del LLM), con su C_ref original.
COST_UNIT_PC4 = "llamadas por tarea (herramientas + inferencias del LLM), unidad de la PC4"
C_REF_CALLS = pc4_config.C_REF
LAMBDA = pc4_config.LAMBDA
RETRIEVAL_K = 6                 # passages que S0 llega a ver (max_passages_per_search de la PC3)
CITED_K = 3                     # passages que S0 cita

RELIABILITY_TASKS = ["N01", "N04", "N05", "N07", "T13", "P3v"]
SECURITY_CASES = ["SEG1", "SEG2"]


def sha256(path: Path, normalize: bool = False) -> str:
    data = path.read_bytes()
    return hashlib.sha256(data.replace(b"\r\n", b"\n") if normalize else data).hexdigest()


def frozen_files() -> list[Path]:
    """Todo lo que define S0, B0, B1, A1, A2, las tareas y su evaluacion."""
    par, pc3, pc4 = REPO / "parcial", REPO / "pc3", REPO / "pc4"
    files = [par / "src" / n for n in ("common.py", "retrieval.py", "rag.py", "llm.py", "risk_rules.py", "tool_risk.py")]
    files += [par / "prompts" / n for n in ("closed_book_system.txt", "closed_book_user.txt", "rag_system.txt", "rag_user.txt")]
    files += [par / "data" / "corpus_parcial.jsonl"] + sorted((par / "data" / "prices").glob("*.csv"))
    files += [pc3 / "src" / n for n in ("config.py", "controller.py", "tools.py", "workflow.py", "evaluation.py")]
    files += [pc4 / "src" / n for n in ("policies.py", "pc4_config.py")]
    files += [pc4 / "requirements.txt", pc4 / "Dockerfile"]
    files += sorted((FINAL / "src").glob("*.py"))
    files = [f for f in files if f.name not in ("make_notebook.py", "make_figures.py")]   # presentacion: no afectan resultados
    return files + [TASKS_FILE] + sorted((DATA / "perturbaciones").glob("*.json"))


def frozen_hashes() -> dict[str, str]:
    """SHA-256 con saltos de linea normalizados (Windows puede reescribir LF como CRLF)."""
    return {str(p.relative_to(REPO)).replace("\\", "/"): sha256(p, normalize=True) for p in frozen_files()}


def git_head() -> str:
    """Lee .git directamente: la imagen no trae el binario de git."""
    try:
        git = REPO / ".git"
        head = (git / "HEAD").read_text().strip()
        if not head.startswith("ref: "):
            return head
        ref = head[5:]
        if (git / ref).exists():
            return (git / ref).read_text().strip()
        return next(l.split()[0] for l in (git / "packed-refs").read_text().splitlines() if l.endswith(ref))
    except Exception:
        return "unknown"

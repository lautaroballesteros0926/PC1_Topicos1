"""A (baseline) y B (A + verificacion adaptativa), ejecutadas por el MISMO controlador de la PC3.

A = FixedPlanWorkflow de ../pc3/src/workflow.py sin cambios (commit 71fc880): buscar (top_k=3) -> compute_signal ->
    severidad >= medium -> alert citando los 3 primeros passages vistos; low -> no_alert; error -> abstain.

B = A + UNA intervencion. Solo cambia el paso final cuando A va a emitir una alerta:
    1. senal de incertidumbre observable: s_max = mejor score del Cross-Encoder en la busqueda de evidencia;
    2. si s_max >= tau -> se responde exactamente como A (sin costo extra);
    3. si s_max <  tau -> Qwen revisa cada passage visto (<= 6) y se citan, en el orden del recuperador, los que tienen
       p(Yes) >= theta (<= 3), en el orden elegido en desarrollo (recuperador o p(Yes)). Si ninguno pasa: regla sin respaldo ("abstain" o "keep_baseline", elegida en desarrollo).
Constantes en A y B: tareas, corpus, recuperador C, herramientas, controlador, limites, regla de severidad y modelo.
"""
from __future__ import annotations

import time
from typing import Any

import pc4_config  # noqa: F401  (anade pc3/src y parcial/src al path)
from pc4_config import LIMITS
from tools import ToolBox, clean_text
from workflow import FixedPlanWorkflow


class ScoredToolBox(ToolBox):
    """ToolBox de la PC3 que ademas guarda el ranking con scores de cada busqueda (solo lectura; no cambia la salida)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rankings: dict[str, list[dict[str, Any]]] = {}
        inner = self.search_fn

        def logged(query: str) -> list[dict]:
            ranking = inner(query)
            self.rankings[query] = [{"chunk_id": c["chunk_id"], "passage_ids": list(c["passage_ids"]),
                                     "score": round(float(c["score"]), 4)} for c in ranking]
            return ranking
        self.search_fn = logged

    def reset(self, fault=None) -> None:
        super().reset(fault)
        self.rankings = {}


def build_scored_toolbox() -> ScoredToolBox:
    """Igual que tools.build_toolbox de la PC3 (mismos chunks, modelos y condicion C)."""
    from common import load_benchmark
    from retrieval import Retrievers, build_chunks, run_condition
    from config import RETRIEVAL_CONDITION   # pc3/src/config.py

    bench = load_benchmark()
    retr = Retrievers(build_chunks(bench["documents"]))
    titles = {d["doc_id"]: d["title"] for d in bench["documents"]}

    def search_fn(query: str) -> list[dict]:
        return run_condition(retr, RETRIEVAL_CONDITION, query)[0]

    return ScoredToolBox(search_fn, bench["passages"], titles, limits=LIMITS)


def max_rerank_score(toolbox: ScoredToolBox) -> float | None:
    scores = [r[0]["score"] for r in toolbox.rankings.values() if r]
    return max(scores) if scores else None


class BaselineA(FixedPlanWorkflow):
    name = "A_baseline_W0"

    def __init__(self, toolbox: ScoredToolBox):
        self.toolbox, self.log = toolbox, {}

    def start(self) -> None:
        self.log = {"triggered": False, "llm_calls": 0, "judgments": []}

    def decide(self, view):
        out = super().decide(view)
        if out["decision"]["action"] == "finish":
            self.log["s_max"] = max_rerank_score(self.toolbox)
        return out


class AdaptiveVerification(BaselineA):
    name = "B_adaptive_verification"

    def __init__(self, toolbox: ScoredToolBox, verifier, params: dict[str, Any]):
        super().__init__(toolbox)
        self.verifier, self.p = verifier, params

    def decide(self, view):
        out = super().decide(view)
        d = out["decision"]
        if d["action"] != "finish" or d["arguments"]["decision"] != "alert":
            return out                                         # no hay alerta que verificar: igual que A
        s_max = self.log["s_max"]
        tau, theta = self.p["tau"], self.p["theta"]
        if s_max is not None and s_max >= tau:
            return out                                         # confianza suficiente: igual que A, costo 0
        t0 = time.perf_counter()
        self.log["triggered"] = True
        q = view["task"]["input"]["question"]
        for pid in view["seen_passages"][: self.p["max_passages_judged"]]:
            j = self.verifier.judge(q, pid, self.toolbox.titles[pid[:3]], clean_text(self.toolbox.passages[pid], 650))
            self.log["judgments"].append(j)
        self.log["llm_calls"] = len(self.log["judgments"])
        passed = [j for j in self.log["judgments"] if j["p_yes"] >= theta]
        if self.p.get("order") == "p_yes":                    # mayor p(Yes) primero (empate: orden del recuperador)
            passed = sorted(passed, key=lambda j: -j["p_yes"])
        supported = [j["passage_id"] for j in passed][: self.p["max_evidence_cited"]]
        self.log["supported"] = supported
        args = dict(d["arguments"])
        if supported:
            args["evidence_ids"] = supported
            args["rationale"] = args["rationale"] + f"; verified evidence (s_max {s_max} < tau {tau})"
            self.log["action"] = "cite_verified"
        elif self.p["no_support_rule"] == "abstain":
            args = {"decision": "abstain", "evidence_ids": [],
                    "rationale": f"verification found no passage supporting the alert (s_max {s_max} < tau {tau})"}
            self.log["action"] = "abstain_no_support"
        else:
            self.log["action"] = "keep_baseline"
        usage = {"prompt_tokens": sum(j["prompt_tokens"] for j in self.log["judgments"]),
                 "output_tokens": sum(j["output_tokens"] for j in self.log["judgments"])}
        return {"raw": None, "decision": {"action": "finish", "arguments": args,
                                          "reason": "rule + adaptive verification (Qwen yes/no per passage)"},
                "usage": usage, "latency_ms": out["latency_ms"] + (time.perf_counter() - t0) * 1000}

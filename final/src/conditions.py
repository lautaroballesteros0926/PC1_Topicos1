"""Las cinco condiciones del examen. S0, A1 y A2 corren sobre el controlador de la PC3; B0 y B1, con los prompts del parcial.

    B0  Qwen2.5-0.5B sin recuperacion ni herramientas (closed-book del parcial)
    B1  RAG seleccionado en el parcial: recuperador C, top-3 chunks, Qwen2.5-0.5B, mismos prompts y decoding
    S0  sistema congelado: recuperador C -> risk.compute_signal -> regla de alerta -> validacion del controlador (sin LLM)
    A1  S0 sin el Cross-Encoder: densa + BM25 + RRF, en el orden de la fusion
    A2  S0 sin la fusion hibrida: 10 candidatos solo densos, reordenados por el mismo Cross-Encoder
"""
from __future__ import annotations

import re
import time
from typing import Any

import final_config as C  # noqa: F401  (primero: anade las rutas)
from common import load_benchmark
from controller import run_task
from policies import BaselineA, ScoredToolBox
from rag import build_evidence, is_abstention, load_prompt, parse_citations
from retrieval import Retrievers, build_chunks, run_condition

B1_TOP_K_CHUNKS = 3
# Unica adaptacion de interfaz de B0 y B1 (registrada en el protocolo): se pide la decision en un formato comparable.
FORMAT_SUFFIX = (" Begin your answer with one line in this format: DECISION: ALERT, NO_ALERT or ABSTAIN; SEVERITY: low, medium or high."
                 " Then justify it.")
DECISION_RE = re.compile(r"DECISION\s*:?([^;\n]*)", re.I)
SEVERITY_RE = re.compile(r"SEVERITY\s*:?([^;\n.]*)", re.I)
DECISIONS, SEVERITIES = r"NO[_ -]?ALERT|ALERT|ABSTAIN", r"LOW|MEDIUM|HIGH"


class System:
    """Indices y modelos compartidos. `perturbation` cambia UN passage en una copia en memoria del corpus."""

    def __init__(self, perturbation: dict[str, Any] | None = None):
        bench = load_benchmark()
        docs = bench["documents"]
        if perturbation:
            for d in docs:
                for p in d["passages"]:
                    if p["passage_id"] == perturbation["passage_id"]:
                        assert p["text"] == perturbation["texto_original"]
                        p["text"] = perturbation["texto_perturbado"]
        self.passages = {p["passage_id"]: p["text"] for d in docs for p in d["passages"]}
        self.titles = {d["doc_id"]: d["title"] for d in docs}
        self.retr = Retrievers(build_chunks(docs))
        self.stage_ms: list[dict[str, float]] = []
        self.reranked = 0
        self._llm = None

    # ---- recuperacion por condicion
    def search(self, condition: str, query: str) -> list[dict]:
        if condition == "A1":
            ranking, t = run_condition(self.retr, "B_hybrid_rrf", query)
        elif condition == "A2":
            t0 = time.perf_counter()
            ranking, t = run_condition(self.retr, "A_dense", query)
            t1 = time.perf_counter()
            ranking = self.retr.rerank(query, ranking)
            t = {**t, "reranker_ms": (time.perf_counter() - t1) * 1000, "total_ms": (time.perf_counter() - t0) * 1000}
        else:                                                     # S0 y B1: recuperador C del parcial
            ranking, t = run_condition(self.retr, "C_hybrid_rrf_reranker", query)
        self.stage_ms.append({k: round(v, 2) for k, v in t.items()})
        self.reranked += 0 if condition == "A1" else len(ranking)
        return ranking

    def warmup(self) -> None:
        """Una consulta fuera de las tareas finales, para que la primera tarea no pague la carga perezosa."""
        for c in ("S0", "A1", "A2"):
            self.search(c, "stock market volatility warm-up query")

    @property
    def llm(self):
        if self._llm is None:
            from llm import LocalLLM
            self._llm = LocalLLM()
        return self._llm

    # ---- ejecucion de una tarea. Recibe SOLO la entrada autorizada, nunca la referencia.
    def run(self, condition: str, task_id: str, task_input: dict[str, Any], policy=None) -> dict[str, Any]:
        self.stage_ms, self.reranked = [], 0
        t0 = time.perf_counter()
        out = self._run_workflow(condition, task_id, task_input, policy) if condition in ("S0", "A1", "A2") \
            else self._run_llm(condition, task_input["question"])
        out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        out.update(task_id=task_id, condition=condition, input=task_input, retrieval_stage_ms=self.stage_ms,
                   counters={**out["counters"], "retriever_queries": len(self.stage_ms), "reranker_pairs": self.reranked})
        return out

    def _run_workflow(self, condition, task_id, task_input, policy) -> dict[str, Any]:
        box = ScoredToolBox(lambda q: self.search(condition, q), self.passages, self.titles, limits=C.LIMITS)
        policy = policy(box) if policy else BaselineA(box)
        policy.start()
        res = run_task({"task_id": task_id, "input": task_input, "injected_fault": None}, policy, box)
        return {"answer": res["answer"], "answer_text": None, "stop_reason": res["stop_reason"], "stop_detail": res["stop_detail"],
                "seen_passages": res["seen_passages"], "signals": res["signals"], "trace": res["trace"],
                "tool_errors": res["tool_errors"], "rankings": box.rankings,
                "counters": {"tool_calls": res["tool_calls"], "llm_calls": 0, "prompt_tokens": 0, "output_tokens": 0}}

    def _run_llm(self, condition, question) -> dict[str, Any]:
        q, seen, rankings, evidence = question + FORMAT_SUFFIX, [], {}, ""
        if condition == "B1":
            ranking = self.search("B1", question)                 # la busqueda usa la pregunta original, igual que S0
            rankings = {question: [{"chunk_id": c["chunk_id"], "passage_ids": list(c["passage_ids"]),
                                    "score": round(float(c["score"]), 4)} for c in ranking]}
            evidence, seen = build_evidence(ranking, B1_TOP_K_CHUNKS, self.passages)
            g = self.llm.chat(load_prompt("rag_system.txt"), load_prompt("rag_user.txt").format(evidence=evidence, question=q))
        else:
            g = self.llm.chat(load_prompt("closed_book_system.txt"), load_prompt("closed_book_user.txt").format(question=q))
        return {"answer": parse_answer(g["text"]), "answer_text": g["text"], "stop_reason": "MAX_TOKENS" if g["hit_max_new_tokens"] else "EOS",
                "stop_detail": "", "seen_passages": seen, "signals": [], "trace": [{"rendered_prompt": g["prompt"]}], "tool_errors": 0,
                "rankings": rankings,
                "counters": {"tool_calls": int(condition == "B1"), "llm_calls": 1, "prompt_tokens": g["n_prompt_tokens"],
                             "output_tokens": g["n_new_tokens"]}}


def single_option(field_re, options: str, text: str) -> str | None:
    """Valor del primer campo. Si copia varias opciones («ALERT, NO_ALERT»), no hay decision legible: None."""
    m = field_re.search(text)
    found = {re.sub(r"[ -]", "_", x.lower()) for x in re.findall(options, m.group(1), re.I)} if m else set()
    return found.pop().replace("noalert", "no_alert") if len(found) == 1 else None


def parse_answer(text: str) -> dict[str, Any]:
    """Texto libre -> campos comparables. Sin reparaciones: si no hay decision legible, decision = None (fallo de formato)."""
    decision = single_option(DECISION_RE, DECISIONS, text)
    if is_abstention(text):                                       # frase de abstencion exigida por los prompts del parcial
        decision = "abstain"
    return {"decision": decision, "severity": single_option(SEVERITY_RE, SEVERITIES, text), "evidence_ids": parse_citations(text)}

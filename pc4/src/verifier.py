"""Verificador de evidencia con Qwen2.5-0.5B-Instruct (el mismo modelo y revision del parcial y la PC3).

Para cada passage pregunta si describe el episodio de mercado de la pregunta y lee la probabilidad de " Yes" frente a
" No" en el PRIMER token de la respuesta (una sola pasada hacia adelante, sin muestreo: determinista). Es una
inferencia real del LLM; su costo se cuenta como 1 llamada y sus tokens de entrada + 1 de salida.
"""
from __future__ import annotations

import math
import time
from typing import Any

from pc4_config import PROMPTS

SYSTEM = (PROMPTS / "verifier_system.txt").read_text(encoding="utf-8").strip()
USER = (PROMPTS / "verifier_user.txt").read_text(encoding="utf-8").strip()


class QwenVerifier:
    def __init__(self, llm=None) -> None:
        if llm is None:
            from llm import LocalLLM          # parcial/src/llm.py (Qwen2.5-0.5B, revision fija)
            llm = LocalLLM()
        self.llm = llm
        tok = llm.tok
        self.yes_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", " Yes", "yes", " yes")})
        self.no_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("No", " No", "no", " no")})

    def judge(self, question: str, passage_id: str, doc_title: str, text: str) -> dict[str, Any]:
        prompt = self.llm.render(SYSTEM, USER.format(question=question, passage_id=passage_id, doc_title=doc_title,
                                                     text=text))
        inputs = self.llm.tok(prompt, return_tensors="pt")
        t0 = time.perf_counter()
        with self.llm.torch.no_grad():
            logits = self.llm.model(**inputs).logits[0, -1]
        lp = self.llm.torch.log_softmax(logits.float(), dim=-1)
        ly = math.log(sum(math.exp(float(lp[i])) for i in self.yes_ids))
        ln = math.log(sum(math.exp(float(lp[i])) for i in self.no_ids))
        p_yes = 1.0 / (1.0 + math.exp(ln - ly))
        return {"passage_id": passage_id, "p_yes": round(p_yes, 4), "prompt_tokens": int(inputs["input_ids"].shape[1]),
                "output_tokens": 1, "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}

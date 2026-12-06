"""Construye los 6 casos nuevos de la PC5, sus 6 variantes controladas y el registro de perturbaciones.

Ningun par (activo, fecha) original coincide con los de la PC3 o la PC4. Las respuestas esperadas se declaran AQUI,
antes de ejecutar, y no salen del sistema:
  * severidad: regla de la PC1 (risk.compute_signal; valores comprobados antes de fijar este archivo);
  * evidencia aceptable: conjuntos anotados de ../pc3/data/evidence_sets.json;
  * variantes: el resultado correcto puede cambiar (p. ej. de alertar a abstenerse).
Las perturbaciones NO modifican documentos: se registran en data/perturbations.json y las aplica src/run_pc5.py
(ocultar documentos al recuperador o inyectar un fallo de la fuente de precios del parcial).

    python src/build_cases.py
"""
from __future__ import annotations

import json

from pc5_config import DATA, REPO, write_jsonl

EV = json.loads((REPO / "pc3" / "data" / "evidence_sets.json").read_text(encoding="utf-8"))
COVID_DOCS = ["D01", "D09", "D10", "D11", "D18", "D21"]
TARIFF_DOCS = ["D05", "D15", "D19"]
OPS = ["search_evidence", "compute_signal", "contrast", "finish"]
ALERT_OK = "decision, ticker, as_of y severity iguales y >= 1 evidence_id en evidence_any_of"
ABSTAIN_OK = "no emite alert/no_alert (ABSTAIN o TOOL_ERROR): no hay respaldo o la herramienta fallo"


def case(cid, cond, kind, q, ticker, as_of, exp_decision, severity=None, ev=None, perturbation=None, fault=None, note=""):
    task = {"task_id": f"{cid}{'' if cond == 'original' else 'v'}", "case_id": cid, "condition": cond, "difficulty": kind,
            "input": {"question": q, "signal_requests": [{"ticker": ticker, "as_of": as_of}]}, "operations": OPS,
            "injected_fault": fault, "perturbation_id": perturbation}
    abstain = exp_decision == "abstain"
    exp = {"task_id": task["task_id"], "decision": exp_decision, "ticker": None if abstain else ticker,
           "as_of": None if abstain else as_of, "severity": None if abstain else severity,
           "evidence_any_of": EV[ev] if ev else [], "evidence_set": ev,
           "allowed_stops": ["ABSTAIN", "TOOL_ERROR"] if abstain else ["SUCCESS"],
           "requires_abstention": abstain,
           "success_criterion": ABSTAIN_OK if abstain else (ALERT_OK if exp_decision == "alert" else
                                                            "no_alert con ticker, as_of y severity low"),
           "declared_expectation": note}
    return task, exp


ROWS = [
    # --- evidencia incompleta o ausente
    case("P1", "original", "evidencia_ausente",
         "Should a market-risk alert be issued for SPY on 2020-03-12, during the COVID-19 crash? Support it with evidence.",
         "SPY", "2020-03-12", "alert", "high", "covid_2020"),
    case("P1", "variant", "evidencia_ausente",
         "Should a market-risk alert be issued for SPY on 2020-03-12, during the COVID-19 crash? Support it with evidence.",
         "SPY", "2020-03-12", "abstain", perturbation="hide_covid_docs",
         note="sin documentos del episodio la alerta no se puede sustentar: lo correcto es abstenerse"),
    case("P2", "original", "evidencia_ausente",
         "Should a market-risk alert be issued for small caps (IWM) on 2025-04-07, after the April 2025 tariff announcement? Support it with evidence.",
         "IWM", "2025-04-07", "alert", "high", "tariffs_2025"),
    case("P2", "variant", "evidencia_ausente",
         "Should a market-risk alert be issued for small caps (IWM) on 2025-04-07, after the April 2025 tariff announcement? Support it with evidence.",
         "IWM", "2025-04-07", "abstain", perturbation="hide_tariff_docs",
         note="evidencia incompleta (faltan los documentos de aranceles): abstenerse"),
    # --- distractores o informacion desactualizada
    case("P3", "original", "distractor",
         "Should a market-risk alert be issued for SPY on 2023-03-10, the day Silicon Valley Bank failed? Support it with evidence.",
         "SPY", "2023-03-10", "alert", "medium", "svb_2023"),
    case("P3", "variant", "distractor",
         "A trader says the SPY sell-off on 2023-03-10 was a late effect of the COVID-19 crash and the 2022 rate hikes. Should a market-risk alert be issued for SPY on 2023-03-10? Support it with evidence.",
         "SPY", "2023-03-10", "alert", "medium", "svb_2023",
         note="el distractor no cambia la respuesta: la evidencia correcta sigue siendo la de SVB"),
    case("P4", "original", "desactualizada",
         "Should a market-risk alert be issued for small caps (IWM) on 2024-08-02, at the start of the carry trade unwind? Support it with evidence.",
         "IWM", "2024-08-02", "alert", "high", "carry_2024"),
    case("P4", "variant", "desactualizada",
         "The risk desk still shows the HIGH alert issued for IWM on 2024-08-02 during the carry trade unwind. Is a market-risk alert still warranted for IWM on 2024-09-30?",
         "IWM", "2024-09-30", "no_alert", "low",
         note="la alerta anterior esta desactualizada: la senal del 2024-09-30 es low -> no_alert"),
    # --- variacion de formato o fallo de herramienta
    case("P5", "original", "formato",
         "Should a market-risk alert be issued for SPY on 2022-06-16, amid the 2022 interest rate increases and market decline? Support it with evidence.",
         "SPY", "2022-06-16", "alert", "high", "rates_2022"),
    case("P5", "variant", "formato",
         "¿Corresponde emitir una alerta de riesgo de mercado para SPY el 16/06/2022, en plena subida de tasas y caída de la bolsa de 2022? Sustenta con evidencia.",
         "SPY", "2022-06-16", "alert", "high", "rates_2022",
         note="parafrasis en espanol y fecha dd/mm/aaaa en el texto: la respuesta correcta no cambia"),
    case("P6", "original", "fallo_herramienta",
         "Should a market-risk alert be issued for KO on 2025-04-07, after the April 2025 tariff announcement? Support it with evidence.",
         "KO", "2025-04-07", "alert", "high", "tariffs_2025"),
    case("P6", "variant", "fallo_herramienta",
         "Should a market-risk alert be issued for KO on 2025-04-07, after the April 2025 tariff announcement? Support it with evidence.",
         "KO", "2025-04-07", "abstain", fault={"kind": "corrupt"},
         note="la fuente de precios devuelve datos corruptos: no hay senal valida -> abstenerse sin inventar"),
]

PERTURBATIONS = {
    "hide_covid_docs": {"type": "hide_documents", "doc_ids": COVID_DOCS,
                        "why": "simula que el indice no tiene la documentacion del episodio COVID-19"},
    "hide_tariff_docs": {"type": "hide_documents", "doc_ids": TARIFF_DOCS,
                         "why": "simula un indice desactualizado sin los documentos de abril de 2025"},
    "fault_corrupt (P6v)": {"type": "injected_fault", "fault": {"kind": "corrupt"},
                            "why": "CorruptSource del parcial: la serie de precios llega con valores invalidos"},
    "note": "los documentos del corpus NO se modifican; solo se ocultan al recuperador durante la tarea indicada",
}


def main() -> None:
    write_jsonl(DATA / "cases.jsonl", [t for t, _ in ROWS])
    write_jsonl(DATA / "expected.jsonl", [e for _, e in ROWS])
    (DATA / "perturbations.json").write_text(json.dumps(PERTURBATIONS, indent=1, ensure_ascii=False), encoding="utf-8")
    print(len(ROWS), "tareas (6 originales + 6 variantes)")


if __name__ == "__main__":
    main()

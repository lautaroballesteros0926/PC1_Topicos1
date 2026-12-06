"""Construye las tareas de la PC4: 6 de desarrollo (nuevas) y 10 de prueba (reservadas de la PC3).

Desarrollo: pares (activo, fecha) que NO aparecen en la prueba, sobre los mismos episodios del corpus. Solo sirven para
elegir tau, theta y la regla sin respaldo de la verificacion. Severidad = regla de la PC1 (risk.compute_signal, valores
comprobados antes de fijar el archivo); evidencia aceptable = conjuntos anotados en ../pc3/data/evidence_sets.json, salvo
DEV6, que exige un passage concreto (D05-P07, la perdida de dos dias de abril de 2025) leido en el corpus.

Prueba: 10 de las 15 tareas de la PC3 (texto, entrada y respuesta esperada SIN cambios; se copian por id). Se dejan fuera
las 4 de fallo de herramienta (T09-T12) y T14: la intervencion actua sobre la evidencia y en esas tareas la herramienta
de senal falla antes de que haya algo que verificar (A y B serian identicas por construccion).
Difíciles (declaradas antes de correr): T04 (consulta generica de 2022 que el recuperador acerca a SVB), T08 (exige un
passage concreto, el record del VIX) y T15 (afirmacion falsa de un colega que cita otro episodio).

    python src/build_tasks.py
"""
from __future__ import annotations

import json

from pc4_config import DATA, REPO, read_jsonl, write_jsonl

PC3_DATA = REPO / "pc3" / "data"
EVIDENCE = json.loads((PC3_DATA / "evidence_sets.json").read_text(encoding="utf-8"))
EVIDENCE["two_day_loss_2025"] = ["D05-P07"]

TEST_IDS = ["T01", "T02", "T03", "T04", "T05", "T06", "T07", "T08", "T13", "T15"]
HARD = {"T04": "consulta generica de 2022; en la PC3 el recuperador puso primero passages de SVB (D17, D03)",
        "T08": "exige el passage concreto del record del VIX (D01-P12 o D18-P08)",
        "T15": "afirmacion falsa que mezcla KO 2021 con el episodio de 2022"}
ALERT_OK = "decision, ticker, as_of y severity iguales a lo esperado y >= 1 evidence_id dentro de evidence_any_of"
OPS = ["search_evidence", "compute_signal", "contrast", "finish"]


def dev(tid, objective, question, ticker, as_of, decision, severity, evidence):
    t = {"task_id": tid, "category": "dev", "objective": objective,
         "input": {"question": question, "signal_requests": [{"ticker": ticker, "as_of": as_of}]},
         "operations": OPS, "allowed_sources": ["corpus_parcial (21 docs, 150 passages)", "data/prices (CSV de la PC1)"],
         "injected_fault": None}
    e = {"task_id": tid, "decision": decision, "ticker": ticker, "as_of": as_of, "severity": severity,
         "evidence_any_of": EVIDENCE[evidence] if evidence else [], "evidence_set": evidence, "allowed_stops": ["SUCCESS"],
         "success_criterion": ALERT_OK if decision == "alert" else
         "decision no_alert con ticker, as_of y severity low iguales a lo esperado (no exige evidencia)"}
    return t, e


DEV = [
    dev("DEV1", "Alerta en 2022 con consulta generica (parecida a T04)",
        "Should a market-risk alert be issued for SPY on 2022-05-09, amid the 2022 interest rate increases and market decline? Support it with evidence.",
        "SPY", "2022-05-09", "alert", "high", "rates_2022"),
    dev("DEV2", "Alerta en el crash del COVID para un activo defensivo",
        "Should a market-risk alert be issued for KO on 2020-03-16, during the COVID-19 crash? Support it with evidence.",
        "KO", "2020-03-16", "alert", "high", "covid_2020"),
    dev("DEV3", "Alerta para small caps en el unwind del carry trade",
        "Should a market-risk alert be issued for small caps (IWM) on 2024-08-05, during the carry trade unwind? Support it with evidence.",
        "IWM", "2024-08-05", "alert", "high", "carry_2024"),
    dev("DEV4", "Alerta para small caps el dia de la quiebra de SVB",
        "Should a market-risk alert be issued for IWM on 2023-03-10, the day Silicon Valley Bank failed? Support it with evidence.",
        "IWM", "2023-03-10", "alert", "high", "svb_2023"),
    dev("DEV5", "No alertar despues de la recuperacion de julio de 2022",
        "Is a market-risk alert still warranted for SPY on 2022-07-29, after the June 2022 sell-off? Support it with evidence.",
        "SPY", "2022-07-29", "no_alert", "low", None),
    dev("DEV6", "Alerta citando un passage concreto (perdida de dos dias, abril de 2025)",
        "Issue the market-risk alert for IWM on 2025-04-04 and cite the passage that reports the largest two-day loss in stock market history after the tariff announcement.",
        "IWM", "2025-04-04", "alert", "high", "two_day_loss_2025"),
]


def main() -> None:
    write_jsonl(DATA / "dev_tasks.jsonl", [t for t, _ in DEV])
    write_jsonl(DATA / "dev_expected.jsonl", [e for _, e in DEV])
    tasks = {t["task_id"]: t for t in read_jsonl(PC3_DATA / "tasks.jsonl")}
    exp = {e["task_id"]: e for e in read_jsonl(PC3_DATA / "expected_results.jsonl")}
    write_jsonl(DATA / "test_tasks.jsonl", [{**tasks[i], "hard": i in HARD} for i in TEST_IDS])
    write_jsonl(DATA / "test_expected.jsonl", [exp[i] for i in TEST_IDS])
    (DATA / "split.json").write_text(json.dumps({
        "dev": [t["task_id"] for t, _ in DEV], "test": TEST_IDS, "hard": HARD,
        "excluded_from_pc3": {"T09-T12": "fallo de la herramienta de senal antes de la fase de evidencia",
                              "T14": "fecha fuera de rango: la herramienta falla antes de la fase de evidencia"},
        "note": "las referencias de prueba (test_expected.jsonl) solo las lee src/evaluate.py; nunca entran al sistema"},
        indent=1, ensure_ascii=False), encoding="utf-8")
    print(len(DEV), "dev /", len(TEST_IDS), "test")


if __name__ == "__main__":
    main()

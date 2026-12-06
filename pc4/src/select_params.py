"""Elige los parametros de la verificacion SOLO con las 6 tareas de desarrollo (ninguna de prueba).

Usa la corrida B_probe (Qwen juzgo todos los passages vistos de cada alerta) y la reproduce fuera de linea para cada
combinacion de la grilla: como el recuperador y el verificador son deterministas, el resultado es identico al de
ejecutar B con esos parametros (se confirma despues con `run_pc4.py --split dev --configs A B`).

Grilla gruesa (fijada antes de ver los resultados, para no ajustar a decimales con 6 tareas):
    tau   in {-3, -2, -1, 0, 1, 2, +inf}   (escala logit del Cross-Encoder ms-marco; +inf = verificar siempre)
    theta in {0.5, 0.6, 0.7, 0.8, 0.9}
    order in {retriever, p_yes}            no_support_rule in {abstain, keep_baseline}
Criterio: maxima utilidad de desarrollo U = S - lambda * C / C_ref (lambda y C_ref de pc4_config).
Desempates, en este orden: menor costo; theta mas cercano a 0.5; regla "abstain" (no alertar sin evidencia
verificada); orden "retriever" (el mas simple).

    python src/select_params.py
"""
from __future__ import annotations

import itertools
import json

import pandas as pd

import pc4_config as C

TAUS = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, float("inf")]
THETAS = [0.5, 0.6, 0.7, 0.8, 0.9]


def replay(row, exp, p) -> tuple[bool, int]:
    """Exito y costo (llamadas) de B sobre una tarea, a partir de la traza de B_probe."""
    base_cost = int(row.tool_calls)
    if row.answer_decision != "alert" or row.s_max >= p["tau"]:
        return bool(row.task_success), base_cost
    judg = list(json.loads(row.p_yes).items())               # orden del recuperador
    cost = base_cost + len(judg)
    passed = [(pid, py) for pid, py in judg if py >= p["theta"]]
    if p["order"] == "p_yes":
        passed = sorted(passed, key=lambda x: -x[1])
    cited = [pid for pid, _ in passed][:3]
    if cited:
        ok = bool(set(cited) & set(exp["evidence_any_of"])) if exp["evidence_any_of"] else True
        ok = ok and row.decision_ok and row.fields_ok and exp["decision"] == "alert"
        return bool(ok), cost
    if p["no_support_rule"] == "abstain":
        return exp["decision"] == "abstain", cost
    return bool(row.task_success), cost


def main() -> None:
    probe = pd.read_csv(C.RESULTS / "dev" / "per_task_B_probe.csv")
    exp = {e["task_id"]: e for e in C.read_jsonl(C.DATA / "dev_expected.jsonl")}
    rows = []
    for tau, theta, order, rule in itertools.product(TAUS, THETAS, ["retriever", "p_yes"], ["abstain", "keep_baseline"]):
        p = {"tau": tau, "theta": theta, "order": order, "no_support_rule": rule}
        res = [replay(r, exp[r.task_id], p) for r in probe.itertuples()]
        S = sum(ok for ok, _ in res) / len(res)
        Cm = sum(c for _, c in res) / len(res)
        rows.append({**p, "successes": sum(ok for ok, _ in res), "n": len(res), "S": S, "C": Cm,
                     "U": S - C.LAMBDA * Cm / C.C_REF})
    grid = pd.DataFrame(rows)
    grid["rule_rank"] = (grid.no_support_rule != "abstain").astype(int)
    grid["order_rank"] = (grid.order != "retriever").astype(int)
    grid["theta_dist"] = (grid.theta - 0.5).abs()
    grid = grid.sort_values(["U", "C", "theta_dist", "rule_rank", "order_rank"], ascending=[False, True, True, True, True])
    out = C.RESULTS / "dev"
    grid.drop(columns=["rule_rank", "order_rank", "theta_dist"]).to_csv(out / "grid_dev.csv", index=False)
    best = grid.iloc[0]
    selected = {"tau": float(best.tau), "theta": float(best.theta), "order": best.order, "no_support_rule": best.no_support_rule}
    a = pd.read_csv(out / "per_task_A.csv")
    summary = {"selected": selected, "dev_B": {"successes": int(best.successes), "n": int(best.n), "C": best.C, "U": best.U},
               "dev_A": {"successes": int(a.task_success.sum()), "n": len(a), "C": a.tool_calls.mean(),
                         "U": a.task_success.mean() - C.LAMBDA * a.tool_calls.mean() / C.C_REF},
               "ties_at_best_U": int((grid.U == best.U).sum()), "lambda": C.LAMBDA, "C_ref": C.C_REF,
               "note": "elegido solo con desarrollo (6 tareas); ver grid_dev.csv"}
    (out / "selected_params.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print(grid.head(12).to_string(index=False))


if __name__ == "__main__":
    main()

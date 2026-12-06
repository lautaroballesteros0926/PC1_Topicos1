"""Metricas de la PC4: exito S, costo medio C (llamadas), latencia, tokens y utilidad U = S - lambda * C / C_ref.

    python src/analyze.py

Salidas en results/test/: summary.csv (A, B y B - A), utility.csv (lambda = 0 y lambda declarado), per_task_AB.csv
(una fila por tarea con las dos configuraciones) y, por separado, results/test_diagnostic/tau_sensitivity.csv:
reproduccion POSTERIOR de B con otros tau sobre la prueba. Ese diagnostico NO se usa para elegir la configuracion
(tau se fijo en desarrollo); solo explica por que B no mejoro.
"""
from __future__ import annotations

import json

import pandas as pd

import pc4_config as C
from select_params import replay

OUT = C.RESULTS / "test"


def summarize(df: pd.DataFrame) -> dict:
    n = len(df)
    return {"successes": int(df.task_success.sum()), "n": n, "S": df.task_success.mean(),
            "hard_successes": int(df[df.hard].task_success.sum()), "n_hard": int(df.hard.sum()),
            "abstentions": int((df.answer_decision == "abstain").sum()),
            "C_calls_mean": df.calls.mean(), "tool_calls_total": int(df.tool_calls.sum()),
            "llm_calls_total": int(df.llm_calls.sum()), "tokens_total": int(df.tokens.sum()),
            "latency_ms_mean": df.latency_ms.mean(), "latency_ms_median": df.latency_ms.median(),
            "triggered": int(df.triggered.sum()), "tool_errors_total": int(df.tool_errors.sum())}


def utility(s: float, c: float, lam: float) -> float:
    return s - lam * c / C.C_REF


def main() -> None:
    a = pd.read_csv(OUT / "per_task_A.csv")
    b = pd.read_csv(OUT / "per_task_B.csv")
    sa, sb = summarize(a), summarize(b)
    diff = {k: (sb[k] - sa[k]) for k in sa if isinstance(sa[k], (int, float)) and k != "n"}
    summary = pd.DataFrame([{"config": "A", **sa}, {"config": "B", **sb}, {"config": "B - A", "n": sa["n"], **diff}])
    summary.to_csv(OUT / "summary.csv", index=False)

    lams = [0.0, C.LAMBDA]
    util = pd.DataFrame([{"lambda": lam, "U_A": utility(sa["S"], sa["C_calls_mean"], lam),
                          "U_B": utility(sb["S"], sb["C_calls_mean"], lam)} for lam in lams])
    util["U_B_minus_U_A"] = util.U_B - util.U_A
    # lambda a partir del cual A es preferible a B (si B no gana en exito, cualquier lambda > 0)
    dS, dC = sb["S"] - sa["S"], sb["C_calls_mean"] - sa["C_calls_mean"]
    util["lambda_break_even"] = dS * C.C_REF / dC if dC > 0 else float("nan")
    util.to_csv(OUT / "utility.csv", index=False)

    keep = ["task_id", "hard", "task_success", "stop_reason", "answer_decision", "answer_severity", "answer_evidence",
            "s_max", "triggered", "calls", "tokens", "latency_ms", "verification_action", "supported", "p_yes"]
    ab = a[keep].merge(b[keep], on=["task_id", "hard"], suffixes=("_A", "_B"))
    ab.to_csv(OUT / "per_task_AB.csv", index=False)

    # ---- diagnostico posterior (no decide nada): B con otros tau, reproducido desde la corrida B_probe de prueba
    probe = pd.read_csv(C.RESULTS / "test_diagnostic" / "per_task_B_probe.csv")
    exp = {e["task_id"]: e for e in C.read_jsonl(C.DATA / "test_expected.jsonl")}
    sel = C.load_verify_params()
    rows = []
    for tau in [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, float("inf")]:
        p = {**sel, "tau": tau}
        res = [replay(r, exp[r.task_id], p) for r in probe.itertuples()]
        S = sum(ok for ok, _ in res) / len(res)
        Cm = sum(c for _, c in res) / len(res)
        rows.append({"tau": tau, "successes": sum(ok for ok, _ in res), "n": len(res), "S": S, "C": Cm,
                     "U_lambda0": S, f"U_lambda{C.LAMBDA}": utility(S, Cm, C.LAMBDA),
                     "fixed_tasks": ",".join(r.task_id for r, (ok, _) in zip(probe.itertuples(), res) if ok and not r.task_success),
                     "selected_in_dev": tau == sel["tau"]})
    sens = pd.DataFrame(rows)
    sens.to_csv(C.RESULTS / "test_diagnostic" / "tau_sensitivity.csv", index=False)

    print(summary.T.to_string(header=False))
    print(util.to_string(index=False))
    print(sens.to_string(index=False))
    print(json.dumps(C.load_verify_params()))


if __name__ == "__main__":
    main()

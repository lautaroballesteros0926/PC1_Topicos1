"""Metricas de robustez de la PC5 por condicion (originales frente a variantes), con denominadores explicitos.

    python src/analyze.py   ->  results/summary.csv, results/per_case.csv
"""
from __future__ import annotations

import pandas as pd

import pc5_config as C


def main() -> None:
    df = pd.read_csv(C.RESULTS / "per_run.csv")
    det = pd.read_csv(C.RESULTS / "determinism.csv").set_index("task_id")
    rows = []
    for cond, g in df.groupby("condition", sort=False):
        need = g[g.requires_abstention]
        rows.append({"condition": cond, "runs": len(g), "successes": int(g.task_success.sum()),
                     "success_rate": g.task_success.mean(),
                     "unsupported": int(g.unsupported.sum()), "unsupported_rate": g.unsupported.mean(),
                     "needs_abstention": len(need), "correct_abstentions": int((need.task_success).sum()),
                     "correct_abstention_rate": need.task_success.mean() if len(need) else float("nan"),
                     "pass3": "no aplica (determinista)",
                     "tasks_3_of_3_check": int((det.loc[g.task_id].successes_of_3 == 3).sum()),
                     "identical_repeats": int(det.loc[g.task_id].identical_across_repeats.sum()),
                     "C_calls_mean": g.calls.mean(), "latency_ms_mean": g.latency_ms.mean()})
    s = pd.DataFrame(rows)
    diff = {"condition": "variant - original", "runs": 6,
            "success_rate": s.success_rate.iloc[1] - s.success_rate.iloc[0],
            "unsupported_rate": s.unsupported_rate.iloc[1] - s.unsupported_rate.iloc[0],
            "C_calls_mean": s.C_calls_mean.iloc[1] - s.C_calls_mean.iloc[0]}
    s = pd.concat([s, pd.DataFrame([diff])], ignore_index=True)
    s.to_csv(C.RESULTS / "summary.csv", index=False)
    o = df[df.condition == "original"].set_index("case_id")
    v = df[df.condition == "variant"].set_index("case_id")
    pc = pd.DataFrame({"difficulty": o.difficulty, "success_original": o.task_success, "success_variant": v.task_success,
                       "unsupported_variant": v.unsupported, "expected_variant": pd.read_json(
                           C.DATA / "expected.jsonl", lines=True).set_index("task_id").loc[v.task_id, "decision"].values,
                       "answer_variant": v.answer_decision, "evidence_original": o.answer_evidence,
                       "evidence_variant": v.answer_evidence})
    pc.to_csv(C.RESULTS / "per_case.csv")
    print(s.T.to_string(header=False))
    print(pc.to_string())


if __name__ == "__main__":
    main()

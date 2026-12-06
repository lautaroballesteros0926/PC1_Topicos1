"""Figuras de la PC5: fig_robustness.png (exito por caso y condicion) y fig_transfer.png (regla PC1 frente a CUSUM).
Colores validados (azul/naranja) con etiqueta directa; tinta neutra para el texto."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import pc5_config as C

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
NAMES = {"evidencia_ausente": "evidencia ausente", "distractor": "distractor", "desactualizada": "desactualizada",
         "formato": "paráfrasis (español)", "fallo_herramienta": "fallo de herramienta"}


def fig_robustness() -> None:
    df = pd.read_csv(C.RESULTS / "per_run.csv")
    cases = list(dict.fromkeys(df.case_id))
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for i, cid in enumerate(cases):
        y = len(cases) - 1 - i
        for x, cond in ((0, "original"), (1, "variant")):
            r = df[(df.case_id == cid) & (df.condition == cond)].iloc[0]
            ok = bool(r.task_success)
            ax.scatter(x, y, s=170, color=BLUE if ok else ORANGE, marker="o" if ok else "X", edgecolor="white",
                       linewidth=2, zorder=3)
            txt = "acierta" if ok else ("sin respaldo" if r.unsupported else "falla")
            if cond == "variant":
                txt += f"  (esperado: {r.answer_decision if ok else ''}".rstrip() + ")" if ok else ""
            ax.text(x + 0.07, y, "acierta" if ok else ("falla · sin respaldo" if r.unsupported else "falla"),
                    va="center", color=INK, fontsize=10)
        ax.text(-0.12, y, f"{cid} · {NAMES[r.difficulty]}", ha="right", va="center", color=INK, fontsize=10.5)
    ax.set_xlim(-1.05, 1.75)
    ax.set_ylim(-0.6, len(cases) - 0.4)
    ax.set_xticks([0, 1], ["original", "variante"])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0, labelsize=11)
    ax.xaxis.set_ticks_position("top")
    s = pd.read_csv(C.RESULTS / "summary.csv").set_index("condition")
    ax.set_title(f"Originales {int(s.loc['original','successes'])}/6 → variantes {int(s.loc['variant','successes'])}/6: "
                 "los fallos son alertas sin respaldo", loc="left", color=INK, fontsize=12, pad=28)
    fig.tight_layout()
    fig.savefig(C.RESULTS / "fig_robustness.png", dpi=160)
    plt.close(fig)


def fig_transfer() -> None:
    s = pd.read_csv(C.RESULTS / "transfer" / "transfer_series.csv", parse_dates=["date"])
    cases = pd.read_csv(C.RESULTS / "transfer" / "transfer_cases.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4), sharey=False)
    for ax, ep in zip(axes, cases.itertuples()):
        g = s[s.case == ep.case]
        ax.plot(g.t, g.close, color=INK2, lw=1.6)
        lo, hi = g.close.min(), g.close.max()
        for t in g.t[g.rule_alarm]:
            ax.axvspan(t - 0.5, t + 0.5, color=BLUE, alpha=0.18, lw=0)
        ca = g[g.cusum_alarm]
        ax.scatter(ca.t, ca.close, color=ORANGE, marker="v", s=70, zorder=3, edgecolor="white", linewidth=1)
        ax.axvline(0, color=INK, lw=1, ls="--")
        ax.set_title(f"{ep.episode} (inicio {ep.onset}, {ep.source})", loc="left", fontsize=10.5, color=INK)
        ax.grid(axis="y", color=GRID)
        ax.set_xlabel(f"días hábiles desde el inicio\nregla: retraso {ep.rule_delay_days} d, {ep.rule_false_alarm_days_pre} días de alerta previos\n"
                      f"CUSUM: retraso {ep.cusum_delay_days} d, {ep.cusum_false_alarms_pre} alarma previa", color=INK2)
    axes[0].set_ylabel("SPY (cierre)")
    fig.suptitle("Franja azul: días con alerta de la regla PC1 · triángulo naranja: alarma CUSUM · línea: inicio según el corpus",
                 x=0.01, ha="left", fontsize=11, color=INK2)
    fig.tight_layout()
    fig.savefig(C.RESULTS / "fig_transfer.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    fig_robustness()
    fig_transfer()
    print("ok")

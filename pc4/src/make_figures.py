"""Figuras de la PC4 (PNG estaticos para el cuaderno y las laminas).

    fig_trigger.png   s_max (mejor score del Cross-Encoder) por tarea de prueba frente a tau: los fallos de A quedan
                      POR ENCIMA de tau, por eso B no se activa en ellos.
    fig_cost_success.png  exito frente a costo medio: A, B y (gris, diagnostico posterior) B con otros tau.
Colores: azul/naranja validados (CVD) con etiqueta directa en cada marca; el texto va en tinta neutra.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import pc4_config as C

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def fig_trigger() -> None:
    ab = pd.read_csv(C.RESULTS / "test" / "per_task_AB.csv")
    tau = C.load_verify_params()["tau"]
    ab = ab.sort_values("s_max_A")
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for i, r in enumerate(ab.itertuples()):
        ok = bool(r.task_success_A)
        ax.scatter(r.s_max_A, i, s=90, color=BLUE if ok else ORANGE, marker="o" if ok else "X",
                   edgecolor="white", linewidth=2, zorder=3)
        label = f"{r.task_id}{' (difícil)' if r.hard else ''}" + ("" if ok else " — falla A")
        ax.text(r.s_max_A + 0.18, i, label, va="center", color=INK, fontsize=10)
    ax.axvline(tau, color=INK2, ls="--", lw=1.5)
    ax.text(tau - 0.12, len(ab) - 2.6, f"τ = {tau:g}\n(elegido en\ndesarrollo)\n\nB verifica solo\na la izquierda",
            ha="right", va="top", color=INK2, fontsize=9.5)
    ax.set_yticks([])
    ax.set_xlim(-4.5, 5.6)
    ax.set_xlabel("s_max: mejor score del Cross-Encoder en la búsqueda de evidencia (logit)")
    ax.set_title("Los fallos de A tienen alta confianza del recuperador: el disparador no los ve",
                 loc="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(C.RESULTS / "fig_trigger.png", dpi=160)
    plt.close(fig)


def fig_cost_success() -> None:
    s = pd.read_csv(C.RESULTS / "test_diagnostic" / "tau_sensitivity.csv")
    summ = pd.read_csv(C.RESULTS / "test" / "summary.csv").set_index("config")
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.grid(color=GRID, lw=1)
    ax.set_axisbelow(True)
    s = s.sort_values("C")
    ax.plot(s.C, s.S * 10, color="#9c9c9c", lw=2, ls=":", zorder=2)
    ax.scatter(s.C, s.S * 10, s=40, color="#9c9c9c", zorder=2)
    for r in s.itertuples():
        if not r.selected_in_dev and r.tau in (0.0, float("inf")):
            ax.annotate(f"τ = {'∞' if r.tau == float('inf') else f'{r.tau:g}'} (posterior)", (r.C, r.S * 10),
                        textcoords="offset points", xytext=(0, 9), ha="center", color=INK2, fontsize=9)
    for cfg, color, dy in (("A", BLUE, -16), ("B", ORANGE, 12)):
        c, k = summ.loc[cfg, "C_calls_mean"], summ.loc[cfg, "successes"]
        ax.scatter(c, k, s=110, color=color, edgecolor="white", linewidth=2, zorder=4)
        name = "A baseline (W0)" if cfg == "A" else "B verificación adaptativa (τ = −2)"
        ax.annotate(f"{name}: {int(k)}/10, {c:.1f} llamadas", (c, k), textcoords="offset points",
                    xytext=(8, dy) if cfg == "A" else (-30, 14),
                    color=INK, fontsize=10)
    ax.set_ylim(6.5, 10.0)
    ax.set_yticks([7, 8, 9, 10])
    ax.set_xlim(1.5, 6.2)
    ax.set_xlabel("costo medio C (llamadas por tarea: herramientas + inferencias del LLM)")
    ax.set_ylabel("aciertos en prueba (de 10)")
    ax.set_title("Mismo éxito, más costo; solo un τ elegido a posteriori habría ganado T04", loc="left", color=INK,
                 fontsize=12)
    ax.text(6.15, 6.7, "gris punteado: diagnóstico posterior, no se usó para decidir", ha="right", color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(C.RESULTS / "fig_cost_success.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    fig_trigger()
    fig_cost_success()
    print("ok")

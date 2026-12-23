"""Figuras del examen final, dibujadas solo desde results/tablas (sin modelos). Uso: python src/make_figures.py"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import final_config as C

BLUE, ORANGE, INK, INK2, GRID, GREY = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6", "#b9b9b9"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
TAB = C.RESULTS / "tablas"
SHORT = {"N01": "petróleo y COVID 2020", "N02": "Credit Suisse 2023", "N03": "oro, marzo 2020", "N04": "dos fechas de SPY", "N05": "distractor 2008 y 2022",
         "N06": "Coca-Cola 2022", "N07": "febrero 2018, sin evidencia", "N08": "Viernes Santo 2025", "T04": "tasas 2022", "T13": "bolsa peruana",
         "P2": "aranceles 2025", "P3v": "causa falsa, SVB"}


def save(fig, name: str) -> None:
    fig.savefig(C.RESULTS / name, dpi=170)
    plt.close(fig)


def matrix(conds: list[str], labels: list[str], name: str, width: float) -> None:
    df = pd.read_csv(TAB / "por_tarea.csv")
    ids = list(SHORT)
    fig, ax = plt.subplots(figsize=(width, 5.6))
    for i, tid in enumerate(ids):
        y = len(ids) - 1 - i - (0.5 if i >= 8 else 0)
        for x, c in enumerate(conds):
            ok = bool(df[(df.task_id == tid) & (df.condicion == c)].exito.iloc[0])
            ax.scatter(x, y, s=150, color=BLUE if ok else ORANGE, marker="o" if ok else "X", edgecolor="white", linewidth=1.5, zorder=3)
        ax.text(-0.45, y, f"{tid} · {SHORT[tid]}", ha="right", va="center", color=INK, fontsize=10.5)
    ax.axhline(3.25, color=GRID, lw=1.2, xmin=0.02)
    ax.text(len(conds) - 0.55, 11.0, "nuevas", color=INK2, fontsize=9.5, va="center"); ax.text(len(conds) - 0.55, 2.5, "regresión", color=INK2, fontsize=9.5, va="center")
    n = df.groupby("condicion").exito.sum()
    ax.set_xticks(range(len(conds)), [f"{l}\n{int(n[c])}/12" for l, c in zip(labels, conds)], color=INK)
    ax.xaxis.set_ticks_position("top"); ax.tick_params(axis="x", length=0); ax.set_yticks([])
    ax.set_xlim(-0.4, len(conds) + 0.1); ax.set_ylim(-1.0, 11.6)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    save(fig, name)


def cost_success() -> None:
    d = pd.read_csv(TAB / "exp1_resumen.csv").query("alcance == 'global'").set_index("condicion")[["S", "C_segundos"]]
    a = pd.read_csv(TAB / "exp2_ablacion.csv").query("alcance == 'global'").set_index("condicion")[["S", "C_segundos"]]
    p = pd.concat([d, a.drop("S0")])
    names = {"B0": "B0 solo Qwen", "B1": "B1 RAG con Qwen", "S0": "S0 completo", "A1": "A1 sin reranker", "A2": "A2 sin fusión"}
    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for c, r in p.iterrows():
        ax.scatter(r.C_segundos, r.S * 12, s=130, color=BLUE if c in ("S0", "A1") else GREY, edgecolor="white", linewidth=2, zorder=3)
        up = c not in ("A2", "B0")
        ax.annotate(f"{names[c]}\n{r.S * 12:.0f}/12 · {r.C_segundos:.2f} s".replace(".", ","), (r.C_segundos, r.S * 12), textcoords="offset points",
                    xytext=(0, 11 if up else -13), ha="center", va="bottom" if up else "top", color=INK, fontsize=10)
    ax.set_xscale("log"); ax.set_xlim(0.05, 90); ax.set_ylim(-1.3, 10); ax.set_yticks(range(0, 11, 2))
    ax.set_xticks([0.1, 1, 10], ["0,1 s", "1 s", "10 s"]); ax.minorticks_off()
    ax.set_xlabel("costo medio por tarea, en segundos (escala logarítmica)"); ax.set_ylabel("tareas acertadas, de 12")
    fig.tight_layout()
    save(fig, "fig_costo_exito.png")


def bootstrap() -> None:
    b = json.loads((TAB / "exp1_bootstrap.json").read_text(encoding="utf-8"))
    d, rng = np.array(b["diferencias_por_tarea"]), np.random.default_rng(b["semilla"])
    means = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(b["remuestreos"])])
    v, n = np.unique(means, return_counts=True)
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    ax.bar(v * 100, n, width=8, color=[BLUE if b["p2_5"] <= x <= b["p97_5"] else GREY for x in v])
    ax.axvline(0, color=INK2, lw=1.2, ls=":")
    ax.axvline(d.mean() * 100, color=ORANGE, lw=2)
    ax.text(d.mean() * 100 - 2, n.max() * 1.1, f"observada: {d.mean() * 100:+.1f} puntos".replace(".", ","), color=INK, ha="right", fontsize=10)
    ax.set_ylim(0, n.max() * 1.2)
    ax.set_xlabel("diferencia de éxito S0 − B1 en las 8 tareas nuevas (puntos porcentuales)"); ax.set_ylabel("remuestreos, de 2000")
    fig.tight_layout()
    save(fig, "fig_bootstrap.png")


def stages() -> None:
    rows = []
    for t in SHORT:
        r = json.loads((C.RAW / "S0" / f"{t}.json").read_text(encoding="utf-8"))
        s = r["retrieval_stage_ms"][0]
        rows.append([s["dense_ms"], s["bm25_ms"] + s["rrf_ms"], s["reranker_ms"], r["latency_ms"] - s["total_ms"]])
    m = np.array(rows).mean(axis=0)
    pd.DataFrame({"etapa": ["densa e5", "BM25 y RRF", "Cross-Encoder", "herramienta y control"], "ms_medio": m.round(2), "porcentaje": (m / m.sum() * 100).round(1)}) \
        .to_csv(TAB / "costo_por_etapa_S0.csv", index=False)
    names = ["búsqueda densa (e5)", "BM25 y fusión RRF", "reranker (Cross-Encoder)", "herramienta y control"]
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    y = np.arange(4)[::-1]
    ax.barh(y, m, color=[GREY, BLUE, ORANGE, GREY], height=0.62)
    for yi, v in zip(y, m):
        ax.text(v + m.max() * 0.012, yi, (f"{v:,.0f} ms" if v >= 10 else f"{v:.1f} ms").replace(",", " ").replace(".", ",") + (f"  ({v / m.sum() * 100:.1f} %)".replace(".", ",") if v / m.sum() >= 0.001 else "  (menos de 0,1 %)"), va="center", color=INK, fontsize=10.5)
    ax.set_yticks(y, names, color=INK); ax.tick_params(length=0); ax.set_xticks([]); ax.set_xlim(0, m.max() * 1.28)
    ax.spines["bottom"].set_visible(False); ax.spines["left"].set_visible(False)
    fig.tight_layout()
    save(fig, "fig_etapas.png")


if __name__ == "__main__":
    matrix(["B0", "B1", "S0"], ["B0", "B1", "S0"], "fig_exp1_tareas.png", 7.2)
    matrix(["S0", "A1", "A2"], ["S0", "A1\nsin reranker", "A2\nsin fusión"], "fig_exp2_tareas.png", 7.2)
    cost_success(); bootstrap(); stages()
    print("figuras listas")

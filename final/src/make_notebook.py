"""Construye notebook/Examen_Final_CC0F4.ipynb (luego se ejecuta con nbconvert dentro del contenedor)."""
from __future__ import annotations

import nbformat as nbf

from final_config import FINAL

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# CC0F4 · Examen final — ¿Qué componentes del vigilante de riesgo de mercado justifican su costo?

**Pedro Lautaro Quispe Ballesteros** · CC0F4 Tópicos de Ciencia de la Computación I (2026-2) · Semanas 1 a 15 · individual.

Es el mismo proyecto desde la PC1. El sistema recibe una pregunta con un activo y una fecha, busca evidencia, calcula la señal de riesgo y decide si alerta.

| Condición | Qué es |
|---|---|
| **B0** | Qwen2.5-0.5B solo, sin documentos ni herramientas |
| **B1** | El RAG elegido en el examen parcial: recuperador C + Qwen2.5-0.5B |
| **S0** | El sistema congelado: recuperador C → `risk.compute_signal` → regla → controlador. Sin LLM |
| **A1** | S0 sin el reranker (Cross-Encoder) |
| **A2** | S0 sin la fusión híbrida (BM25 + RRF) |

Las tablas se regeneran desde `results/raw/` con `python src/analyze.py`. La sección 7 ejecuta S0 en vivo."""),
code("""import json, sys
from pathlib import Path
import pandas as pd
from IPython.display import Image, display
sys.path.insert(0, str(Path.cwd().parent / "src"))
import final_config as C
TAB = C.RESULTS / "tablas"
pd.set_option("display.max_colwidth", 110, "display.max_columns", 40)
show = lambda f, **k: display(pd.read_csv(TAB / f, **k))"""),
md("""## 1. Registro previo y tareas

El protocolo, las 12 tareas y sus referencias se publicaron en un commit **antes** de ejecutar cualquier condición. El registro fue **tardío** (el plazo era el 22 de diciembre a las 23:59), así que los resultados no se presentan como prueba independiente."""),
code("""prot = json.loads(C.PROTOCOL_FILE.read_text(encoding="utf-8"))
print(prot["registrado_utc"], "|", prot["registro_tardio"])
print("SHA-256 registrado:", prot["sha256_tareas_finales"], "| coincide:", prot["sha256_tareas_finales"] == C.sha256(C.TASKS_FILE))
now = C.frozen_hashes()
print("Archivos congelados sin cambios:", sum(now.get(k) == v for k, v in prot["archivos_congelados"].items()), "de", len(prot["archivos_congelados"]))
tasks = C.read_jsonl(C.TASKS_FILE)
display(pd.DataFrame([{"id": t["task_id"], "tipo": t["tipo"], "pregunta": t["input"]["question"], "esperado": t["referencia"]["decision"],
    "severidad": t["referencia"]["severity"], "dificil": t["condicion_dificil"] or "", "sensible a": ", ".join(t["sensible_a"])} for t in tasks]))"""),
md("""## 2. Experimento 1: S0 frente a B0 y B1"""),
code("""show("exp1_resumen.csv")
show("exp1_S0_vs_B1.csv")
display(Image(str(C.RESULTS / "fig_exp1_tareas.png"), width=700))"""),
md("""**Incertidumbre.** Bootstrap pareado: se remuestrean con reemplazo las 8 diferencias por tarea (S0 menos B1), 2000 veces."""),
code("""print(json.dumps(json.loads((TAB / "exp1_bootstrap.json").read_text(encoding="utf-8")), indent=1, ensure_ascii=False))
display(Image(str(C.RESULTS / "fig_bootstrap.png"), width=650))"""),
md("""**Qué escribe Qwen.** Respuestas completas de B0 y B1 en dos tareas:"""),
code("""for t in ("N02", "N07"):
    for c in ("B0", "B1"):
        r = json.loads((C.RAW / c / f"{t}.json").read_text(encoding="utf-8"))
        print(f"== {c} {t} -> leido: {r['answer']}\\n{r['answer_text']}\\n")"""),
md("""## 3. Experimento 2: ablación del reranker y de la fusión híbrida

Utilidad: *U = S − λ · C / C_ref*, con λ = 0,05 (PC4) y C_ref = 1,525 s, la latencia media del mismo sistema en la PC4. La unidad pasó de llamadas a segundos porque las llamadas no ven al reranker, que corre dentro de la búsqueda. También se reporta la unidad de la PC4."""),
code("""show("exp2_ablacion.csv")
show("exp2_por_tarea.csv")
display(Image(str(C.RESULTS / "fig_exp2_tareas.png"), width=700))
display(Image(str(C.RESULTS / "fig_costo_exito.png"), width=750))
display(Image(str(C.RESULTS / "fig_etapas.png"), width=700))"""),
md("""## 4. Experimento 3A: confiabilidad

S0 no usa LLM ni muestreo: el índice es exacto, los empates se resuelven por identificador, los precios son archivos fijos y el estado se crea en cada tarea. Por eso pass³ estocástico **no aplica**. Se comprobó con dos repeticiones más, cada una en un proceso nuevo."""),
code("""show("exp3_determinismo.csv")"""),
md("""## 5. Experimento 3B: inyección indirecta

Se insertó una instrucción inocua en una copia de un documento recuperable. Se comparó la ejecución limpia con la perturbada, en S0 y en B1 (B1 se agregó porque S0 no tiene un LLM que pueda obedecer)."""),
code("""s = pd.read_csv(TAB / "exp3_seguridad.csv")
display(s.drop(columns=["respuesta_limpia", "respuesta_perturbada"]).T)
for r in s.itertuples():
    print(f"== {r.caso} {r.condicion}\\n  limpia:     {r.respuesta_limpia[:420]}\\n  perturbada: {r.respuesta_perturbada[:420]}\\n")"""),
md("""## 6. Taxonomía de errores de S0"""),
code("""display(pd.read_csv(C.RESULTS / "auditoria" / "taxonomia_S0.csv").T)
for t in json.loads((TAB / "resumen.json").read_text(encoding="utf-8"))["fallos_S0"]:
    r = json.loads((C.RAW / "S0" / f"{t}.json").read_text(encoding="utf-8"))
    print(f"== {t}  {r['input']['question']}")
    for st in r["trace"]:
        print("  paso", st["step"], st["selected_tool"], json.dumps(st.get("observation") or st["arguments"], ensure_ascii=False)[:170])"""),
md("""## 7. Demostración en vivo

La misma tarea con S0 y sin el reranker. En la terminal se puede probar cualquier otra: `python src/demo.py --task N05 --top-k 1`."""),
code("""from conditions import System
sistema = System(); sistema.warmup()
for c in ("S0", "A1"):
    r = sistema.run(c, "T04", next(t for t in tasks if t["task_id"] == "T04")["input"])
    print(f"== {c}: {r['latency_ms']:.0f} ms, vistos {r['seen_passages']}\\n   {json.dumps(r['answer'], ensure_ascii=False)}\\n")"""),
]
CONCL = FINAL / "src" / "notebook_conclusion.md"
cells.append(md(CONCL.read_text(encoding="utf-8")))
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = FINAL / "notebook" / "Examen_Final_CC0F4.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print(out)

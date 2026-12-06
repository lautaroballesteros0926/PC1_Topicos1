"""Construye notebook/PC4_verificacion_adaptativa.ipynb (luego se ejecuta con nbconvert dentro del contenedor).

    python src/make_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebook/PC4_verificacion_adaptativa.ipynb
"""
from __future__ import annotations

import nbformat as nbf

from pc4_config import PC4

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# CC0F4 · PC4 — Verificación adaptativa de alertas de riesgo de mercado

**Pedro Lautaro Quispe Ballesteros** · CC0F4 Tópicos de Ciencia de la Computación I (2026-2) · Semanas 11 y 12 · individual.

Mismo proyecto de la PC1, la PC2, el parcial y la PC3: *sistema con RAG híbrido para la detección temprana de riesgo de mercado con alertas sustentadas en evidencia*. No se construye otro sistema: se toma la versión funcional de la PC3 y se le aplica **una sola** intervención.

**Pregunta.** ¿Revisar la evidencia con Qwen *solo cuando el recuperador está inseguro* mejora la relación entre éxito y costo de las alertas?

| | A (baseline) | B (variante) |
|---|---|---|
| Qué es | Workflow W0 de la PC3 (commit `71fc880`), 12/15 en la PC3 | A + verificación adaptativa |
| Paso final | alerta citando los 3 primeros passages vistos | si `s_max < τ`, Qwen juzga cada passage visto (p(Yes)) y se citan los verificados; si ninguno pasa, se abstiene |

- **Variable que cambia:** la revisión condicionada de la evidencia antes de emitir la alerta.
- **Constantes:** tareas, corpus del parcial (21 documentos, 150 passages), recuperador C (e5 + BM25 + RRF + Cross-Encoder), `risk.compute_signal`, controlador y límites de la PC3, Qwen2.5-0.5B (misma revisión).
- **Hipótesis (refutable):** B acierta más tareas que A en la prueba, con un costo extra pequeño, porque los fallos de A son de evidencia y la confianza del Cross-Encoder los delata. Se refuta si B no gana aciertos o si su utilidad con λ > 0 es menor que la de A.
- **Por qué la señal es la evidencia y no la severidad:** la severidad sale de código determinista (lección de la PC1), así que en este sistema lo *incierto* de una alerta es su respaldo documental. En la PC3, los fallos de W0 en tareas ordinarias (T04, T08) fueron de evidencia, no de severidad."""),
code("""import json, subprocess, sys
from pathlib import Path
import pandas as pd
from IPython.display import Image, display
sys.path.insert(0, str(Path.cwd().parent / "src"))
import pc4_config as C
pd.set_option("display.max_colwidth", 80)
print("baseline A:", C.BASELINE_COMMIT)"""),
md("""## 1. Protocolo (fijado antes de la prueba)

- **Tareas:** 6 de desarrollo nuevas (pares activo-fecha que no están en la prueba) y 10 de prueba reservadas de la PC3. Tres de prueba son difíciles: T04, T08 y T15. Se dejan fuera las tareas de fallo de herramienta (T09–T12) y T14, porque fallan antes de la fase de evidencia y en ellas A y B son idénticas por construcción.
- **Éxito:** el mismo criterio de la PC3 (`pc3/src/evaluation.py::score_answer`). Para una alerta deben coincidir decisión, activo, fecha y severidad, y al menos un passage citado debe estar en el conjunto anotado del episodio. La abstención correcta (T13) cuenta como éxito.
- **Costo principal *C*:** llamadas por tarea = llamadas a herramientas + inferencias de Qwen. También se reportan tokens y latencia.
- **Utilidad:** *U = S − λ·C/C_ref*, con *C_ref* = 2 (plan mínimo: buscar y calcular) y λ = 0,05. Ese λ significa que pagar el doble de llamadas vale 5 puntos de éxito.
- **Ajuste solo en desarrollo:** τ, θ, el orden de las citas y la regla sin respaldo se eligen con las 6 tareas de desarrollo. Las referencias de prueba solo se leen al puntuar.
- **Límites:** los de la PC3 (6 pasos, 5 llamadas a herramientas, 2 048 tokens de entrada por decisión, timeout de 20 s por herramienta y 300 s por tarea). Ninguna ejecución se descarta."""),
code("""split = json.loads((C.DATA / "split.json").read_text(encoding="utf-8"))
cfg = json.loads((C.RESULTS / "declared_config.json").read_text(encoding="utf-8"))
print("desarrollo:", split["dev"]); print("prueba:", split["test"]); print("difíciles:", split["hard"])
print("declarado (UTC):", cfg["declared_at_utc"]); print(json.dumps({k: cfg[k] for k in ("verify", "cost_unit", "C_ref", "lambda")}, ensure_ascii=False, indent=1))"""),
md("""## 2. Desarrollo: elección de τ, θ, orden y regla

Primero se corre `B_probe`: Qwen juzga **todos** los passages vistos de cada alerta y no cambia ninguna respuesta. Como el recuperador y el verificador son deterministas, cada combinación de la grilla gruesa se reproduce fuera de línea (`src/select_params.py`) y después se confirma con una corrida real de B.

Gana la mayor utilidad en desarrollo. Los desempates se fijaron de antemano: menor costo, θ más cercano a 0,5, regla «abstenerse» y orden más simple. **Advertencia:** con 6 tareas, la elección depende de un solo caso (DEV6) y hay 10 combinaciones empatadas."""),
code("""sel = json.loads((C.RESULTS / "dev" / "selected_params.json").read_text())
print(json.dumps(sel, indent=1))
display(pd.read_csv(C.RESULTS / "dev" / "grid_dev.csv").head(8))
display(pd.read_csv(C.RESULTS / "dev" / "per_task_B.csv")[["task_id","task_success","s_max","triggered","calls","answer_evidence"]])"""),
md("""## 3. Prueba: A frente a B sobre las mismas 10 tareas"""),
code("""summ = pd.read_csv(C.RESULTS / "test" / "summary.csv").set_index("config")
display(summ[["successes","n","S","hard_successes","n_hard","abstentions","C_calls_mean","llm_calls_total","tokens_total","latency_ms_mean","latency_ms_median","triggered"]])
display(pd.read_csv(C.RESULTS / "test" / "utility.csv"))"""),
code("""ab = pd.read_csv(C.RESULTS / "test" / "per_task_AB.csv")
display(ab[["task_id","hard","task_success_A","task_success_B","s_max_A","triggered_B","calls_A","calls_B","latency_ms_A","latency_ms_B","answer_evidence_A","answer_evidence_B"]])"""),
code("""display(Image(str(C.RESULTS / "fig_trigger.png"))); display(Image(str(C.RESULTS / "fig_cost_success.png")))"""),
md("""**Lectura.** A y B aciertan **8/10** cada una, con 1 de 3 difíciles; B − A = 0 en éxito. B cuesta **+0,6 llamadas por tarea** (2,7 frente a 2,1), **+1 350 tokens** en total y **+885 ms** de latencia media (la mediana es igual, porque B solo se activó en una tarea).

- Con λ = 0, *U_A* = *U_B* = 0,80: empate.
- Con λ = 0,05, *U_A* = 0,7475 y *U_B* = 0,7325: gana A.

El costo extra de B tiene dos componentes que no se separan: las llamadas al LLM y la latencia de CPU de cada pasada. Ambos crecen juntos con el número de passages juzgados."""),
md("""## 4. Dos tareas analizadas

**Desfavorable para B: T01 (COVID, SPY 2020-03-16).**
- Es la única tarea de prueba en que se activa la verificación (`s_max` = −2,50 < τ = −2).
- Qwen juzga 6 passages y da p(Yes) entre 0,60 y 0,68 a los de la Fed y también a dos del artículo del VIX. Su capacidad de discriminar es baja.
- B cita D18-P05, D06-P06 y D18-P06. Sigue siendo éxito, porque D18-P05 está en el conjunto anotado, pero solo 1 de sus 3 citas está en ese conjunto, frente a 2 de 3 en A.
- Resultado: 6 inferencias más (≈ 10 s frente a 2 s) y una evidencia **menos precisa**.

**Favorable para B: no existe en la prueba.** Los dos fallos de A son de evidencia, pero el disparador no los ve:
- **T04** (2022, IWM): el recuperador pone primero passages de SVB (D17, D03) con `s_max` = −0,21 > τ. El reranker está seguro y equivocado.
- **T08** (récord del VIX): `s_max` = 1,29. Además, ninguno de los 6 passages vistos es la referencia, así que tampoco la verificación podría arreglarlo: es un fallo de recuperación.

**Diagnóstico posterior** (no se usa para decidir; τ quedó fijado en desarrollo): se reprodujo B con otros τ a partir de una corrida `B_probe` de prueba. Con τ ≥ 0 la verificación sí habría corregido T04, porque Qwen pone primero D02-P02 (0,66) y D02-P01 (0,61), que están en el conjunto anotado. Eso daría 9/10 con un costo de 3,8 o más llamadas por tarea. El verificador sirve en ese caso; lo que falla es **la señal de disparo**, que no está calibrada para los errores que importan."""),
code("""probe = pd.read_csv(C.RESULTS / "test_diagnostic" / "per_task_B_probe.csv").set_index("task_id")
for t in ("T01", "T04", "T08"):
    print(t, "s_max =", probe.loc[t, "s_max"], "p(Yes) =", probe.loc[t, "p_yes"])
display(pd.read_csv(C.RESULTS / "test_diagnostic" / "tau_sensitivity.csv"))"""),
md("""## 5. Demostración en vivo

`src/demo.py` corre A y B sobre una tarea con los mismos modelos y parámetros congelados, y muestra la traza (búsqueda, señal, puntaje del reranker, p(Yes) de Qwen y respuesta final). Se ejecuta T01, que es el caso donde se activa B."""),
code("""out = subprocess.run([sys.executable, str(C.PC4 / "src" / "demo.py"), "T01"], capture_output=True, text=True, cwd=C.PC4)
print(out.stdout[-6000:])"""),
md("""## 6. Decisión y conclusiones

**Se conserva A.** A y B aciertan lo mismo, B cuesta más y, cuando se activa, cita evidencia menos precisa. Con el λ declarado, *U_A* > *U_B*; con λ = 0 empatan y se prefiere la configuración más simple. La hipótesis queda **refutada en esta prueba**, que tiene 10 tareas y no permite conclusiones generales.

Lo que deja el experimento:
1. **La señal de dificultad es el cuello de botella.** Destinar cómputo adicional solo a los casos difíciles requiere estimar bien la dificultad (Snell et al., 2024). Aquí la confianza del Cross-Encoder no anticipa los errores de evidencia: T04 y T08 tienen puntajes altos.
2. **Un verificador de 0,5B discrimina poco:** p(Yes) se concentra entre 0,5 y 0,75 tanto para passages correctos como incorrectos. Sirvió en T04 y DEV6, pero empeoró la precisión de las citas en T01.
3. **Próxima hipótesis** (no probada): una señal de disparo que compare el episodio de la pregunta (año o evento) con el de los documentos recuperados detectaría T04 sin depender de la calibración del reranker.

**Relación con las semanas 11 y 12.**
- Semana 12: presupuesto de contexto y *test-time compute*. Aquí se calibra sin etiquetas de prueba y se compara una política fija con una adaptativa según calidad y costo.
- Semana 11: la verificación es uno de los puntos donde fallan los sistemas con varios componentes. Un verificador débil puede aprobar evidencia incorrecta, como el passage del VIX en T01.

**Fuente primaria:** Snell, C., Lee, J., Xu, K., Kumar, A. (2024). *Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters*. https://arxiv.org/abs/2408.03314 (lectura de la semana 12).

**Uso de IA:** el código, las corridas y el borrador del texto se hicieron con asistencia de Claude (Anthropic). Las decisiones de diseño (intervención, baseline, λ, uso de greedy) y la revisión son del autor."""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
(PC4 / "notebook").mkdir(exist_ok=True)
nbf.write(nb, PC4 / "notebook" / "PC4_verificacion_adaptativa.ipynb")
print("ok")

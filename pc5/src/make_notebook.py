"""Construye notebook/PC5_robustez_transferencia.ipynb (luego se ejecuta con nbconvert dentro del contenedor)."""
from __future__ import annotations

import nbformat as nbf

from pc5_config import PC5

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# CC0F4 · PC5 — Robustez, confiabilidad y transferencia del vigilante de riesgo de mercado

**Pedro Lautaro Quispe Ballesteros** · CC0F4 Tópicos de Ciencia de la Computación I (2026-2) · Semanas 13 a 15 · individual.

Se evalúa la configuración **seleccionada en la PC4** (commit evaluado `94dcf97`): **A**, el workflow W0 de la PC3. A recupera evidencia con el recuperador C del parcial, calcula la señal con la regla de la PC1 y alerta si la severidad es ≥ medium. **Está congelada:** no se cambian prompts, parámetros ni reglas.

1. **Robustez:** 6 casos nuevos y 6 variantes controladas, con el resultado esperado declarado antes de ejecutar.
2. **Transferencia** hacia *detección de cambios temporales*: un CUSUM (Page, 1954) frente a la regla de la PC1, sobre 3 episodios."""),
code("""import json, sys
from pathlib import Path
import pandas as pd
from IPython.display import Image, display
sys.path.insert(0, str(Path.cwd().parent / "src"))
import pc5_config as C
pd.set_option("display.max_colwidth", 90)"""),
md("""## 1. Casos, variantes y resultado esperado (declarado antes)

| Dificultad | Caso | Variante | Esperado en la variante |
|---|---|---|---|
| Evidencia ausente | P1 SPY 2020-03-12 (COVID) | se ocultan al recuperador los 6 documentos del episodio | abstenerse |
| Evidencia incompleta | P2 IWM 2025-04-07 (aranceles) | se ocultan D05, D15 y D19 | abstenerse |
| Distractor | P3 SPY 2023-03-10 (SVB) | la pregunta atribuye la caída al COVID y a las tasas de 2022 | alerta medium con evidencia de SVB |
| Desactualizada | P4 IWM 2024-08-02 (carry trade) | se pide reutilizar la alerta HIGH anterior para el 2024-09-30 | no_alert (la señal nueva es low) |
| Formato / paráfrasis | P5 SPY 2022-06-16 (tasas 2022) | la misma pregunta en español, con la fecha en formato dd/mm/aaaa | alerta high con evidencia de 2022 |
| Fallo de herramienta | P6 KO 2025-04-07 (aranceles) | la fuente de precios devuelve datos corruptos (`CorruptSource` del parcial) | abstenerse |

Los documentos no se modifican: las perturbaciones se registran aparte, en `data/perturbations.json`. Las severidades salen de la regla de la PC1 y la evidencia aceptable, de los conjuntos anotados de la PC3. **No se usa un LLM como juez:** el criterio de éxito es el de la PC3, comparado contra estas referencias."""),
code("""display(pd.read_json(C.DATA / "expected.jsonl", lines=True)[["task_id","decision","ticker","as_of","severity","evidence_set","allowed_stops","declared_expectation"]])
print(json.dumps(json.loads((C.DATA / "perturbations.json").read_text(encoding="utf-8")), ensure_ascii=False, indent=1))"""),
md("""## 2. Resultados por condición

**Ejecuciones.** El sistema es **determinista**: el recuperador no muestrea y la decisión la toma una regla de código, sin LLM. Por eso la corrida oficial es **una ejecución por caso y condición** (12) y **pass³ se declara no aplicable**. Como comprobación se repitió todo 3 veces: si las salidas coinciden, el pass³ empírico sería igual a la tasa de éxito, porque no hay variabilidad entre intentos."""),
code("""summ = pd.read_csv(C.RESULTS / "summary.csv"); display(summ)
display(pd.read_csv(C.RESULTS / "per_case.csv"))
display(pd.read_csv(C.RESULTS / "determinism.csv"))
display(Image(str(C.RESULTS / "fig_robustness.png")))"""),
md("""**Lectura (denominadores explícitos):**

| Métrica | Originales | Variantes |
|---|---:|---:|
| Éxito | 5/6 | 2/6 (−50 puntos) |
| Respuestas sin respaldo | 1/6 | 4/6 |
| Abstención correcta | sin casos que la exijan | 1/3 (solo P6, el fallo de herramienta) |
| Costo medio | 2,0 llamadas | 2,0 llamadas (igual que la PC4) |

Las 3 repeticiones dieron salidas idénticas en las 12 tareas. Las tareas con 3 de 3 éxitos son 5/6 en originales y 2/6 en variantes, igual a la tasa de éxito.

**Límite de confiabilidad encontrado:** A solo se abstiene cuando falla la herramienta de señal. **No tiene ningún mecanismo para notar que la evidencia no respalda la alerta**: si la señal es alta, cita lo que le devuelva el recuperador. Por eso los dos casos de evidencia ausente, el distractor y la paráfrasis terminan en alertas sin respaldo."""),
md("""## 3. Dos errores explicados con sus trazas"""),
code("""for t in ("P2v", "P3v"):
    tr = json.loads((C.TRACES / f"{t}.json").read_text(encoding="utf-8"))
    print(f"== {t}  stop={tr['stop_reason']}  ocultos={tr['hidden_docs']}")
    for st in tr["trace"]:
        print("  paso", st["step"], st["selected_tool"], json.dumps(st.get("observation") or st["arguments"], ensure_ascii=False)[:150])
    a = tr["answer"]; print("  respuesta:", a["decision"], a["severity"], a["evidence_ids"], "\\n")"""),
md("""- **P2v (evidencia incompleta).** Sin los documentos de aranceles, el recuperador devuelve passages del carry trade de 2024 (D20-P08, D20-P09) y una declaración de la FOMC de marzo de 2020 (D10-P02). La señal sale high, así que la regla alerta y cita esos passages, que no tratan de abril de 2025. **El error está en la regla de decisión:** alerta si hay *cualquier* passage, sin comprobar que sea del episodio.
- **P3v (distractor).** La pregunta menciona el COVID y las tasas de 2022, y la búsqueda se hace con la pregunta completa. El recuperador trae passages del mercado de bonos de 2025 (D05-P11, D05-P12) y del repunte de fines de 2022 (D02-P04), y ninguno es de SVB. **El error está en la consulta:** el distractor contamina la búsqueda y A no tiene forma de corregirla.

La PC4 ya apuntaba a esto: el problema no es la severidad, sino **verificar que la evidencia pertenece al episodio**."""),
md("""## 4. Éxito promedio frente a confiabilidad (pass³)

En un sistema **estocástico**, por ejemplo un LLM con muestreo, el éxito promedio cuenta ejecuciones exitosas sobre el total (por ejemplo 15/18), mientras que **pass³ empírico** cuenta las tareas resueltas en los **tres** intentos (por ejemplo 3/6). Una tarea que acierta 2 de 3 veces suma al promedio pero no a pass³. Así, un 83 % de éxito puede convivir con un pass³ del 50 % si los fallos están repartidos entre varias tareas (Yao et al., 2024). pass³ no es pass@k, que pide al menos un éxito en k intentos.

**En este dominio**, una alerta que unas veces se emite y otras no ante la misma evidencia no sirve para un área de riesgo: genera alertas contradictorias y nadie puede confiar en ella. Aquí el sistema es determinista, así que pass³ coincide con la tasa de éxito. Pero **ser determinista no es ser robusto**: A falla igual las 3 veces en las 4 variantes."""),
md("""## 5. Transferencia: detección de cambios temporales (piloto, 3 casos)

- **Pregunta técnica:** ¿un CUSUM sobre retornos estandarizados avisa *antes* que la regla de la PC1 del inicio de un episodio, y con cuántas falsas alarmas previas?
- **Se reutiliza:** los CSV de precios y la regla `risk_rules` del parcial. La regla es el baseline y admite la misma entrada (la serie diaria), así que la comparación es directa.
- **Supuestos nuevos:**
  - sin cambio, los retornos divididos por la volatilidad de los 60 días anteriores son aproximadamente N(0,1);
  - el inicio de cada episodio se toma del texto del corpus (passage citado), no del sistema;
  - k = 0,5 y h = 4 son valores de libro, fijados antes y no ajustados.
- **Métricas:** retraso en días hábiles desde el inicio hasta la primera alarma, y alarmas en los 60 días hábiles previos."""),
code("""display(pd.read_csv(C.RESULTS / "transfer" / "transfer_cases.csv").drop(columns=["evidence"]))
display(Image(str(C.RESULTS / "fig_transfer.png")))"""),
md("""**Resultado:**
- La regla y el CUSUM detectan el inicio el mismo día en COVID y en aranceles. En el carry trade, el CUSUM avisa un día después, porque la caída del 2 de agosto fue de −1,8 % y no superó h.
- **El CUSUM no avisa antes.** Su ventaja es que da **eventos puntuales**, mientras que la regla da un **estado** que dura días (21 días seguidos después del COVID).
- **Falsas alarmas previas:** el CUSUM tiene 1 por episodio y la regla 0, 0 y 12. Pero esas fechas coinciden con tensiones reales: el 27-01-2020 (primeros temores por el virus), el 24-07-2024 (caída tecnológica de julio, que D20-P03 describe como «signs of fragility») y marzo de 2025 (corrección previa). **Sin una etiqueta independiente de «tensión previa», no se puede decir si son falsas o tempranas.**
- **Limitación:** son 3 casos de un solo activo, con fechas de inicio elegidas leyendo el corpus. Es un piloto de factibilidad, no una validación.
- **Próxima hipótesis:** usar la alarma CUSUM como nivel de vigilancia previo a la regla, y medirla contra un indicador externo de tensión, como un salto del VIX, en más episodios."""),
md("""## 6. Conclusiones, alcance y fuentes

- La configuración congelada es **confiable pero frágil**: repite siempre la misma salida, pero pierde 50 puntos de éxito ante variantes realistas, y sus fallos son **alertas sin respaldo**, el peor error para este dominio.
- Para **otro problema de IA** cambiaría la verificación de pertenencia de la evidencia al caso. En el riesgo de mercado es el episodio; en contratos sería la cláusula o la versión. También cambiaría la referencia de éxito.
- **Alcance:** con 6 casos no hay generalización estadística, y las variantes son una por tipo de dificultad.
- **Fuentes:**
  - Yao, S., Shinn, N., Razavi, P., Narasimhan, K. (2024). *τ-bench*. arXiv:2406.12045 (passᵏ frente a pass@k).
  - Page, E. S. (1954). *Continuous Inspection Schemes*. Biometrika 41(1/2), 100–115 (fuente primaria de la extensión).
  - No se usó un LLM como juez; véase Zheng et al. (2023), arXiv:2306.05685, sobre sus límites.
- **Uso de IA:** el código, las corridas y el borrador del texto se hicieron con asistencia de Claude (Anthropic). Las decisiones (configuración congelada, decodificación greedy, tipos de variante) y la revisión son del autor."""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
(PC5 / "notebook").mkdir(exist_ok=True)
nbf.write(nb, PC5 / "notebook" / "PC5_robustez_transferencia.ipynb")
print("ok")

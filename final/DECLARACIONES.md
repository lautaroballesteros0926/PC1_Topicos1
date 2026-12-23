# Declaraciones · Examen final CC0F4

**Pedro Lautaro Quispe Ballesteros** · modalidad individual.

## 1. Uso de IA

Usé un asistente de IA (Claude, de Anthropic, desde Claude Code). En este examen final hizo lo siguiente:

| Parte | Qué hizo el asistente |
|---|---|
| Tareas y referencias | Propuso las 8 tareas nuevas, eligió las 4 de regresión y anotó la evidencia aceptable leyendo el corpus, antes de ejecutar nada |
| Protocolo | Redactó `config/protocolo.json`: condiciones, ablaciones, unidad de costo, hipótesis y casos de seguridad |
| Código | Escribió `final/src/` y `final/tests/` |
| Ejecución | Corrió los experimentos en Docker y guardó las salidas originales |
| Auditoría | Leyó las respuestas de B0 y B1 y las citas de todas las condiciones, y clasificó los fallos de S0 (`results/auditoria/`) |
| Textos | Redactó el borrador del informe, el README, el cuaderno y las diapositivas |

El LLM del sistema evaluado (Qwen2.5-0.5B-Instruct) corre en local y es otro modelo, distinto del asistente. No se usó un LLM como juez automático.

## 2. Código y contenido reutilizado

| Qué | De dónde | Cambios |
|---|---|---|
| Recuperador C, prompts RAG y closed-book, Qwen local, `risk.compute_signal`, regla de riesgo, corpus y precios | `parcial/` (commit `1e49928`) | ninguno, se importa |
| Controlador, herramientas, workflow W0 y criterio de éxito | `pc3/` (commit `71fc880`) | ninguno, se importa |
| `BaselineA`, `ScoredToolBox`, λ y C_ref en llamadas | `pc4/` (commit `94dcf97`) | ninguno, se importa |
| Tareas T04 y T13 | `pc4/data/` | ninguno |
| Tareas P2 y P3v | `pc5/data/` | ninguno |
| Imagen Docker | `pc4/Dockerfile` | ninguno |

Las fuentes de los documentos y sus licencias están en `parcial/data/PROCEDENCIA.md`.

## 3. Cómo se verificó

- Las severidades de referencia salen de la regla de la PC1 aplicada a los precios, sin pasar por el sistema.
- `run_final.py` se detiene si algún archivo congelado difiere de su hash registrado, y no sobrescribe salidas.
- `analyze.py` regenera todas las tablas desde `results/raw/` y comprueba que la auditoría cubra exactamente las citas emitidas y los fallos de S0.
- `pytest` (5 pruebas): requisitos del conjunto de tareas, que ningún par activo-fecha nuevo se repita, lectura de respuestas, criterio de éxito y bootstrap.

## 4. Qué hice personalmente

> **Por completar por el autor antes de registrar la entrega en Moodle.** El asistente no puede declarar en mi nombre qué revisé. Puntos que conviene confirmar: revisión de las 12 tareas y sus referencias, de la auditoría en `results/auditoria/`, de las conclusiones y del ensayo de la demostración.

## 5. Contribuciones

Trabajo individual: no hay otros integrantes.

# CC0F4 · PC4 — Verificación adaptativa de alertas de riesgo de mercado

**Pedro Lautaro Quispe Ballesteros** · CC0F4 Tópicos de Ciencia de la Computación I (2026-2) · Semanas 11 y 12 · modalidad individual.
Commit evaluado: `94dcf97` (`94dcf97d5ac8a3d431d0eef6e529e5fbd5656ec8`, repositorio `lautaroballesteros0926/PC1_Topicos1`, rama `main`). Baseline A: commit `71fc880` (PC3).

Es el mismo proyecto de la PC1, la PC2, el parcial y la PC3: *sistema con RAG híbrido para la detección temprana de riesgo de mercado con alertas sustentadas en evidencia*. El análisis completo, con salidas guardadas y una demostración en vivo, está en [`notebook/PC4_verificacion_adaptativa.ipynb`](notebook/PC4_verificacion_adaptativa.ipynb).

## 1. Pregunta, hipótesis y diseño

**Pregunta:** ¿revisar la evidencia con un LLM *solo cuando el recuperador está inseguro* mejora la relación entre éxito y costo?

| | A (baseline) | B (variante: una sola intervención) |
|---|---|---|
| Versión | Workflow W0 de la PC3, commit [`71fc880`](https://github.com/lautaroballesteros0926/PC1_Topicos1/commit/71fc88041868f680e24ba382adef857abc458904) (12/15 en la PC3), importado sin cambios desde `../pc3/src/workflow.py` | A + **verificación adaptativa** (`src/policies.py::AdaptiveVerification`) |
| Paso final | `alert` citando los 3 primeros passages vistos | Si `s_max` (mejor score del Cross-Encoder) < τ, Qwen2.5-0.5B juzga cada passage visto con p(Yes) en una sola pasada y se citan los que tienen p ≥ θ, de mayor a menor p. Si ninguno pasa, el sistema se abstiene. |

- **Constantes:** tareas, corpus del parcial, recuperador C, `risk.compute_signal`, controlador y límites de la PC3, y el modelo (misma revisión).
- **Hipótesis refutable:** B acierta más que A con un costo extra pequeño, porque los fallos de A son de evidencia y la confianza del reranker los delata. Se refuta si B no gana aciertos o si *U_B* < *U_A* con el λ declarado.
- **Por qué se verifica la evidencia y no la severidad:** la severidad es código determinista (lección de la PC1). Lo incierto de una alerta es su respaldo documental.

## 2. Protocolo

| | |
|---|---|
| Tareas | 6 de desarrollo nuevas (`data/dev_*.jsonl`) y 10 de prueba reservadas de la PC3 (`data/test_*.jsonl`). Las difíciles son T04, T08 y T15. Se excluyen T09–T12 y T14, que fallan en la herramienta antes de la fase de evidencia (ver `data/split.json`). |
| Éxito | El criterio de la PC3 (`pc3/src/evaluation.py`): decisión, activo, fecha y severidad correctos, y al menos un passage del conjunto anotado del episodio. La abstención prevista cuenta como éxito. |
| Costo *C* | Llamadas por tarea = herramientas + inferencias de Qwen. Además se reportan tokens y latencia. |
| Utilidad | *U = S − λ·C/C_ref*, con *C_ref* = 2 y λ = 0,05: pagar el doble de llamadas vale 5 puntos de éxito. Ambos valores se fijaron antes de la prueba (`results/declared_config.json`). |
| Ajuste | τ, θ, el orden de citas y la regla sin respaldo se eligieron **solo con desarrollo** (`src/select_params.py` y `results/dev/`): τ = −2, θ = 0,5, orden por p(Yes), abstenerse. |
| Límites | Los de la PC3: 6 pasos, 5 llamadas a herramientas, 2 048 tokens de entrada por decisión, 20 s por herramienta y 300 s por tarea. Ninguna ejecución se descartó. |

## 3. Resultados (prueba, 10 tareas)

| | Éxito | Difíciles | *C* (llamadas/tarea) | Inferencias LLM | Tokens | Latencia media | *U* (λ=0) | *U* (λ=0,05) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 8/10 | 1/3 | 2,1 | 0 | 0 | 1 525 ms | 0,800 | 0,7475 |
| B | 8/10 | 1/3 | 2,7 | 6 | 1 350 | 2 411 ms | 0,800 | 0,7325 |
| B − A | 0 | 0 | +0,6 | +6 | +1 350 | +885 ms | 0 | −0,015 |

La tabla por tarea está en `results/test/per_task_AB.csv` y las trazas en `results/traces/test/`.

- **Desfavorable para B, T01:** es la única tarea donde se activa B (`s_max` = −2,50). Hace 6 inferencias más (≈ 10 s frente a 2 s) y cita D06-P06 (artículo del VIX) en vez de D18-P07. Sigue acertando, pero solo 1 de sus 3 citas está en el conjunto anotado, frente a 2 de 3 en A.
- **Favorable para B: no hay en la prueba.** Los fallos de A (T04 y T08) tienen `s_max` alto (−0,21 y 1,29), así que el disparador no los ve. En T08, además, ningún passage visto es la referencia: es un fallo de recuperación.
- **Diagnóstico posterior** (`results/test_diagnostic/`, no se usó para decidir): con τ ≥ 0, Qwen habría puesto primero D02-P02 y D02-P01 en T04, lo que daría 9/10 con 3,8 o más llamadas por tarea. El verificador funciona en ese caso; **la señal de disparo no está calibrada** para los errores que importan.

![disparador](results/fig_trigger.png)
![costo-exito](results/fig_cost_success.png)

## 4. Decisión y conclusión

**Se conserva A.** Acierta lo mismo que B, cuesta menos y cita evidencia más precisa. *U_A* > *U_B* con λ = 0,05, y con λ = 0 empatan, así que se elige la configuración más simple. La hipótesis queda refutada en esta prueba de 10 tareas, que no autoriza conclusiones generales.

**Próxima hipótesis:** disparar la verificación cuando el episodio de la pregunta (año o evento) no coincida con el de los documentos recuperados, en lugar de usar la confianza del reranker.

**Semanas 11 y 12:**
- Semana 12: presupuesto de cómputo en inferencia según la dificultad, calibración sin etiquetas de prueba y comparación de calidad frente a costo.
- Semana 11: la verificación es uno de los puntos donde fallan los sistemas con varios componentes. Un verificador débil aprueba evidencia incorrecta, como D06-P06 en T01.

**Fuente primaria:** Snell, C., Lee, J., Xu, K., Kumar, A. (2024). *Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters*. arXiv:2408.03314. Su idea central es repartir el cómputo según la dificultad estimada, y aquí se ve que eso depende de que la estimación sea buena.

## 5. Reproducción

Docker, sin GPU ni API de pago. La imagen `cc0f4-pc4` sirve para la PC3, la PC4 y la PC5. Fija las versiones que registró la PC3: torch 2.14.1+cpu, transformers 5.21.0, sentence-transformers 5.7.0 y faiss 1.15.1.

```bash
cd pc4
docker compose up --build            # Jupyter en http://localhost:8892/lab
# en una terminal del contenedor (cd /workspace/repo/pc4):
python -m pytest -q tests                                  # 4 pruebas funcionales (sin modelos)
python src/build_tasks.py                                  # tareas (ya incluidas en data/)
python src/run_pc4.py --split dev --configs A B_probe      # desarrollo (~2 min en CPU)
python src/select_params.py                                # elige tau, theta, orden y regla
python src/run_pc4.py --split dev --configs A B            # confirma la configuracion elegida
python src/run_pc4.py --split test --configs A B           # prueba (se detiene si la configuracion declarada cambio)
python src/run_pc4.py --split test --configs B_probe --diagnostic   # diagnostico posterior
python src/analyze.py && python src/make_figures.py
python src/demo.py T01                                     # demostracion en vivo
```

Los modelos (Qwen2.5-0.5B-Instruct, e5-small y el Cross-Encoder del parcial) se descargan la primera vez en el volumen `cc0f4_hf`. El recuperador y el verificador son deterministas: decodificación greedy y una pasada sin muestreo.

## 6. Archivos

| Ruta | Contenido |
|---|---|
| `src/policies.py` | A (W0 importado), B (verificación adaptativa) y `ScoredToolBox` (registra los puntajes del reranker sin cambiar la salida) |
| `src/verifier.py`, `prompts/` | Verificador Qwen p(Yes) y sus prompts |
| `src/pc4_config.py` | Parámetros, *C_ref*, λ y hashes |
| `src/run_pc4.py`, `src/select_params.py`, `src/analyze.py`, `src/make_figures.py`, `src/demo.py` | Corridas, selección en desarrollo, métricas, figuras y demo |
| `data/` | Tareas, referencias y partición |
| `results/` | Configuración declarada, resultados por tarea, resúmenes, diagnóstico y trazas |
| `slides/` | Láminas de exposición (portada + 13, HTML y PDF); en `version_corta/`, la versión de 4 láminas del límite del enunciado |

## 7. Uso de IA

El código, las corridas y el borrador del texto se hicieron con asistencia de Claude (Anthropic). Las decisiones de diseño (intervención, baseline, λ, decodificación greedy) y la revisión de resultados son del autor. Trabajo individual.

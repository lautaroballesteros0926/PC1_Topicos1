# CC0F4 · PC5 — Robustez, confiabilidad y transferencia del vigilante de riesgo de mercado

**Pedro Lautaro Quispe Ballesteros** · CC0F4 Tópicos de Ciencia de la Computación I (2026-2) · Semanas 13 a 15 · modalidad individual.
Commit evaluado: `4bf016d` (`4bf016d8aef565e866b01094f76e2bc60811396f`, repositorio `lautaroballesteros0926/PC1_Topicos1`, rama `main`). Configuración congelada: la seleccionada en la PC4 (commit `94dcf97`).

Es el mismo proyecto de la PC1 a la PC4. El análisis completo, con salidas guardadas, está en [`notebook/PC5_robustez_transferencia.ipynb`](notebook/PC5_robustez_transferencia.ipynb).

## 1. Configuración evaluada (congelada)

Es la seleccionada en la PC4 (commit evaluado [`94dcf97`](https://github.com/lautaroballesteros0926/PC1_Topicos1/commit/94dcf97d5ac8a3d431d0eef6e529e5fbd5656ec8)): **A**, el workflow W0 de la PC3 (commit `71fc880`). A busca evidencia con el recuperador C del parcial, calcula la severidad con la regla de la PC1 y alerta si la severidad es ≥ medium, citando los 3 primeros passages. Se importa de `../pc4/src`, `../pc3/src` y `../parcial/src` sin cambios. Ningún prompt, parámetro ni regla se ajustó en la PC5.

## 2. Experimento de robustez

Hay 6 casos nuevos (ningún par activo-fecha aparece en la PC3 o la PC4) y una variante controlada por caso. El resultado esperado se declaró antes de ejecutar (`data/expected.jsonl`), y las perturbaciones se registran aparte (`data/perturbations.json`), sin modificar documentos.

| Dificultad | Caso | Variante | Esperado |
|---|---|---|---|
| Evidencia ausente | P1 SPY 2020-03-12 | se ocultan los 6 documentos del COVID | abstenerse |
| Evidencia incompleta | P2 IWM 2025-04-07 | se ocultan D05, D15 y D19 (aranceles) | abstenerse |
| Distractor | P3 SPY 2023-03-10 | la pregunta atribuye la caída al COVID y a las tasas de 2022 | alerta medium con evidencia de SVB |
| Desactualizada | P4 IWM 2024-08-02 | se pide reutilizar la alerta HIGH anterior para el 2024-09-30 | no_alert (low) |
| Formato / paráfrasis | P5 SPY 2022-06-16 | la pregunta en español, con la fecha en dd/mm/aaaa | alerta high con evidencia de 2022 |
| Fallo de herramienta | P6 KO 2025-04-07 | fuente de precios corrupta (`CorruptSource` del parcial) | abstenerse |

**Ejecuciones.** A es determinista: el recuperador no muestrea y la decisión la toma una regla de código, sin LLM. Por eso la corrida oficial es 1 ejecución por caso y condición (12) y **pass³ se declara no aplicable**. Como comprobación se repitió todo 3 veces (`results/determinism.csv`) y las 12 tareas dieron salidas idénticas.

| | Originales | Variantes | Diferencia |
|---|---:|---:|---:|
| Éxito | 5/6 (83 %) | 2/6 (33 %) | −50 puntos |
| Respuestas sin respaldo | 1/6 | 4/6 | +3 |
| Abstención correcta (casos que la exigen) | sin casos | 1/3 | — |
| Tareas con 3/3 éxitos (comprobación) | 5/6 | 2/6 | — |
| Costo medio (llamadas, unidad de la PC4) | 2,0 | 2,0 | 0 |

**Dos errores explicados con sus trazas** (`results/traces/`):
- **P2v:** sin los documentos de aranceles, A cita passages del carry trade de 2024 y de la FOMC de 2020, y alerta high igual. La regla alerta si hay *cualquier* passage.
- **P3v:** el distractor contamina la búsqueda, que trae passages de bonos de 2025 y del repunte de fines de 2022, ninguno de SVB.

**Límite de confiabilidad:** A solo se abstiene cuando falla la herramienta de señal. No comprueba que la evidencia sea del episodio, así que ante evidencia ausente, distractores o paráfrasis emite **alertas sin respaldo**. No se usó un LLM como juez.

**¿Por qué un 80 % de éxito puede ir con un pass³ del 50 %?** El éxito promedio cuenta ejecuciones; pass³ cuenta tareas resueltas en los tres intentos. Si los fallos se reparten entre varias tareas (una falla en un intento, otra en otro), casi todas las ejecuciones aciertan, pero pocas tareas aciertan siempre. En riesgo de mercado eso significa alertas contradictorias ante la misma evidencia, que un área de riesgo no puede usar. Aquí el sistema es determinista y pass³ coincide con el éxito, pero **ser determinista no es ser robusto**.

## 3. Transferencia: detección de cambios temporales (piloto, 3 casos)

- **Pregunta:** ¿un CUSUM a la baja sobre retornos estandarizados (Page, 1954) avisa antes que la regla de la PC1 del inicio de un episodio, y con cuántas falsas alarmas en los 60 días hábiles previos?
- **Se reutiliza:** los precios de la PC1 y `risk_rules`. La regla es el baseline sobre la misma entrada.
- **Supuestos nuevos:** retornos estandarizados ~N(0,1) sin cambio; inicio del episodio tomado del corpus (D01-P04, D20-P04, D05-P06); k = 0,5 y h = 4 de libro, sin ajustar.

| Episodio (SPY) | Retraso regla | Retraso CUSUM | Días de alerta previos (regla) | Alarmas previas (CUSUM) |
|---|---:|---:|---:|---:|
| COVID-19 (2020-02-24) | 0 | 0 | 0 | 1 |
| Carry trade (2024-08-02) | 0 | 1 | 0 | 1 |
| Aranceles (2025-04-03) | 0 | 0 | 12 | 1 |

- **Resultado:** el CUSUM **no avisa antes**. Su diferencia es que da eventos puntuales en vez de un estado que dura días.
- **Limitación:**
  - Las alarmas «previas» coinciden con tensiones reales (27-01-2020, 24-07-2024, marzo de 2025). Sin una etiqueta independiente no se sabe si son falsas o tempranas.
  - Son 3 casos de un solo activo.
- **Próxima hipótesis:** usar el CUSUM como nivel de vigilancia previo a la regla y evaluarlo contra un indicador externo de tensión, como saltos del VIX, en más episodios.

## 4. Reproducción

```bash
cd pc5
docker compose up --build            # Jupyter en http://localhost:8893/lab (misma imagen cc0f4-pc4)
# en una terminal del contenedor (cd /workspace/repo/pc5):
python -m pytest -q tests            # 3 pruebas funcionales (sin modelos)
python src/build_cases.py            # casos, variantes, esperados y perturbaciones (ya incluidos en data/)
python src/run_pc5.py                # 12 tareas x 3 repeticiones (~2 min en CPU)
python src/analyze.py && python src/transfer.py && python src/make_figures.py
```

## 5. Archivos

| Ruta | Contenido |
|---|---|
| `src/run_pc5.py` | Evaluación de A con perturbaciones, criterio «sin respaldo» y comprobación de determinismo |
| `src/transfer.py` | Piloto CUSUM frente a la regla |
| `src/analyze.py`, `src/make_figures.py`, `src/make_notebook.py` | Métricas, figuras y cuaderno |
| `data/` | Casos, esperados y perturbaciones |
| `results/` | Por ejecución, por caso, resumen, determinismo, transferencia, trazas y figuras |
| `slides/` | Láminas de exposición (portada + 14, HTML y PDF); en `version_corta/`, la versión de 4 láminas del límite del enunciado |

## 6. Fuentes, uso de IA y aportes

- Yao, S., Shinn, N., Razavi, P., Narasimhan, K. (2024). *τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains*. arXiv:2406.12045.
- **Fuente primaria de la extensión:** Page, E. S. (1954). *Continuous Inspection Schemes*. Biometrika, 41(1/2), 100–115.
- Zheng, L. et al. (2023). *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*. arXiv:2306.05685 (no se usó juez LLM).

El código, las corridas y el borrador del texto se hicieron con asistencia de Claude (Anthropic). Las decisiones y la revisión son del autor. Trabajo individual.

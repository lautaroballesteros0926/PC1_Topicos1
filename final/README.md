# CC0F4 · Examen final — ¿Qué componentes del vigilante de riesgo de mercado justifican su costo?

**Pedro Lautaro Quispe Ballesteros** · CC0F4 Tópicos de Ciencia de la Computación I (2026-2) · Semanas 1 a 15 · modalidad individual.

Es el mismo proyecto desde la PC1. El sistema recibe una pregunta con un activo y una fecha, busca evidencia, calcula la señal de riesgo y decide si alerta.

| Entregable | Enlace |
|---|---|
| Informe | [`INFORME.md`](INFORME.md) |
| Cuaderno con salidas | [`notebook/Examen_Final_CC0F4.ipynb`](notebook/Examen_Final_CC0F4.ipynb) |
| Diapositivas | [`slides/Examen_Final_CC0F4.pdf`](slides/Examen_Final_CC0F4.pdf) |
| Declaraciones | [`DECLARACIONES.md`](DECLARACIONES.md) |

## 1. Registro previo

- **Commit de registro:** [`60978071c80e0a26f498ba33e98c382f03fa3c77`](https://github.com/lautaroballesteros0926/PC1_Topicos1/commit/60978071c80e0a26f498ba33e98c382f03fa3c77). Contiene S0 congelado, las variantes, las 12 tareas, sus referencias y el [protocolo](config/protocolo.json).
- **SHA-256 de `data/tareas_finales.jsonl`:** `486796dc06c4dfbf138b9a63a5b9b2b192d9fb099c8817bde38365f7990762aa`
- **El registro fue tardío.** El plazo era el 22 de diciembre a las 23:59 y se publicó el 23 a la 01:39, antes de ejecutar las condiciones. Por eso los resultados **no se presentan como prueba independiente**.
- Después del registro no cambió ninguna tarea, referencia ni archivo congelado (34 hashes). Lo que se agregó: salidas, auditoría, figuras, cuaderno y textos.

## 2. Resultado en breve

| Condición | Éxito | Tareas nuevas | Costo medio | Utilidad (λ = 0,05) |
|---|---:|---:|---:|---:|
| B0 · Qwen2.5-0.5B solo | 1/12 | 0/8 | 20,20 s | – |
| B1 · RAG del parcial con Qwen | 2/12 | 2/8 | 18,67 s | – |
| **S0 · sistema congelado** | **8/12** | **6/8** | 1,71 s | 0,610 |
| A1 · S0 sin el reranker | 8/12 | 5/8 | 0,11 s | 0,663 |
| A2 · S0 sin la fusión híbrida | 7/12 | 5/8 | 1,67 s | 0,529 |

La utilidad se definió para la ablación, por eso no se calcula en B0 y B1.

**Recomendación** (no implementada ni validada): retirar el reranker por defecto, conservar BM25 + RRF, decidir con la señal más reciente y abstenerse cuando la evidencia sea de otro episodio.

## 3. Matriz de decisiones

«Observado» es evidencia experimental de este repositorio; «hipótesis» es algo que no se probó.

| Componente o decisión | Semana | Evaluación | Evidencia anterior | Evidencia final | Decisión recomendada |
|---|---|---|---|---|---|
| **Unidad I** | | | | | |
| Qwen2.5-0.5B para juzgar la severidad | 1 a 3 | PC1 | Dijo `low` en los 8 casos: 3/8 ([PC1](../results/exp1_prompt.csv)) | B0: 1/12, y 10 de 10 respuestas auditables sin respaldo ([tabla](results/tablas/exp1_resumen.csv)) | **Retirado** desde el parcial. La severidad la calcula código |
| Decoding greedy | 2 | PC1, EP | Con sampling, 3 de 40 salidas inválidas y etiquetas que cambian con la semilla ([PC1](../results/exp3_decoding.csv)) | Mismo decoding en B0 y B1. S0 no genera texto | **Conservar** donde haya LLM |
| Salida estructurada y validación | 3 y 6 | PC1, EP, PC3 | JSON Schema: 0/8 → 8/8 válidas ([PC1](../README.md)). Contratos: 16/16 escenarios ([EP](../parcial/results/exp3)) | N08: el contrato rechaza el Viernes Santo y S0 se abstiene. Sin contrato, Qwen copió las opciones «ALERT, NO_ALERT» en 4 de 12 respuestas de B0 ([B0](results/raw/B0)) | **Conservar** |
| Consulta estructurada con LLM | 3 | PC2, EP | Recall@3 0,833 → 0,667; copió la consulta en 20 de 25 ([PC2](../pc2/results/exp1_consulta.csv), [EP](../parcial/README.md)) | No se usa | **Retirada** en el parcial |
| **Unidad II** | | | | | |
| Segmentación de 180 palabras, solape de 1 passage | 4 | PC2 | Recall@3 0,833 / 0,833 / 0,917 con 100 / 180 / 320 palabras ([PC2](../pc2/results/exp2_chunking.csv)) | Constante en todas las condiciones | **Conservar**; sin evidencia para cambiarla |
| Recuperación densa (e5 + FAISS exacto) | 4 | PC2, EP | Recall@3 0,310 sola ([EP](../parcial/results/exp1/summary.csv)) | 86 ms, 5 % del tiempo de S0 ([etapas](results/tablas/costo_por_etapa_S0.csv)) | **Conservar** |
| **Fusión BM25 + RRF** (ablación A2) | 5 | EP | Recall@3 0,310 → 0,382; el intervalo incluye el cero | Sin ella: 8 → 7 aciertos; pierde N03 y P2, gana P3v. Cuesta 0,7 ms ([ablación](results/tablas/exp2_ablacion.csv)) | **Conservar** |
| **Reranker Cross-Encoder** (ablación A1) | 5 | EP | Recall@3 0,382 → 0,442, unas 46 veces más lento que la densa | Sin él: 8 → 8; pierde N05, gana T04. Es el 92,4 % del tiempo ([ablación](results/tablas/exp2_ablacion.csv)) | **Retirar por defecto** |
| RAG generativo con Qwen | 5 y 7 | EP | 2/10 correctas, 1/13 citas correctas | B1: 2/12, 5 de 14 citas respaldan, 18,67 s ([tabla](results/tablas/exp1_resumen.csv)) | **Retirado** desde la PC3 |
| Citar los 3 primeros passages | 7 | PC3 | 12/15 en la PC3 | Solo 8 de 30 citas de S0 respaldan el episodio ([citas](results/auditoria/citas.csv)) | **Simplificar**: citar solo los del episodio (hipótesis) |
| **Unidad III** | | | | | |
| Herramienta `risk.compute_signal` | 6 | EP | 8/8 casos de la PC1 reproducidos ([EP](../parcial/results/exp3)) | S0 acierta 6 tareas de alerta con ella; B1, que no la tiene, ninguna ([S0 y B1](results/tablas/exp1_S0_vs_B1.csv)) | **Conservar** |
| Workflow fijo frente a agente con Qwen | 9 | PC3 | 12/15 frente a 1/15 ([PC3](../pc3/README.md)) | El workflow es S0: 8/12 sin LLM | **Conservar** el workflow; agente **retirado** |
| Controlador con presupuestos y paradas | 9 | PC3 | 7/7 pruebas de robustez | Ninguna ejecución de S0 pasó de 4 pasos; SEG2 no abrió la herramienta pedida ([seguridad](results/tablas/exp3_seguridad.csv)) | **Conservar** |
| Regla «decide la señal más grave» | 10 | PC3 | Correcta en T07, que compara dos activos | Falla en N04, que compara dos fechas ([traza](results/raw/S0/N04.json)) | **Cambiar** a la fecha más reciente (hipótesis) |
| Memoria episódica y semántica | 10 | PC3 | El agente nunca citó un recuerdo; la memoria ayudó solo a un lector sin LLM (0,56 → 1,00) | No se usa: cada tarea trae su activo y su fecha | **Retirada** en la PC3 |
| Coordinación multiagente | 11 | – | No se construyó: el agente único ya fallaba por el modelo | Sin evidencia final | **No incorporar** |
| **Intervención de la PC4:** verificación adaptativa con Qwen | 12 | PC4 | 8/10 con y sin ella; 2,7 frente a 2,1 llamadas; utilidad 0,7325 frente a 0,7475 ([PC4](../pc4/results/test)) | No se incorporó. T04 sigue fallando | **Retirada** en la PC4 |
| Comprobar que la evidencia sea del episodio | 13 | PC5 | Variantes: 2/6, con 4 alertas sin respaldo ([PC5](../pc5/results/per_case.csv)) | N07, T04 y P3v fallan por lo mismo ([taxonomía](results/auditoria/taxonomia_S0.csv)) | **Agregar** (hipótesis) |
| **Unidad IV** | | | | | |
| Aprendizaje contrastivo | 14 | PC2, EP | e5 se entrenó con pares de textos, el mismo principio que CLIP usa con imagen y texto | Es la búsqueda densa de S0 | **Conservar** e5 |
| **Transferencia de la PC5:** detección de cambios con CUSUM | 15 | PC5 | No avisó antes que la regla en 3 episodios; 1 alarma previa en cada uno ([PC5](../pc5/results/transfer/transfer_cases.csv)) | No se incorporó | **No incorporar** al sistema; queda como piloto |
| CLIP y RAG multimodal | 14 y 15 | – | Sin experimento | Sin evidencia final | **No aplica** (ver abajo) |

**Por qué la multimodalidad no es pertinente aquí.** Los 150 passages son texto y los precios son series numéricas exactas. Una imagen del gráfico de precios sería una copia con menos precisión de un dato que la herramienta ya calcula. Se justificaría si la evidencia estuviera solo en figuras, por ejemplo los gráficos de los informes de la Reserva Federal, que el corpus no incluye.

## 4. Cómo abrirlo

Requisito: Docker Desktop abierto.

```bash
cd final
docker compose up -d
```

Abrir <http://localhost:8894/lab/tree/notebook/Examen_Final_CC0F4.ipynb>. Ya trae las salidas guardadas. Para detenerlo: `docker compose down`.

La imagen es la misma de la PC4 y la PC5 (`cc0f4-pc4`). La primera vez se construye y los modelos se descargan al volumen `cc0f4_hf` (unos 1,9 GB).

## 5. Comandos

En una terminal del contenedor, en `/workspace/repo/final`:

| Qué | Comando |
|---|---|
| **Ejecutar una tarea y condición** (demostración) | `python src/demo.py --task T04 --condition S0` |
| Modificarla en vivo | `python src/demo.py --task T04 --condition A1`, `--top-k 1 --cited 1`, `--max-steps 2` |
| Una pregunta nueva | `python src/demo.py --question "..." --ticker SPY --as-of 2020-03-20` |
| **Regenerar métricas, tablas e intervalo** (sin modelos) | `python src/analyze.py` |
| Regenerar figuras | `python src/make_figures.py` |
| Pruebas (5) | `python -m pytest -q tests` |
| Repetir los experimentos | `python src/run_final.py --conditions S0 A1 A2 B0 B1`, `--determinism`, `--security` |

`run_final.py` no sobrescribe salidas y se detiene si un archivo congelado cambió. S0, A1 y A2 tardan menos de 2 minutos en total; B0 y B1, unos 8 minutos en CPU.

## 6. Archivos

| Ruta | Contenido |
|---|---|
| `config/protocolo.json` | Condiciones, ablaciones, hipótesis, métricas, costos, límites y hashes |
| `data/` | Las 12 tareas con sus referencias y los 2 documentos perturbados |
| `src/` | `conditions.py` (B0, B1, S0, A1, A2), `run_final.py`, `analyze.py`, `demo.py`, figuras y cuaderno |
| `results/raw/` | Una salida por ejecución: entrada, traza, evidencia, puntajes, respuesta, costos y tiempos |
| `results/auditoria/` | Auditoría de afirmaciones y citas, y taxonomía de fallos |
| `results/tablas/` | Tablas regeneradas por `analyze.py` y `make_figures.py` |
| `results/manifiestos/` | Entorno y versiones de cada corrida |

S0 importa módulos sin modificarlos de [`../parcial/src`](../parcial/src), [`../pc3/src`](../pc3/src) y [`../pc4/src`](../pc4/src).

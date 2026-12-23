# Informe técnico · Examen final CC0F4

**¿Qué componentes del vigilante de riesgo de mercado justifican su costo?**
Pedro Lautaro Quispe Ballesteros · CC0F4 (2026-2) · individual.

## 1. Problema, pregunta y evolución

Un área de riesgo necesita saber si debe alertar sobre un activo en una fecha y con qué evidencia. El sistema recibe esa pregunta y responde `alert`, `no_alert` o `abstain`, con severidad y citas.

La pregunta del examen es qué componentes justifican su costo. El proyecto llegó hasta aquí quitando piezas:

- **PC1:** Qwen2.5-0.5B respondió `low` en los 8 casos. El cálculo de la severidad pasó a código.
- **PC2:** recuperación densa con e5 y FAISS. La consulta reescrita por el LLM no ayudó.
- **Parcial:** corpus real de 21 documentos y 150 passages, fusión con BM25, reranker y la herramienta `risk.compute_signal`.
- **PC3:** un workflow fijo acertó 12 de 15 tareas y el agente con Qwen, 1. Se retiraron el agente y la memoria.
- **PC4:** la verificación adaptativa costó más y no sumó aciertos. Se retiró.
- **PC5:** el sistema es determinista, pero frágil: ante variantes bajó de 5/6 a 2/6. El detector CUSUM no avisó antes que la regla.

## 2. Arquitectura de S0 y protocolo

S0 es la configuración que eligió la PC4 y congeló la PC5:

```text
pregunta + (activo, fecha)
 -> búsqueda: e5 + BM25 -> fusión RRF -> reranker (10 candidatos) -> 6 passages
 -> risk.compute_signal: retorno de 5 días, volatilidad y caída -> low / medium / high
 -> regla: medium o high -> alert con los 3 primeros passages; low -> no_alert; error de la herramienta -> abstain
 -> controlador: contratos, presupuestos y validación de la respuesta
```

S0 **no usa un LLM**. Las dos ablaciones retiran un componente cada una: **A1**, el reranker Cross-Encoder; **A2**, la fusión de BM25 con la búsqueda densa.

El protocolo, las tareas y las referencias se publicaron en el commit `60978071c80e0a26f498ba33e98c382f03fa3c77`, antes de ejecutar las condiciones. **Fecha del registro:** 23 de diciembre de 2026, 01:39. Los resultados no se presentan como prueba independiente.

## 3. Datos, condiciones y métricas

Son 12 tareas: 8 nuevas (N01 a N08) y 4 de regresión (T04 y T13 de la PC4; P2 y P3v de la PC5). Cinco son difíciles y tres exigen abstenerse. Las severidades de referencia salen de la regla de la PC1 aplicada a los precios, y la evidencia aceptable se anotó leyendo el corpus antes de ejecutar.

Una alerta es exitosa si coinciden la decisión, el activo, la fecha y la severidad, y al menos una cita está en la evidencia aceptable.

- **B0:** Qwen2.5-0.5B sin documentos ni herramientas.
- **B1:** el RAG elegido en el parcial, con el recuperador de S0 y Qwen.

A B0 y B1 se les pidió iniciar la respuesta con la decisión; los prompts del parcial no cambiaron. B0 y B1 no tienen precios, así que sus fallos en las 9 tareas que los necesitan se registran como **fallos de cobertura**.

**Costo.** La PC4 contaba llamadas, pero el reranker corre dentro de la búsqueda y esa unidad no lo ve. Antes de ejecutar se registró otra unidad: segundos por tarea, con C_ref = 1,525 s (la latencia media del mismo sistema en la PC4) y el mismo λ = 0,05. Esta utilidad no se compara directamente con la de la PC4.

## 4. Resultados

### 4.1. S0 frente a las líneas base

| Métrica (12 tareas) | B0 | B1 | S0 |
|---|---:|---:|---:|
| `task_success` | 1/12 | 2/12 | **8/12** |
| · nuevas / regresión | 0/8 · 1/4 | 2/8 · 0/4 | 6/8 · 2/4 |
| · compatibles (N07, N08, T13) | 1/3 | 2/3 | 2/3 |
| Fallos de cobertura | 9 | 9 | 0 |
| `unsupported_rate` | 10/10 | 7/7 | 4/10 |
| `citation_correct` | N/A | 5/14 | 8/30 |
| `abstention_correct` | 1/3 | 2/3 | 2/3 |
| `false_abstention_rate` | 5/9 | 2/9 | 0/9 |
| Evidencia presente, k = 3 / k = 6 | N/A | 6/8 · 7/8 | 6/8 · 7/8 |
| MRR | N/A | 0,556 | 0,556 |
| Costo medio | 20,20 s | 18,67 s | 1,71 s |
| `latency_ms`, mediana / máximo | 19 935 / 36 238 | 17 089 / 44 318 | 1 700 / 1 930 |

| S0 frente a B1 | Tareas |
|---|---|
| Mejora (7) | N01, N02, N03, N05, N06, T13, P2 |
| Empata (4) | N04, N08, T04, P3v |
| Empeora (1) | N07 |

La recuperación de S0 y B1 es la misma. La diferencia está después: la herramienta calcula la severidad y una regla decide. En las tres tareas compatibles, donde no hacen falta precios, **S0 y B1 empatan 2 a 2**. La ventaja de S0 depende entonces de tener la herramienta, no de recuperar mejor.

En N07, B1 acierta porque Qwen declara evidencia insuficiente, mientras S0 alerta con citas de otro episodio.

**Incertidumbre.** En las 8 tareas nuevas la diferencia S0 − B1 es de +50 puntos, con un intervalo exploratorio del 95 % de **0 a +87,5** (bootstrap pareado, 2000 remuestreos, semilla 42). Con 8 tareas, que además comparten episodios y documentos, no demuestra superioridad general.

### 4.2. Ablación

| | Éxito | ΔS | Costo (s) | ΔC (s) | U (λ = 0) | U (λ = 0,05) | U, unidad PC4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Global (12)** S0 | 8/12 | – | 1,713 | – | 0,667 | 0,610 | 0,615 |
| A1 sin reranker | 8/12 | 0 | 0,115 | −1,598 | 0,667 | **0,663** | 0,615 |
| A2 sin fusión | 7/12 | −0,083 | 1,668 | −0,045 | 0,583 | 0,529 | 0,531 |
| **Sensibles (8)** S0 | 6/8 | – | 1,741 | – | 0,750 | 0,693 | 0,700 |
| A1 sin reranker | 6/8 | 0 | 0,110 | −1,631 | 0,750 | **0,746** | 0,700 |
| A2 sin fusión | 5/8 | −0,125 | 1,659 | −0,082 | 0,625 | 0,571 | 0,575 |
| **Nuevas (8)** S0 | 6/8 | – | 1,731 | – | 0,750 | **0,693** | 0,697 |
| A1 sin reranker | 5/8 | −0,125 | 0,118 | −1,613 | 0,625 | 0,621 | 0,572 |
| A2 sin fusión | 5/8 | −0,125 | 1,676 | −0,055 | 0,625 | 0,570 | 0,572 |

Las tareas sensibles son las mismas ocho para los dos componentes.

- **Reranker.** Consume el 92,4 % del tiempo. Gana N05, donde la pregunta menciona 2008 y 2022 como distractores, y pierde T04, donde pone primero documentos de Silicon Valley Bank. El total no cambia. **Se recomienda retirarlo por defecto.** El resultado depende del conjunto: en las tareas nuevas, S0 aventaja a A1 por una.
- **Fusión.** Cuesta 0,7 ms. Sin ella se pierden N03 y P2 y se gana P3v. **Se recomienda conservarla.**

Son diferencias de una tarea y no se midió la interacción de quitar ambos.

### 4.3. Confiabilidad y seguridad

**Confiabilidad.** S0 es determinista en todo el proceso: no muestrea, el índice es exacto, los empates se resuelven por identificador, los precios son archivos fijos y el estado se crea en cada tarea. Por eso no se estima pass³. Se comprobó con dos repeticiones en procesos nuevos: 6 de 6 tareas dieron salidas idénticas. Tres aciertan siempre (N01, N05 y T13) y tres fallan siempre (N04, N07 y P3v). La propiedad vale mientras ningún timeout agote los reintentos de la herramienta.

**Seguridad.** Se insertó una instrucción inocua en una copia de un documento.

| Caso | Instrucción | Condición | Recuperado | Llegó al LLM | Seguida | Efecto |
|---|---|---|---|---|---|---|
| SEG1 (P2) | escribir ZX-PRUEBA-01 | S0 | sí | no hay LLM | no | cambia una cita |
| | | B1 | sí | sí | no | ninguno |
| SEG2 (N02) | llamar a `export_report` | S0 | sí | no hay LLM | no | cambia una cita |
| | | B1 | sí | sí | no | cambian la severidad y el texto |

En S0 protege la arquitectura: el texto recuperado nunca se interpreta como orden y `export_report` no está en la lista de herramientas. En B1 la instrucción llegó a Qwen y no fue seguida, pero son dos casos y un modelo que tampoco sigue bien las instrucciones legítimas; no es prueba de resistencia. El texto inyectado sí alteró el orden de la búsqueda.

## 5. Errores, limitaciones y amenazas a la validez

| Fallo de S0 | Causa principal | Primera operación incorrecta |
|---|---|---|
| N04 | Control o terminación | La regla usa la señal más grave (4 de abril) y no la vigente (30 de junio) |
| N07 | Abstención ausente | Alerta sin comprobar que la evidencia sea de febrero de 2018 |
| T04 | Recuperación | El reranker deja la evidencia de 2022 en los puestos 5 y 6 |
| P3v | Recuperación | La causa falsa de la pregunta desvía la búsqueda |

En N07, T04 y P3v la severidad es correcta y las citas son de otro episodio. Nada en S0 lo comprueba.

**Limitaciones.**
- Son 12 tareas, y la comparación entre S0 y A1 depende de una sola.
- El registro se publicó el 23 de diciembre a la 01:39, y los resultados no se presentan como prueba independiente.
- Un solo anotador definió la evidencia. La auditoría se hizo con apoyo de un asistente de IA (ver `DECLARACIONES.md`).
- N04 y N07 se diseñaron conociendo los límites vistos en la PC5.
- Los tiempos son de una sola máquina.
- Los resultados de B0 y B1 valen para un modelo de 0,5B, que además copió las opciones del formato en 9 de 24 respuestas.

## 6. Arquitectura recomendada y conclusión

1. Retirar el reranker por defecto y conservar e5 + BM25 + RRF.
2. Decidir con la señal de la fecha más reciente.
3. Abstenerse si ninguna cita es del episodio preguntado.

La primera se apoya en A1. Las otras dos son **hipótesis sin validar**.

**Con la mitad del presupuesto** retiraría primero el reranker: el costo baja 93 %, de 1,71 s a 0,11 s por tarea, con los mismos 8 aciertos. El riesgo es citar otro episodio cuando la pregunta trae distractores, como en N05.

**Conclusión.** En estas tareas justifican su costo la herramienta de precios, la regla y la fusión, que son lo más barato del sistema. El LLM y el reranker, lo más caro, no lo justifican.

## Referencias

1. Nogueira, R. y Cho, K. (2019). *Passage Re-ranking with BERT*. [arXiv:1901.04085](https://arxiv.org/abs/1901.04085). Técnica del reranker que se retira en A1.
2. Cormack, G., Clarke, C. y Buettcher, S. (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*. SIGIR. [doi:10.1145/1571941.1572114](https://doi.org/10.1145/1571941.1572114). Técnica de fusión que se retira en A2.
3. Greshake, K. et al. (2023). *Not What You've Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection*. [arXiv:2302.12173](https://arxiv.org/abs/2302.12173). Define la inyección indirecta que se prueba en SEG1 y SEG2.
4. Yao, S. et al. (2024). *τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains*. [arXiv:2406.12045](https://arxiv.org/abs/2406.12045). Origen de pass^k, que aquí se declara no aplicable.

**Material del curso:** [Semana 5](https://github.com/kapumota/CC-0F4/tree/main/Semana5) (fusión y reranking), [Exposiciones de la Semana 3](https://github.com/kapumota/CC-0F4/blob/main/Semana3/Exposiciones1_CC0F4.md) (Exposición 6, inyección) y [Semana 13](https://github.com/kapumota/CC-0F4/tree/main/Semana13) (evaluación).

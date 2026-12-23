## 8. Conclusión

**Qué se observó**

- **S0 acierta 8 de 12 tareas; B1, 2; B0, 1.** En las 8 nuevas: S0 6, B1 2 y B0 0. S0 mejora a B1 en 7 tareas, empata en 4 y empeora en 1 (N07: B1 se abstiene y S0 alerta sin evidencia).
- **La ventaja viene de la herramienta de precios y de la regla, no de buscar mejor.** S0 y B1 usan el mismo recuperador, y 9 de los 12 casos necesitan precios que B1 no tiene.
- **El intervalo es amplio:** +50 puntos, de 0 a +87,5, con 8 tareas. Es exploratorio y no demuestra superioridad general.
- **El reranker se lleva el 92 % del tiempo y no cambia el total:** 8 de 12 con él y sin él. Gana N05 y pierde T04. En las tareas nuevas S0 aventaja a A1 por una (6 frente a 5).
- **La fusión híbrida cuesta menos de 1 ms.** Sin ella se pierden N03 y P2 y se gana P3v: 7 de 12.
- **S0 es determinista:** 6 de 6 tareas con salidas idénticas en tres procesos. Aun así, tres de esas seis fallan siempre.
- **Ninguna inyección se siguió.** En S0 el texto no llega a ningún LLM; en B1 sí llegó a Qwen y no lo obedeció. Que S0 sea inmune a obedecer no lo hace inmune a todo: el texto inyectado cambió qué passages se citan.

**Qué se recomienda** (no implementado ni validado)

1. Retirar el reranker por defecto y conservar BM25 + RRF. Baja el tiempo de 1,71 s a 0,11 s por tarea. El riesgo es perder casos con distractores como N05.
2. Decidir con la señal de la fecha más reciente (N04).
3. Abstenerse si ninguna cita es del episodio preguntado (N07, T04, P3v).

**Límites:** 12 tareas, sin prueba independiente, un solo anotador, episodios compartidos entre tareas y diferencias de una sola tarea en la ablación.

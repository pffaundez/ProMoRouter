# RQ3 · Tareas externas para ProMoRouter v2

Selecciono dos tareas para medir generalización zero-shot de Lite y los baselines conjuntos de RQ1. Las dos usan selección de opción y requieren tipos distintos de razonamiento.

| Tarea | Fuente | Habilidad |
|---|---|---|
| BBH Logical Deduction, cinco objetos | [logical_deduction_five_objects](https://github.com/suzgunmirac/BIG-Bench-Hard/blob/main/bbh/logical_deduction_five_objects.json) | Deducir un orden a partir de restricciones explícitas. |
| MMLU Professional Law | [professional_law, split test](https://huggingface.co/datasets/cais/mmlu/tree/main/professional_law/test) | Aplicar conocimiento jurídico para resolver una pregunta de opción múltiple. |

## Protocolo acordado

- Ajusto los routers con las cuatro tareas originales y congelo sus pesos antes de evaluar las consultas externas. La evaluación es zero-shot y mantiene los nueve modelos y las cuatro estrategias de prompting de RQ1.
- Incluyo la misma instrucción de salida dentro de cada consulta, con la letra de la opción elegida al final. Conservo las plantillas de prompting.
- Mido exactitud de la opción final y reporto calidad, coste y recompensa a λ=0.5 por tarea.
- Antes de correr, fijo las revisiones de los datasets y las consultas de evaluación, preparo sus embeddings y compruebo cómo registrar las acciones elegidas para el cálculo offline. El [runner existente](../run_rq1_external_tasks.py) es el punto de partida.

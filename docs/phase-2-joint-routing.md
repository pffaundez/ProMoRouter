# Fase 2 de ProMoRouter

Congelo los resultados y el protocolo de ProMoRouter v2 como referencia para un
siguiente paper. La pregunta de la fase 2 es si podemos conservar la recompensa
de Lite con cero consultas de soporte y aprovechar unas pocas observaciones
cuando se incorpora un LLM al pool.

- **Corrección local de Lite con incertidumbre.** Mantengo el scorer congelado.
  Estimo el error de predicción para las parejas con LLM nuevo a partir de
  consultas de soporte similares. Reduzco la corrección cuando hay poca
  evidencia y comparto información entre prompts del mismo modelo. Con
  (k=0) reproduzco las decisiones de Lite.
- **Scorer factorial de bajo rango.** Separo compatibilidad consulta–prompt,
  consulta–modelo e interacción prompt–modelo. Inicializo el vector de un LLM
  nuevo a partir de su descripción y evalúo qué aporta modificar solo ese
  vector con soporte.
- **Bosque de ranking.** Uso un scorer compartido sobre atributos de consulta,
  prompt y modelo para probar si ordenar bien las parejas requiere un MLP.

Comenzaría con la corrección local y mantendría fijo el protocolo 6+3.
Mediría recompensa final, cambio frente a cero soporte y recompensa ganada o
perdida en las consultas donde cambia la decisión. Compararía también con los
candidatos nuevos enmascarados para estimar el valor de tenerlos disponibles.
Esta fase queda pendiente para el próximo paper.

El [piloto factorial en RQ1](decisions.md#d-055--evaluar-un-scorer-factorial-como-candidato-para-rq1)
prueba esta arquitectura con modelos conocidos. La evaluación con modelos
no vistos y soporte pertenece a la fase 2.

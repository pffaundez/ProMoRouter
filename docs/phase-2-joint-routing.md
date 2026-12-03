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

## Comparación adicional para RQ1 de v2

Reutilizo baselines conjuntos existentes en el repositorio. Joint GNN ya está
en los resultados congelados. Agrego Edge-GNN histórico, entrenado con el
objetivo y la referencia de coste de RQ1, y RandomJoint como referencia
uniforme sobre las 36 acciones. RandomJoint se evalúa con el log completo de
acciones observadas. Conservo el Lite original y verifico dataset, manifiesto,
particiones, orden de candidatos y referencia de coste antes de comparar.

Ejecuto un resultado por seed con `run_rq1_joint_baselines.py`. Por cada
`lambda` guardo rendimiento, coste, recompensa y diferencia de recompensa
frente a Lite. La comparación principal es con los routers aprendidos y se
reporta sobre los mismos cinco seeds. La conclusión sobre el rendimiento
frente a Edge-GNN queda pendiente de esas ejecuciones.

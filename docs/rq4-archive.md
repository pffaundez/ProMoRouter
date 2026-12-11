# RQ4 · Archivo para una futura instancia

Dejo fuera del alcance de ProMoRouter v2 el estudio de sensibilidad a las descripciones de prompts y modelos, incluido el apéndice. Conservo el protocolo, los runners y los resultados para retomar la pregunta en una futura instancia.

## Estado al archivar

Completé dos pilotos con Lite, Cross-Attention y Joint GNN en cinco splits a λ=0.5. Cada piloto cambió las descripciones de un solo eje con los pesos congelados durante la evaluación. Los resultados con las descripciones originales coincidieron por router y split.

| Paráfrasis en Lite | Parejas que cambiaron | Δ recompensa frente al original |
|---|---:|---:|
| Descripciones de prompts | 39.5% | −0.00992 |
| Descripciones de modelos | 48.1% | −0.02224 |

En el piloto de modelos, añadir el identificador de Hugging Face al texto estructurado llevó la recompensa de Lite a 0.44236 frente a 0.44126 con el texto original. El experimento mide sensibilidad a cambios de representación durante la evaluación con pesos congelados.

## Material para retomar

- [Protocolo registrado en decisiones](decisions.md)
- [Preparador de descripciones de prompts](../prepare_rq4_descriptions.py)
- [Preparador de descripciones de modelos](../prepare_rq4_model_descriptions.py)
- [Runner de evaluación](../run_rq4_candidate_descriptions.py)
- Resultados compartidos en `rq4_candidate_descriptions.zip` y `rq4_model_descriptions.zip`.

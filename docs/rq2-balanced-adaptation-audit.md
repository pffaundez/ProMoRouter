# Auditoría de adaptación en RQ2, λ = 0.5

Uso el régimen balanceado como resultado principal. El reporte offline
`lambda_0.5.json` reevalúa las 121 consultas de test por fold con los
scores guardados y el log completo, manteniendo el scorer de cada método
y su escala de coste. Considero cada par consulta–fold como una decisión
y remuestreo por consulta para conservar la dependencia entre folds.

| Método | R con seis | R con nueve, k=0 | R con nueve, k=8 | Δ soporte | Δ disponibilidad a k=8 | Cambios favorables / adversos | Oportunidades capturadas |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lite calibrado | 0.39872 | 0.39017 | 0.39017 | 0.00000 | −0.00854 | 17 / 14 | 0 / 120 |
| Joint GNN | 0.31975 | 0.22200 | 0.31705 | +0.09505 | −0.00270 | 170 / 193 | 56 / 120 |
| GraphRouter Direct | 0.24301 | 0.20247 | 0.19940 | −0.00307 | −0.04361 | 97 / 236 | 33 / 119 |
| Cross-Attention local | 0.39755 | 0.38995 | 0.38728 | −0.00267 | −0.01027 | 12 / 21 | 3 / 120 |
| Cross-Attention constante | 0.39755 | 0.38995 | 0.38708 | −0.00287 | −0.01047 | 14 / 19 | 3 / 120 |
| KRR residual local | 0.43091 | 0.43091 | 0.31755 | −0.11336 | −0.11336 | 162 / 148 | 26 / 120 |
| KRR residual constante | 0.43091 | 0.43091 | 0.32253 | −0.10838 | −0.10838 | 125 / 147 | 21 / 120 |
| kNN residual | 0.41794 | 0.41794 | 0.37060 | −0.04734 | −0.04734 | 99 / 85 | 12 / 120 |

Un cambio favorable mejora frente a la pareja conocida que habría elegido
el mismo router. Una oportunidad capturada exige que la pareja nueva
elegida supere incluso al oráculo de las parejas conocidas. El oráculo
conjunto gana +0.03139 en media con los nuevos candidatos. GraphRouter
Direct tiene su propio oráculo restringido a Direct y gana +0.04407.

Joint GNN aprovecha el soporte (+0.09505; IC condicional 95 %
[+0.05469, +0.13510]). Su valor neto de disponibilidad es −0.00270
(IC [−0.02690, +0.01987]), con +0.03278/−0.01947/−0.02141 en A/B/C.
Sin B, el efecto medio de disponibilidad pasa a +0.00569. Lite pierde
−0.02563 en C y empata en A y B. Mantengo Lite como referencia de
recompensa final con nueve candidatos y presento Joint GNN como la mayor
respuesta observada al soporte.

El barrido del gate de Cross-Attention es descriptivo y solo ensaya umbrales
más estrictos. Para comparar con selección libre necesito los scores
previos al umbral, ya que el runner guardó scores recortados para las
parejas rechazadas. La sensibilidad a λ=0.1 y 0.9 queda pendiente de
reevaluación offline.

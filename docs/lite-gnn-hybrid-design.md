# ProMoRouter Lite + Joint GNN

## Extensión de RQ3 con pesos congelados

Usaré Lite como scorer por consulta y el GNN como fuente de una corrección
inducida por el soporte. Entrenaré ambos con los seis LLM conocidos y congelaré
sus checkpoints antes de incorporar los tres retenidos. Para una acción
a = (p, m) con modelo retenido, sumaré al score de Lite el cambio de score del
GNN entre k consultas y cero consultas, multiplicado por α. Las acciones de
modelos conocidos conservan su score de Lite. Con k = 0 se recupera Lite.

Ajustaré α en validación con candidatos conocidos como pseudo-retenidos.
Cada ajuste auxiliar excluirá al candidato que simula ser nuevo. Usaré la
misma escala de coste, candidatos y consultas dentro de cada contraste. El
peso elegido se mantendrá fijo a través de k = 0, 2, 4, 6 y 8. La rejilla
incluye cero y el empate favorece el menor peso. Compararé contra Lite
congelado, Lite con corrección por residuo y Joint GNN, compartiendo
subconjuntos de soporte y test. Reportaré recompensa absoluta, ganancia
frente a k = 0, cambios de decisión y concentración por pareja.

## Evaluación exploratoria en RQ1

En pool conocido entreno Lite y el GNN con los nueve modelos bajo el
protocolo de RQ1. Para obtener una corrección medible, elijo ocho consultas
de ajuste con la semilla del split y calculo la diferencia del score del
GNN entre la historia completa y la misma historia sin sus 288 aristas
(8 consultas × 4 prompts × 9 LLM). La corrección puede aplicarse a las 36
acciones. Las consultas seleccionadas ya forman parte del ajuste. El
contraste mide el efecto de recuperar contexto histórico en un pool
conocido. La hipótesis de incorporación de modelos retenidos se evalúa
en RQ3 mediante el diseño anterior.

Elijo α de {0, 0.25, 0.5, 1, 2, 4} por recompensa media en validación para
cada semilla y λ. Selecciono el menor α en empate. Comparo la fusión con
Lite en las mismas consultas y con la misma escala de coste. Guardo la
elección de α, recompensas de validación de la rejilla, IDs de las ocho
consultas y diferencia de recompensa pareada en test.

El [runner de RQ1](../run_rq1_closed_pool.py) habilita la comparación con
`--hybrid`. En el smoke sintético verifiqué los tres λ, las 288 aristas,
el contraste pareado y la igualdad de las predicciones originales al
activar o desactivar la fusión. Falta la corrida con los datos de Morel.
El runner RQ3 del híbrido queda pendiente hasta revisar el control de
prompt fijo y la evaluación exploratoria de RQ1.

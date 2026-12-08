# Transferencia a tareas retenidas en RQ1

Completé el piloto descrito en [D-065](decisions.md) con seed 1 y
λ=0.5. Verifiqué los cuatro resultados de `rq1_leave_one_task_out.zip`:
dataset compartido, particiones disjuntas, cobertura de las consultas,
prompt elegido por recompensa de validación e identidad R = P − λC.

| Tarea retenida | Consultas | Prompt fijo | P / C / R fijo | P / C / R conjunto | ΔR conjunto − fijo | IC condicional del 95 % | ΔR entre oráculos |
|---|---:|---|---|---|---:|---|---:|
| GSM8K | 200 | Decompose | 0.1700 / 0.0565 / 0.1417 | 0.4300 / 0.1040 / 0.3780 | +0.2362 | [0.1559, 0.3154] | +0.1282 |
| HotpotQA | 200 | Direct | 0.0636 / 0.0612 / 0.0330 | 0.2040 / 0.0324 / 0.1878 | +0.1548 | [0.1195, 0.1915] | +0.3103 |
| SQuAD | 197 | CoT | 0.5263 / 0.3783 / 0.3372 | 0.4520 / 0.1161 / 0.3940 | +0.0568 | [0.0147, 0.0985] | +0.1326 |
| Alpaca | 200 | SelfCheck | 0.3414 / 0.1573 / 0.2627 | 0.3551 / 0.1496 / 0.2803 | +0.0176 | [−0.0040, 0.0382] | +0.0554 |
| Media por tarea | | | 0.2753 / 0.1633 / 0.1937 | 0.3603 / 0.1005 / 0.3100 | +0.1164 | | +0.1566 |

El oráculo fijo está restringido al prompt elegido en validación. Los
intervalos remuestrean consultas dentro de cada tarea y condicionan en los
routers entrenados. La media da el mismo peso a cada tarea y es descriptiva.
El resultado se limita a estas cuatro tareas, un seed y una ponderación de
coste. Este experimento evalúa transferencia a nuevas tareas con el pool de
LLMs fijo.

# Baselines externos de RQ1

## Route to Reason

Incluyo **RTR (adaptado a RQ1)**, a partir de [Pan et al. (2025)](https://arxiv.org/abs/2505.19435)
y de su [implementación pública](https://github.com/goodmanpzh/Route-To-Reason/blob/main/src/main.py).
Mantengo dos MLP independientes con una capa oculta de 768 unidades, cada uno
con embeddings aprendibles de 64 dimensiones para modelo y estrategia,
concatenados con las representaciones fijas de consulta, prompt y modelo.
El predictor de rendimiento usa entropía cruzada con etiquetas blandas
`[1-P, P]` para admitir las métricas fraccionales. El predictor de coste
usa MSE y predice el proxy monetario normalizado de RQ1.

Entreno sobre todas las parejas del split de entrenamiento, con Adam,
tasa 0.001 y lotes de 32 acciones. Uso una sola trayectoria de entrenamiento
de hasta 100 épocas y elijo un checkpoint por lambda según recompensa de
validación, con paciencia de 18 épocas. En test selecciono la pareja con
mayor `P_pred - lambda * C_pred`. Evalúo la decisión con rendimiento y
coste observados y reporto la diferencia con el Lite congelado de ese seed.
El intervalo por consulta es condicional al split.

Para cada seed, paso el manifiesto y el JSON original de Lite al
[`run_rq1_joint_baselines.py`](../run_rq1_joint_baselines.py).
El runner entrena únicamente RTR y lee las métricas congeladas de Lite y Joint GNN.
El modo `--smoke --device cpu` requiere un JSON de Lite generado en modo
smoke para el mismo conjunto de datos y el mismo manifiesto.

## CORAL

Incluyo [Goenka et al. (2026)](https://doi.org/10.3389/frai.2026.1891737)
como trabajo relacionado. Su evaluación experimental requeriría registrar
respuestas y latencias de plantillas nuevas durante la coevolución. El log
de RQ1 contiene resultados para las cuatro estrategias fijas y permite
reutilizar únicamente esas acciones. El runner registra CORAL como
`not_evaluated`, sin métricas.

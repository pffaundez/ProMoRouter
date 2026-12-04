# Cross-Attention en RQ2 y RQ3

Verifiqué los nueve JSON de `rq2_cross_attention.zip` frente a Lite calibrado.
Coinciden dataset, manifiesto, folds, particiones, candidatos, escala de
coste y secuencias de soporte. Cada condición con ocho consultas dispone
de 96 observaciones de las parejas nuevas.

| λ | R a k=8 local | R a k=8 constante | Δ soporte local | Δ soporte constante | Δ disponibilidad a k=8 local | Δ disponibilidad a k=8 constante |
|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 0.478883 | 0.493408 | −0.014525 | 0.000000 | −0.014525 | 0.000000 |
| 0.5 | 0.387279 | 0.387083 | −0.002674 | −0.002869 | −0.010270 | −0.010466 |
| 0.9 | 0.329496 | 0.331839 | −0.002055 | +0.000287 | −0.003626 | −0.001283 |

Las medias se calculan sobre A, B y C. El efecto del soporte compara los
nueve candidatos a k=8 y k=0 con el mismo umbral. El efecto de la
disponibilidad compara k=8 con el mismo scorer restringido a los seis
modelos conocidos. Ninguna variante mejora este último contraste en
ninguna combinación de fold y λ. A λ=0.1, la variante constante obtiene
la mayor recompensa final entre los métodos congelados comparados, con
cero elecciones de modelos nuevos en los tres folds. A λ=0.9, la
corrección constante mejora levemente frente a k=0, pero queda por
debajo de restringir la elección a los seis conocidos.

Conservo Lite como método principal y registro Cross-Attention como
comparación de arquitectura y de incorporación con pesos congelados.

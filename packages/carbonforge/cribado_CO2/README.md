# Cribado de Henry del catálogo: CO₂/N₂ a 298 K

Pasos 1 y 2 de cuatro: cribado de Henry, luego GCMC con gases de combustión, química de pared y por
último agua. Primero se filtran las superestructuras del catálogo a cobertura cero, que cuesta
minutos por estructura. El GCMC de mezcla, que cuesta horas, se reserva para las mejores.

- `henry_catalogo.py`: inserción de Widom en las 33 estructuras periódicas en 3D de
  `catalogo/xyz`. Escribe `henry_catalogo.jsonl`, una línea por estructura.
- `analizar_cribado.py`: genera `tabla_cribado.md` y `cribado_henry.png`.

## Modelo

Es el mismo de `validacion_CO2/` (Jiang y Sandler, *JACS* **127**, 11989, 2005):

- **Moléculas:** CO₂ EPM2 y N₂ de Murthy, ambas rígidas.
- **Potenciales de pared:** los dos de su Tabla 1.
  - **Steele** (grafito) es la columna principal del cribado.
  - **"ab initio"** se ajustó a fragmentos de C168. No se sabe si transfiere a otras curvaturas,
    así que sirve solo como contraste.
- **Paredes neutras:** a cobertura cero solo cuenta el LJ con la pared.
- **Corte:** 21.8 Å, el suyo, más la cola analítica.

**Validación (`--validate`):** con las coordenadas de Vanderbilt y Tersoff a 300 K, este código
da lo mismo que `validacion_CO2/henry_jiang.py`.

| | aquí | `henry_jiang` |
|---|---|---|
| K_H CO₂ Steele (mol/kg/kPa) | 0.612 | 0.604 |
| K_H N₂ Steele (mol/kg/kPa) | 0.0388 | 0.039 |
| K_H CO₂ ab initio (mol/kg/kPa) | 30.5 | 29.8 |

Con un corte de 14 Å, K_H baja entre 5 y 7 % y la selectividad de Henry no cambia.

**Magnitudes que se reportan:**

- **S0 = K_H(CO₂)/K_H(N₂):** la selectividad de la mezcla en el límite de carga cero.
- **LCD y PLD:** el diámetro de la mayor esfera que cabe y de la mayor que atraviesa la celda,
  medidos a centros de carbono menos 1.7 Å.
- **Bloqueado:** la parte del peso de Boltzmann que cae en cavidades que no conectan con un
  canal que cruce la celda.

**Criterio de bloqueo:** un punto es "abierto" si está a 3.0 Å o más del carbono más cercano, en
una malla de 0.4 Å. Ese peso se quita de K_H, porque una molécula no puede llegar ahí desde
fuera. El criterio es generoso, pues deja pasar cuellos de hasta unos 2.6 Å libres. Un canal más
estrecho que la malla puede pasar inadvertido, así que el bloqueo es una cota superior.

## Resultado

La tabla completa está en `tabla_cribado.md`. Las primeras diez filas, con el potencial de
Steele:

| # | estructura | ρ (g/cm³) | LCD / PLD (Å) | K_H CO₂ | q_st CO₂ (kJ/mol) | S0 Steele | S0 ab initio |
|---|---|---|---|---|---|---|---|
| 1 | goldberg-diamond_m1n1 (C168) | 1.293 | 6.6 / 4.1 | 0.607 | 32.1 | **16.3** | 86 |
| 2 | knee-schwarzite-diamond_k18_r5 | 1.065 | 11.2 / 6.5 | 0.160 | 30.4 | **13.1** | 120 |
| 3 | goldberg-primitive_m2n0 | 1.295 | 9.2 / 3.3 | 0.162 | 27.3 | **11.3** | 33 |
| 4 | super-bcc_m2n0_f3_r1_w1 | 1.270 | 13.8 / 3.3 | 0.099 | 27.3 | **10.7** | 52 |
| 5 | knee-schwarzite-lonsdaleite_k18_r5 | 1.065 | 11.1 / 7.9 | 0.111 | 28.4 | **10.1** | 75 |
| 6 | goldberg-diamond_m2n0 | 1.180 | 7.5 / 5.0 | 0.213 | 27.2 | **9.1** | 47 |
| 7 | super-fcc_m2n0_f4_r1_w1 | 1.052 | 18.2 / 3.5 | 0.056 | 25.3 | 8.7 | 41 |
| 8 | wythoff-cantitruncated-cubic | 0.438 | 64.0 / 26.3 | 0.070 | 26.4 | 8.5 | 56 |
| 9 | wythoff-rectified-cubic | 0.880 | 21.6 / 8.6 | 0.054 | 25.9 | 8.4 | 49 |
| 10 | super-diamond_m2n0_f3_r1_w1 | 0.552 | 28.8 / 20.4 | 0.041 | 25.7 | 7.9 | 49 |

Qué dice:

- **Manda el tamaño de poro, no la ruta.** Las paredes que dejan cavidades de 4 a 8 Å superponen
  el potencial de varias caras y discriminan más. Ahí están C168 y las rodillas D y lonsdaleíta
  de k = 18, todas con q_st de CO₂ de 27 a 32 kJ/mol.
- **Las superestructuras abiertas quedan en S0 de 3 a 8.** Son los poliedros de Wythoff, las
  geodésicas grandes y los giroides. Tienen mucha superficie pero poca energía por molécula
  (q_st de 15 a 26 kJ/mol). Sirven para capacidad, no para selectividad.
- **K_H de CO₂ sigue a q_st**, como muestra el panel derecho de la figura: crece de forma
  exponencial con él. S0 no se lee solo de q_st. La diferencia de q_st entre CO₂ y N₂ es de unos
  10 kJ/mol en C168 y también en wythoff-cantitruncated-cubic, y aun así S0 es 16 en una y 8.5
  en la otra, porque K_H promedia la energía sobre todo el volumen, no solo sobre los mejores
  sitios.
- **Dos polimorfos de igual densidad no se separan igual.** La rodilla D y la lonsdaleíta, ambas
  de 1.065 g/cm³, dan S0 de 13.1 y 10.1. A igual densidad, la topología cuenta.
- **El potencial "ab initio" reordena.** Pone a la rodilla D (120) por encima de C168 (86),
  porque premia más la curvatura. Como su transferencia no está probada, el orden que vale es el
  de Steele, y la diferencia queda como pregunta para la química de pared con DFT (paso 3).
- **Tres estructuras son impermeables al CO₂** (PLD menor de 2.6 Å, todo el peso bloqueado):
  - goldberg-diamond_m1n0 (heptaneno, 2.07 g/cm³);
  - goldberg-primitive_m1n1;
  - super-cubic doble.
- **El bloqueo pesa en algunas abiertas.** En super-srs_m2n0 es el 95 % del peso, en la rodilla
  D doble el 82 % y en wythoff-truncated-cubic el 62 %. En las geodésicas, los nodos esféricos
  unidos por brazos estrechos son jaulas que el CO₂ no alcanza.
- **Dos casos son marginales:** goldberg-primitive_m2n0 y super-bcc tienen un PLD de 3.3 Å, igual
  al diámetro cinético del CO₂. Entran, pero su difusión será lenta, y un N₂ (3.64 Å) apenas cabe.

## Paso 2: GCMC de gases de combustión (`gcmc_humos.py`)

Se llevaron al GCMC de mezcla las seis primeras del orden de Steele, más C168 con las
coordenadas de Vanderbilt y Tersoff como referencia validada.

**Condiciones:**
- CO₂:N₂ = 15:85 a 298 K, potencial de Steele.
- Presión total de 0.1, 0.2, 0.5 y 1 bar, en cadena: cada punto arranca de la configuración
  final del anterior.
- Mismo modelo que la validación: pared en malla a 21.8 Å más la cola, LJ entre moléculas a
  12 Å, Ewald y reservorio de Peng-Robinson.
- Caja: la celda repetida hasta que cada arista mide al menos 24 Å.
- 5×10⁵ movimientos de equilibrado y 3×10⁵ de producción por punto.

Las seis tienen 0 % de peso bloqueado en el cribado. Eso importa porque `run_mixture_gcmc`
inserta en cualquier parte de la caja y no puede excluir bolsillos.

**Magnitudes que se reportan:**
- **S = (x_CO₂/x_N₂)/(y_CO₂/y_N₂):** la selectividad de la mezcla.
- **ΔN CO₂:** la capacidad de trabajo de un ciclo de vacío con la mezcla, carga a 1 bar menos
  carga a 0.1 bar (Bae y Snurr, *Angew. Chem. Int. Ed.* **50**, 11586, 2011).

`analizar_humos.py` escribe `tabla_humos.md` y `gcmc_humos.png`. Las cargas están en mmol/g y
el ± es el error por bloques:

| estructura | S0 Henry | S 0.1 bar | S 1 bar | CO₂ 0.1 bar | CO₂ 1 bar | N₂ 1 bar | **ΔN CO₂ (1→0.1 bar)** | CO₂ por celda de simulación a 0.1 bar |
|---|---|---|---|---|---|---|---|---|
| C168 (Vanderbilt-Tersoff) | — | 15.8 ± 0.4 | 16.8 ± 0.2 | 0.75 | 2.99 | 1.01 | **2.23 ± 0.03** | 48.7 |
| C168 (catálogo) | 16.3 | 16.6 ± 0.5 | 17.1 ± 0.5 | 0.70 | 2.90 | 0.96 | **2.20 ± 0.05** | 45.2 |
| Goldberg P GC(2,0) | 11.3 | 13.0 ± 0.6 | 18.0 ± 0.4 | 0.26 | 2.27 | 0.72 | **2.01 ± 0.03** | 4.8 |
| Goldberg D GC(2,0) | 9.1 | 9.0 ± 0.3 | 10.7 ± 0.2 | 0.29 | 1.84 | 0.98 | **1.55 ± 0.04** | 3.1 |
| rodilla lonsdaleíta k18 | 10.1 | 10.4 ± 0.3 | 10.7 ± 0.2 | 0.15 | 1.09 | 0.58 | **0.94 ± 0.03** | 5.3 |
| súper-bcc | 10.7 | 10.5 ± 0.2 | 12.3 ± 0.3 | 0.13 | 0.98 | 0.45 | **0.85 ± 0.03** | 2.3 |
| rodilla D k18 | 13.1 | 14.5 ± 0.5 | 11.9 ± 0.4 | 0.24 | 1.08 | 0.52 | **0.84 ± 0.05** | 4.2 |

![GCMC de gases de combustión](gcmc_humos.png)

Qué dice:

- **C168 gana en las dos cosas.** Tiene S de 16 a 17 en todo el intervalo, igual a su S0, y la
  mayor capacidad de trabajo (2.2 mmol/g). Las dos geometrías de C168 coinciden: la del
  catálogo y la de Vanderbilt y Tersoff difieren entre 3 y 7 % en carga y dentro del error en S.
  A carga finita la geometría pesa menos que en K_H.
- **La rodilla D pierde con la carga.** Su S baja de 14.5 a 11.9 al llenarse sus mejores sitios,
  y su capacidad de trabajo es la menor (0.84 mmol/g). Su S0 alto viene de pocos sitios muy
  favorables en una celda poco densa. No es buena para un ciclo de vacío.
- **Goldberg P GC(2,0) sube con la carga.** Su S pasa de 13 a 18 y su CO₂ crece casi en
  proporción a la presión hasta 1 bar, con 2.0 mmol/g de capacidad de trabajo, la segunda.
  **El punto de 1 bar se repitió sin cadena**, desde caja vacía, con otra semilla y con 8×10⁵ y
  4×10⁵ movimientos. Dio 2.05 mmol/g de CO₂ y S = 15.7 ± 0.4, frente a 2.27 y 18.0 ± 0.4 de la
  cadena. Las dos corridas difieren más que su error por bloques, que en esta caja pequeña (unas
  40 moléculas de CO₂) subestima la incertidumbre real. Que S sube con la carga es robusto, pues
  las dos quedan por encima de 13. Lo que no está fijado es cuánto: a 1 bar S va de 16 a 18, y la
  capacidad de trabajo de 1.8 a 2.0 mmol/g. Sigue siendo la segunda.
  Su PLD de 3.3 Å la deja al límite del diámetro cinético del CO₂: la difusión será lenta, y
  eso el GCMC no lo ve.
- **Goldberg D GC(2,0)** tiene la S más baja (9 a 11) y la tercera capacidad (1.55 mmol/g).
  Sus poros más anchos dejan entrar más N₂.
- **La lonsdaleíta y súper-bcc** se quedan en S de 10 a 12 y menos de 1 mmol/g de capacidad.
- **S0 no ordena la capacidad de trabajo.** La rodilla D es la segunda en S0 y la última en
  ΔN; Goldberg D GC(2,0) es la última en S0 y la tercera en ΔN. Para un ciclo de vacío, el
  cribado de Henry sirve para descartar estructuras, no para ordenarlas.
- **Pocas moléculas en las celdas pequeñas.** A 0.1 bar hay de 2 a 5 CO₂ y de 1 a 3 N₂ por caja
  en todas salvo C168. Los avisos de `gcmc_humos.json` lo dicen punto por punto: ahí S tiene un
  error del 3 al 5 %, y el error por bloques del CO₂ llega al 5–7 %.
- **q_st a carga finita no se reporta**, porque `run_mixture_gcmc` no lo devuelve. El único q_st
  disponible es el de dilución infinita del cribado.

## Siguiente paso: química de pared

Se pondrán grupos en la pared según su curvatura: N piridínico, –OH, –COOH, epóxido y B. Las
cargas saldrán de tbkit SCC, comprobadas contra GPAW. Con paredes cargadas no se puede usar la
malla, y el Coulomb pared-molécula entra por Ewald. Así se pondrá a prueba la pregunta que dejó
el potencial "ab initio": si la química, y no solo la curvatura, cambia el orden entre C168 y
la rodilla D.

## Límites

- Las geometrías son las del catálogo, relajadas con un campo de valencia. En C168 cambiar la
  geometría por la de Vanderbilt y Tersoff movió K_H entre 7 y 12 % (`validacion_CO2/README.md`).
- Steele es un potencial de grafito plano y no sabe de curvatura ni de defectos.
- Moléculas y paredes son rígidas.
- K_H es un límite de carga cero, y S0 no es la selectividad a 1 bar.
- El GCMC usa paredes rígidas y neutras, con Steele. No hay agua: será el paso 4.

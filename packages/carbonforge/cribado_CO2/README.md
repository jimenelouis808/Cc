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
- 5×10⁵ movimientos de equilibrado y 3×10⁵ de producción por punto. La deriva de energía es
  menor de 10⁻⁷ K en todos los puntos.

Las seis tienen 0 % de peso bloqueado en el cribado. Eso importa porque `run_mixture_gcmc`
inserta en cualquier parte de la caja y no puede excluir bolsillos.

**Réplicas.** La primera campaña tenía una cadena por estructura (semilla 11). Una repetición de
Goldberg P GC(2,0) a 1 bar dio S = 15.7 ± 0.4 frente a 18.0 ± 0.4: el error por bloques de una
cadena subestimaba la incertidumbre real. Por eso las cuatro finalistas (C168, Goldberg P
GC(2,0), Goldberg D GC(2,0) y la rodilla D) se corrieron con tres cadenas más (semillas 21, 22 y
23). En la tabla, n es el número de réplicas y el ± es el error estándar entre ellas.

No se agrandaron las cajas. Para la rodilla D y Goldberg D GC(2,0) habría que pasar a 2×2×2
celdas, ocho veces el volumen. n réplicas independientes dan la estadística de una caja n veces
mayor, a menor costo por movimiento.

**Magnitudes que se reportan** (`analizar_humos.py`, que escribe `tabla_humos.md` y
`gcmc_humos.png`):
- **S = (x_CO₂/x_N₂)/(y_CO₂/y_N₂):** la selectividad de la mezcla.
- **Métricas de un ciclo de vacío**, con adsorción a 1 bar y desorción a 0.1 bar del mismo gas
  (Bae y Snurr, *Angew. Chem. Int. Ed.* **50**, 11586, 2011):
  - **ΔN:** la capacidad de trabajo, N(1 bar) − N(0.1 bar);
  - **R = ΔN_CO₂/N_CO₂(1 bar):** la regenerabilidad;
  - **S_sp = (S_ads²/S_des)(ΔN_CO₂/ΔN_N₂):** el parámetro de selección del adsorbente.
- **ΔN volumétrica:** ΔN por la densidad del armazón.
- **q_st del CO₂ a cada carga:** sale de las fluctuaciones del GCMC (ver abajo).

Cargas en mmol/g:

| estructura | n | S0 Henry | S 0.1 bar | S 1 bar | CO₂ 1 bar | **ΔN CO₂** | ΔN (mmol/cm³) | R | S_sp | q_st CO₂ 0.1 → 1 bar (kJ/mol) |
|---|---|---|---|---|---|---|---|---|---|---|
| C168 (Vanderbilt-Tersoff) | 1 | — | 15.8 ± 0.4 | 16.8 ± 0.2 | 2.99 | **2.23 ± 0.03** | 2.89 | 75 % | 55 | — |
| C168 (catálogo) | 4 | 16.3 | 16.3 ± 0.1 | 17.1 ± 0.3 | 2.93 | **2.21 ± 0.05** | 2.85 | 75 % | 55 | 31.6 ± 0.2 → 31.5 ± 0.7 |
| Goldberg P GC(2,0) | 4 | 11.3 | 12.5 ± 0.4 | 16.7 ± 0.6 | 2.15 | **1.89 ± 0.05** | 2.45 | 88 % | 69 | 28.3 ± 0.4 → 29.0 ± 0.3 |
| Goldberg D GC(2,0) | 4 | 9.1 | 9.0 ± 0.1 | 10.5 ± 0.1 | 1.81 | **1.52 ± 0.02** | 1.79 | 84 % | 23 | 27.3 ± 0.0 → 26.6 ± 0.1 |
| rodilla lonsdaleíta k18 | 1 | 10.1 | 10.4 ± 0.3 | 10.7 ± 0.2 | 1.09 | **0.94 ± 0.03** | 1.00 | 86 % | 21 | — |
| rodilla D k18 | 4 | 13.1 | 14.1 ± 0.3 | 11.7 ± 0.1 | 1.08 | **0.85 ± 0.02** | 0.91 | 78 % | 19 | 30.4 ± 0.1 → 26.8 ± 0.3 |
| súper-bcc | 1 | 10.7 | 10.5 ± 0.2 | 12.3 ± 0.3 | 0.98 | **0.85 ± 0.03** | 1.08 | 86 % | 32 | — |

![GCMC de gases de combustión](gcmc_humos.png)

**q_st con carga.** `MixtureResult.isosteric_heat` calcula q_st,i = RT − ∂U/∂N_i, con
∂U/∂N = C⁻¹b, donde C es la covarianza de los conteos y b la de la energía con cada conteo, sobre
las muestras de producción (Karavias y Myers, *Langmuir* **7**, 3118, 1991; Vlugt et al.,
*J. Chem. Theory Comput.* **4**, 1107, 2008). Tres tests lo comprueban:
- da RT en un gas ideal diluido;
- recupera las pendientes exactas de una energía lineal en los conteos;
- coincide con el q_st de Widom en una rendija de grafito a baja carga.

A 0.1 bar empalma con el cribado de Henry: C168 da 31.6 frente a 32.1, la rodilla D 30.4 frente
a 30.4, y Goldberg D GC(2,0) 27.3 frente a 27.2 kJ/mol.

Qué dice:

- **C168 gana en todo.** Es la mejor en selectividad (S = 16 a 17, igual a su S0), en capacidad de
  trabajo (2.2 mmol/g y 2.85 mmol/cm³) y en q_st, que se mantiene en 31.5 ± 1 kJ/mol hasta 1 bar.
  La caída de sitios de la pared la compensa la atracción entre moléculas de CO₂. Las dos
  geometrías de C168 difieren entre 2 y 7 % en carga y coinciden en S y ΔN dentro del error.
- **Goldberg P GC(2,0) es la segunda, y mejora con la carga.** Su S sube de 12.5 ± 0.4 a
  16.7 ± 0.6, y su q_st de 28.3 a 29.0 kJ/mol. Es la firma de la atracción CO₂-CO₂ en canales
  estrechos: cada CO₂ adsorbido hace más favorable el siguiente, y al N₂ no le pasa lo mismo.
  Tiene el mejor S_sp (69) y la mayor regenerabilidad (88 %), con ΔN = 1.89 ± 0.05 mmol/g. Con
  cuatro réplicas, el valor de una sola cadena (18.0) era optimista.
- **La rodilla D pierde con la carga.** Su S baja de 14.1 a 11.7 y su q_st de 30.4 a 26.8 kJ/mol:
  tiene pocos sitios profundos, que se llenan pronto, y después adsorbe como una superficie
  abierta. Su ΔN es el menor (0.85 mmol/g). Su S0 alto venía de esos pocos sitios.
- **Goldberg D GC(2,0)** tiene la S más baja (9 a 10.5), pero la tercera capacidad de trabajo
  (1.52 mmol/g). Sus poros más anchos dejan entrar más N₂.
- **La lonsdaleíta y súper-bcc** se quedan en S de 10 a 12 y menos de 1 mmol/g. Tienen una sola
  réplica.
- **S0 no ordena la capacidad de trabajo.** La rodilla D es la segunda en S0 y la última en ΔN.
  Goldberg D GC(2,0) es la última en S0 y la tercera en ΔN. Para un ciclo de vacío, el cribado
  de Henry sirve para descartar estructuras, no para ordenarlas.

## Barreras de difusión (`barreras.py`)

El GCMC dice cuánto cabe, no cuánto tarda en entrar. Goldberg P GC(2,0) y súper-bcc tienen un
PLD de 3.3 Å, el diámetro cinético del CO₂. La barrera se calcula con el método de Haldoupis, Nair
y Sholl (*J. Am. Chem. Soc.* **132**, 7528, 2010):

1. Se tabula la energía sobre la celda.
2. Se busca el nivel E* más bajo al que la región por debajo de él percola a través de la celda
   periódica.
3. La barrera es E* menos el mínimo de esa región.

Las moléculas son lineales, así que el paisaje es la energía libre orientacional del centro,
A(r) = −kT ln⟨exp(−U(r, ω)/kT)⟩_ω, sobre 300 ejes repartidos en un hemisferio. Se usan las mismas
mallas de pared que el GCMC, a una molécula sola y 298 K.

**Convergencia** (Goldberg P GC(2,0), CO₂ / N₂ en kJ/mol):

| ejes | CO₂ / N₂ |
|---|---|
| 30 | 9.71 / 5.43 |
| 100 | 8.46 / 5.89 |
| 300 | 8.32 / 5.99 |
| 1000 | 8.25 / 6.01 |

En el cuello la molécula tiene que alinearse con el canal, y un conjunto escaso de orientaciones
lo pierde. Con malla de 0.3 Å o de 0.15 Å la barrera cambia 0.1 kJ/mol. Una malla gruesa puede
saltarse el punto de silla y dar la barrera un poco alta, nunca baja.

| estructura | PLD (Å) | barrera CO₂ | barrera N₂ |
|---|---|---|---|
| súper-bcc | 3.3 | 5.6 kJ/mol (2.3 kT) | 4.4 kJ/mol (1.8 kT) |
| C168 (catálogo) | 4.1 | 6.0 kJ/mol (2.4 kT) | 5.1 kJ/mol (2.1 kT) |
| rodilla lonsdaleíta k18 | 7.9 | 7.1 kJ/mol (2.9 kT) | 7.3 kJ/mol (3.0 kT) |
| Goldberg D GC(2,0) | 5.0 | 7.2 kJ/mol (2.9 kT) | 7.0 kJ/mol (2.8 kT) |
| Goldberg P GC(2,0) | 3.3 | 8.3 kJ/mol (3.4 kT) | 6.0 kJ/mol (2.4 kT) |
| rodilla D k18 | 6.5 | 9.5 kJ/mol (3.9 kT) | 7.1 kJ/mol (2.9 kT) |

- **Ninguna está limitada por difusión a 298 K:** todas las barreras quedan por debajo de 4 kT.
  El PLD de 3.3 Å, medido con esferas duras, era más pesimista que el paisaje de energía: un CO₂
  alineado con el canal pasa.
- **La barrera no sigue al PLD.** La más alta es la de la rodilla D, con el poro más ancho, porque
  la barrera se mide desde el sitio más profundo hasta el cuello. Sus sitios profundos son los
  mismos que dominan su S0 y que se llenan primero en el GCMC.
- **Las barreras son para una molécula sola**, en paredes rígidas, y sin el prefactor de la
  teoría del estado de transición. Sirven para ordenar y descartar, no para dar coeficientes de
  difusión.

## Paso 3: química de pared (`pared/`)

Un grupo por celda en las dos finalistas: C168 (168 C, primitiva) y Goldberg P GC(2,0)
(192 C, cúbica), es decir un grupo por cada 170–190 carbonos. Los grupos son N piridínico,
–OH, –COOH, epóxido y B sustitucional. Los scripts y lo que hace cada uno:

| script | qué hace |
|---|---|
| `funcionalizar.py` | separa los sitios por curvatura y piramidalización (`sitios.json`) y escribe las paredes decoradas en `estructuras/` |
| tbkit, `estudios/pared_co2/relajar.py` | relaja cada pared con tight binding SCC y da las cargas `tbkit` (se lee el extxyz, no se importa nada) |
| `cargas_tabla.py` | pasa las cargas de tabla de `wall_parameters` a los fragmentos de la DFT |
| `gcmc_pared.py` | Henry (Widom) y GCMC de humos con LJ por tipo de átomo y Coulomb por Ewald en malla; `--cargas tabla\|tbkit\|dft` |
| `analizar_pared.py` | `tabla_pared.md` y `gcmc_pared.png` |

### Dónde va cada grupo

Según la energía de tbkit:

- **En Goldberg P**, las cinco químicas eligen el carbono junto al octógono, el de curvatura
  negativa, con una ventaja de 0.2 a 1.1 eV.
- **En C168**, OH, COOH y N piridínico prefieren los carbonos más piramidalizados
  (θp ≈ 8°). El B prefiere el más plano.

### La geometría relajada ya cambia Goldberg P

Relajadas con tbkit y sin grupos, las dos paredes cambian:

- **Goldberg P**: el K_H de CO₂ sube un 55 % (0.162 → 0.252 mol/kg/kPa) y S0 pasa de 11.3 a 14.2.
  En el GCMC de humos, la carga de CO₂ a 1 bar sube de 2.15 a 2.50 mmol/g.
- **C168** cambia poco: S a 1 bar pasa de 17.1 a 17.9 y CO₂ a 1 bar de 2.93 a 3.06 mmol/g.

Lo que se gana con la química hay que medirlo contra la pared limpia relajada, no contra el
catálogo.

### Qué cargas usar: la DFT decide

En el N piridínico todo depende de las cargas. Con las cargas de tabla, S0 es 49–70; con las
de tbkit, 17–19. Para decidir:

- `tbkit/estudios/pared_co2/dft_cargas.py` calcula fragmentos con tapas de H (63–100 átomos)
  en PBE/def2-SVP con PySCF.
- Compara el potencial electrostático de cada juego de cargas con el de la DFT, en los puntos
  a menos de 4 Å del grupo.
- La medida es el RMS con la media quitada, porque una molécula neutra siente el campo y no
  una constante.

El ajuste ESP del fragmento entero no se puede devolver a la pared periódica, porque las tapas
se llevan +3.6 e. Por eso `ajuste_local.py` hace otra cosa:

- conserva tbkit fuera de 3 Å del grupo;
- dentro de ese radio reajusta las cargas al potencial DFT, con la suma fija y una restricción
  débil hacia tbkit.

Ese es el juego `dft` del GCMC. RMS centrado (kJ/mol/e) de cada juego frente a la DFT:

| fragmento | tabla | tbkit | sin cargas | tbkit + ajuste local |
|---|---|---|---|---|
| C168 N piridínico | 52.3 | 13.1 | 17.8 | 3.7 |
| Goldberg P N piridínico | 47.3 | 13.0 | 14.7 | 3.6 |
| C168 –OH | 16.2 | 8.1 | 33.5 | 2.9 |
| Goldberg P –OH | 14.3 | 8.9 | 42.1 | 3.6 |
| C168 –COOH | 13.1 | 7.9 | 29.6 | 4.3 |
| Goldberg P –COOH | 11.4 | 6.4 | 32.5 | 3.0 |
| C168 epóxido | 32.0 | 14.0 | 15.1 | 4.6 |
| Goldberg P epóxido | 17.9 | 10.1 | 21.9 | 5.1 |
| C168 B | 19.5 | 9.0 | 7.6 | 2.6 |
| Goldberg P B | 21.6 | 11.3 | 10.3 | 3.7 |

- **Las cargas de tabla son las peores en los diez fragmentos.** En el N piridínico y en el
  epóxido de C168 dan un campo peor que no poner cargas. En el B tienen el signo cambiado
  (+0.35 e).
- **tbkit va bien en N piridínico, –OH y –COOH.** El ajuste apenas las mueve: el O del
  hidroxilo pasa de −0.47…−0.50 a −0.42…−0.45 e, y el N de −0.32…−0.38 a −0.21…−0.31 e.
- **tbkit se pasa en el B y en el O del epóxido.** El B queda casi neutro con la DFT (−0.06
  y −0.11 e, frente a −0.24 de tbkit) y el O del epóxido de Goldberg P baja de −0.41 a
  −0.26 e. En el B, no poner cargas está más cerca de la DFT que tbkit.

Las paredes limpias también se compararon (sin grupo, en todo el fragmento): tbkit queda a
10.8–14.9 kJ/mol/e de la DFT.

### Resultado: la química pesa poco

S de CO₂/N₂ en humos (15:85, 298 K, 1 bar), con cargas tabla / tbkit / dft:

| pared | limpia | N piridínico | –OH | –COOH | epóxido | B |
|---|---|---|---|---|---|---|
| C168 | 17.9 | 26.5 / 18.9 / 18.0 | 19.1 / 19.2 / 18.7 | 17.5 / 18.7 / 17.8 | 19.0 / 18.3 / 18.6 | 19.9 / 18.4 / 17.4 |
| Goldberg P | 17.1 | 28.7 / 20.3 / 20.5 | 17.8 / 18.4 / 18.6 | 18.6 / 18.2 / 18.3 | 19.5 / 18.1 / 17.5 | 20.9 / 18.6 / 18.2 |

Los errores son de 0.2 a 0.9. La tabla completa, con S0, q_st, carga y ΔN, está en
`pared/tabla_pared.md`, y las barras en `pared/gcmc_pared.png`.

- **N piridínico.** Con cargas realistas, C168 no gana nada (18.0 frente a 17.9). Goldberg P
  gana unos 3 puntos a 1 bar (20.5 frente a 17.1), pero no a 0.1 bar (14.5 frente a 14.5). La
  ganancia del 50 % que dan las cargas de tabla es un artefacto.
- **–OH, –COOH, epóxido y B**, con las cargas `dft`, mueven S entre −0.5 y +1.5 puntos. Es del
  orden del error. Las cargas de tabla los inflan hasta 4 puntos. La capacidad de trabajo ΔN
  apenas cambia (1.99–2.49 mmol/g).
- **El orden de las finalistas no cambia.** C168 sigue teniendo más capacidad: 2.8–3.1 mmol/g
  de CO₂ a 1 bar con cargas `dft`, frente a 2.4–2.9 en Goldberg P.

Con un grupo por cada 170–190 carbonos, la química de pared no compite con la geometría del
poro. Densidades de grupo mayores quedan sin probar.

### Una trampa del SCF

En GoldbergP_COOH, el guess de PySCF para un UKS de espín 0 rompe la simetría y pone 236
electrones beta en lugar de 227. El SCF se fue a +3000 Ha y ni el amortiguamiento ni el
smearing lo recuperaban. `dft_cargas.py` parte ahora de la densidad atómica (minao) repartida
a partes iguales entre los dos espines, con una pasada amortiguada y Newton al final. Los
otros fragmentos, calculados antes, convergieron a energías sanas y no cambian.

### Preguntas abiertas

- **El epóxido de C168 se abre en éter** en los enlaces 6-7: el C–C bajo el O pasa a 2.1 Å
  con tbkit. La DFT de cargas es un cálculo en un punto sobre esa geometría, así que no lo
  resuelve: hace falta relajar el fragmento con DFT.
- **Falta comparar Steele con PBE-D3.** `pared/dft_steele/` espera a correr en la máquina con GPAW.

## Límites

- Las geometrías son las del catálogo, relajadas con un campo de valencia. En C168 cambiar la
  geometría por la de Vanderbilt y Tersoff movió K_H entre 7 y 12 % (`validacion_CO2/README.md`).
- Steele es un potencial de grafito plano y no sabe de curvatura ni de defectos.
- Moléculas y paredes son rígidas.
- K_H es un límite de carga cero, y S0 no es la selectividad a 1 bar.
- El GCMC usa paredes rígidas. Las del catálogo son neutras y con Steele; las decoradas del
  paso 3 llevan LJ por átomo y cargas. No hay agua: será el paso 4.

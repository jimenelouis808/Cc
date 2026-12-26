# Límites del modelo y cómo se amplían

Orden: primero lo que puede tumbar la idea. Cada paso tiene un resultado que la descartaría.
Caso de trabajo: Janus (4,2) sobre NbSe2, salvo que se diga otra cosa. Energías en Δ = 0.5 meV.

## Hecho

| Límite | Cómo se amplía | Resultado |
|---|---|---|
| Una sola banda | Todos los orbitales y los dos espines; metal integrado de forma exacta | La fase cambia de sitio (abajo) |
| "Un nivel a cero" como prueba | Invariante: enrollamiento de det Q(K) con todas las bandas | -1 a 40 meV y +1 a 100 meV |
| Metal perfecto | Impurezas en Born autoconsistente, Γ = ħ/2τ | Imprescindibles: ver abajo |
| Cinta reducida a una cadena | Cinta finita átomo a átomo, 200 celdas | Par en la frontera, también con ±100 meV por átomo |
| Imán exactamente en el plano | Ángulo fuera del plano | El par se separa unos 0.004 Δ por grado |
| Sin Rashba | Rashba en cada enlace de la cinta | Inofensivo con el imán a lo largo de la cinta |
| Magnetismo y bandas supuestos | DFT (PBE) de la Janus y de la zigzag de 4 filas | El modelo acierta; la pareja sobrevive (abajo) |

### Rectificación

La pareja 40/100 meV se anunció con el modelo de una banda. Con todas las bandas y un metal **sin impurezas**, los dos
tramos tienen la misma fase y no hay par. Con Γ de 2 meV o más vuelve a haberlo.

### Dónde aguanta (fases opuestas con acoplamiento t y Γ, en meV)

| Pareja | t = 10 | t = 20 | t = 30 | t = 40 |
|---|---|---|---|---|
| giro 0°, 40/100 | sí (Γ 2 a 50) | sí (Γ 2 a 50) | sí desde Γ = 5; a Γ = 5 el gap es 0.03 | solo Γ de 20 o más |
| giro 4°, 130/170 | sí (Γ 2 a 50) | sí (Γ 2 a 50) | sí desde Γ = 5; a Γ = 5 el gap es 0.09 | solo Γ de 20 o más |

Con t = 20 y Γ = 5: gaps 0.23 y 0.52 (giro 0°); 0.28 y 0.35 (giro 4°).

### La frontera (t = 20, Γ = 5)

| Caso | Dos niveles más bajos | Siguiente |
|---|---|---|
| giro 0°, 148 nm | 0.010 y 0.017 | 0.37 |
| giro 0°, 295 nm | 0.000 y 0.010 | 0.28 |
| giro 0°, 443 nm | 0.000 y 0.001 | 0.25 |
| giro 4°, 443 nm | 0.0002 y 0.0004 | 0.30 |
| giro 0°, 295 nm, desorden de 20 meV por celda (4 sorteos) | hasta 0.029 | 0.20 a 0.24 |
| átomo a átomo, 148 nm, ±100 meV por átomo (1 sorteo) | 0.002 y 0.011 | 0.24 |
| imán 10° fuera del plano, 295 nm | 0.000 y 0.049 | 0.27 |
| Rashba 5 meV, imán a lo largo, 221 nm | 0.000 y 0.023 | 0.31 |
| Rashba 5 meV, imán en el plano y cruzado, 221 nm | 0.000 y 0.100 | 0.24 |

El nivel que se separa es el de la frontera. El de los extremos sigue a cero.

### DFT frente al modelo (`dft/`)

| Janus (4,2) | DFT | Modelo, t = U = 2.88 eV |
|---|---|---|
| Momento por celda | 1.00 μB | 1.00 μB |
| Entre las dos bandas magnéticas | 0.27 eV | 0.27 eV |
| Siguiente banda ocupada, del otro espín | -0.76 eV | -0.75 eV |
| Ancho de la banda útil | 0.36 eV | 0.27 eV |

El imán baja la energía 118 meV por celda en la Janus y 45 en la zigzag. La banda útil es más ancha en DFT, así que la fase
se recalculó con ella (`fase_con_banda_dft.py`; Γ = 5, t = 20):

- Giro 0°: 40 meV fase -1, gap 0.23; 100 meV fase +1, gap 0.53. La pareja no cambia.
- Giro 4°: hay que mover los tramos a 140/220 meV (gaps 0.30 y 0.40). La pareja 130/170 depende de este detalle.

### Contacto Janus-NbSe2 (DFT, `dft/contacto/`; 155 átomos, 3.5 Å, cinta a 23.4°, sin espín-órbita)

| | Resultado |
|---|---|
| Momento de la celda (2 periodos) | 0.91 μB; la cinta sola, 2.00; la cinta sola con un electrón menos, 1.00 |
| Carga que cede la cinta | 1.2 electrones por celda (Mulliken) |
| Espines en el nivel de Fermi | uno; el otro no tiene estados entre -0.64 y +0.31 eV |
| Nivel de Fermi | unos 210 meV bajo el tope de la banda útil |
| Acoplamiento en el nivel de Fermi | de 32 a 37 meV según la forma del salto (en grafeno el método da 25 a 28; publicado, ~20) |

Calibración con la altura (grafeno): t cae un factor e cada 0.56 Å. A 3.3, 3.5 y 3.7 Å da 35, 25 y 17 meV (forma 0.45);
a la distancia publicada, 3.57 Å, de 22 a 25 según la forma, frente a ~20. El equilibrio con PBE-D3 sale a 3.42 Å, sin
corregir el error de base, que acorta la distancia (corregido, más abajo). La Janus decae igual:
de 45 a 52 meV a 3.3 Å y de 32 a 37 a 3.5 Å. A 3.3 Å conserva el imán (0.77 μB por celda) y un solo espín en el nivel
de Fermi (hueco del otro, de -0.65 a +0.28 eV).

| Altura | Momento por celda | t (meV) | Gaps de la pareja 120/200 a 4° |
|---|---|---|---|
| 3.3 Å | 0.77 μB | 45 a 52 | 0.02 a 0.16 y 0.19 a 0.36 |
| 3.5 Å | 0.91 μB | 32 a 37 | 0.12 a 0.17 y 0.33 a 0.41 |
| 3.7 Å | 1.01 μB | 22 a 27 | 0.14 a 0.15 y 0.32 a 0.39; con 140/200, 0.18 a 0.30 y lo mismo |

Equilibrio con PBE-D3 (`equilibrio.py`): grafeno, 3.42 Å sin corregir el error de base y 3.47 corregido (publicado, 3.57);
Janus, 3.33 sin corregir y **3.41 corregido**, con unión de 71 meV por C. El mínimo es plano: 3.3 y 3.5 Å difieren en
0.2 meV por C. A 3.41 Å, interpolando, t queda de 37 a 43 meV. Si a la Janus le faltaran los mismos 0.10 Å que al grafeno,
estaría a 3.51 Å, con t de 32 a 36.

El contacto cambia los tramos. Con la banda del DFT, t de 26 a 38 meV y Γ de 5 a 20 (`resultados/contacto/fases.txt`):

(Con el metal sin corregir; ver el apartado siguiente.)

- **Giro 4°, 120/200 meV:** fases -1 y +1 en las 16 combinaciones, con gaps de 0.12 a 0.17 y de 0.33 a 0.41. El tramo de
  200 es casi el nivel que deja el contacto. Frontera (t = 34, Γ = 10, 221 nm): 0.000 y 0.014; siguiente, 0.20.
- **Giro 0°, 40/100 meV:** deja de servir con t mayor de 30, salvo Γ = 20 y con gaps pequeños.
- **A la distancia corregida** (t = 38 con forma 0.9 y t = 43 con forma 0.45/-0.5; Γ = 5, 10 y 20): 120/200 a 4° conserva
  las fases -1 y +1 en los seis casos, con gaps de 0.12 a 0.16 y de 0.33 a 0.42.
- Con t de 42 y 46 la pareja 120/200 sigue; el gap menor baja a 0.13 y 0.08.
- La pareja se mueve con el giro: 100/180 a 3° y 160/220 a 5° (t = 34, Γ = 10).

### El metal corregido y la validación contra Gani (sustituye a la pareja 120/200)

**Validación.** `valida_gani.py` reproduce la curva publicada del gap inducido en grafeno/NbSe2 frente al giro (Gani et al.,
Fig. 13), en meV con Δ = 0.5 y t = 20:

| | 0° | 4° | pico | 30° |
|---|---|---|---|---|
| Publicado (los de 4° y 30°, leídos de la figura) | 0.05 | ~0.025 | 0.087 a 23° | ~0.02 |
| Sus ecuaciones, en nuestro código | 0.044 | 0.023 | 0.091 a 22° | 0.016 |
| Nuestro metal con parámetros publicados | 0.094 | 0.106 | no hay pico a 23° | 0.235 |
| Nuestro metal reajustado al DFT (dos variantes) | 0.08 | 0.08 a 0.10 | 0.22 a 0.23 a 23° | 0.07 a 0.09 |

**Qué fallaba.** En el momento donde se acopla el grafeno, los parámetros de arXiv:1906.01922 dan la mitad del desdoblamiento de
espín del DFT (0.048 frente a 0.096 eV) y la banda queda hasta 0.09 eV baja a 30°. `ajusta_nbse2.py` lo reajusta: `NbSe2-DFT` (error 12 meV,
orbitales casi intactos) y `NbSe2-DFT-b` (5 meV, orbitales algo cambiados). La banda de Gani es una aproximación junto a K y Γ:
a 4° queda 0.09 eV por debajo del DFT. Por eso no se espera igualar sus gaps, y los nuestros siguen siendo de 1.5 a 6 veces mayores según el giro.

**Efecto en el dispositivo (giro 4°).** La fase depende mucho del nivel del metal: ±60 meV rompen la pareja 120/200. Con el metal
corregido, 120/200 falla en 3 de 16 casos; **140/240 meV** tiene fases -1/+1 en los 16 (t de 32 a 43, Γ de 5 a 20, tres formas
del salto, metal ±20 meV, dos variantes; `fases_metal_corregido.txt`). Su gap menor va de 0.03 a 0.22: el mínimo sale al mover el metal ±20 meV.

| Frontera, 221 nm, t = 37, Γ = 10 | Dos niveles más bajos | Siguiente |
|---|---|---|
| 140/240, `NbSe2-DFT` | 0.0000 y 0.0037 (mitad en el centro, mitad en los extremos) | 0.18 |
| 140/240, `NbSe2-DFT-b` | 0.0002 y 0.0018 (igual) | 0.20 |
| Control 240/240, las dos | un solo nivel a cero, en los extremos | 0.41 y 0.26 |

Falta: recalcular con este metal las tablas anteriores (siguen con el publicado) y la calibración de t.

### Dos formas de hacer la frontera (metal corregido; t = 33 a 37, Γ = 6 a 10)

Con el metal corregido el acoplamiento a 3.41 Å baja a 29 a 38 meV (antes, 37 a 43), según la forma del salto y la variante.

**Una sola puerta (`barrido_puerta.py`).** La mitad derecha queda al nivel del contacto (210 meV, fase +1) y la izquierda se barre. A 4° la fase pasa
a -1 entre unos 90 y 150 meV (`NbSe2-DFT`) o 100 y 170 (`-b`), y vuelve. El segundo nivel cae a cero solo ahí: en 130 y 140 meV,
los 12 sorteos con ±10 y ±20 meV por celda dan el par en la frontera (nivel 2 por debajo de 0.013; nivel 3 por encima de 0.119).
Pega: subir 70 meV una cinta pegada a un metal pide unos 0.7 V/nm en hBN (estimación electrostática simple; cerca de su ruptura).

**Un codo, sin puerta (`fase_con_giro.py`, `codo.py`). La más prometedora.** El nivel donde cambia la fase sube unos 25 meV por grado de giro
entre 4° y 7°, en las dos variantes. Al nivel del contacto, 2° y 4° dan fase +1 y 7° da -1.

| 221 nm, 210 meV | Fases y gaps | Nivel 1 | Nivel 2 | Nivel 3 |
|---|---|---|---|---|
| Codo 4°/7° | +1 (0.30 / 0.18), -1 (0.11 / 0.12) | hasta 0.007 | hasta 0.017 | desde 0.099 |
| Codo 2°/7° | +1 (0.29 / 0.33), -1 (0.11 / 0.12) | hasta 0.008 | hasta 0.013 | desde 0.101 |
| Controles 4°/4° y 7°/7° | iguales a los dos lados | hasta 0.001 | desde 0.072 | - |

(Dos variantes del metal y desorden de 0, ±10 y ±20 meV por celda.) Al variar t (29 a 38), la forma del salto y el nivel del metal (±20 meV),
el codo 4°/7° tiene fases opuestas en 200 y en 220 meV en 8 de 10 casos; en los otros dos, solo en uno de los dos niveles
(`fases_codo_robustez.txt`). El tramo de 7° es el débil: gap de 0.03 a 0.24.

SUPUESTOS del codo: el carbono no se deforma, la distancia al metal no cambia y el nivel de contacto vale también a 4°.
**Nivel de contacto a 7.6° (DFT, `nivel_contacto.py`; sin relajar y sin espín-órbita):**

| Altura | 23.4° | 7.6° |
|---|---|---|
| 3.30 Å | 205 meV | 194 meV |
| 3.50 Å | 206 meV | 215 meV |
| 3.41 Å (equilibrio a 23.4°, interpolado) | 206 meV | 206 meV |

El giro no mueve el nivel en la distancia de equilibrio, pero a 7.6° sí depende de la altura: unos 10 meV por 0.1 Å. Por eso el tramo -1 debe
aguantar de 194 a 215 meV. A 7.6° no lo hace: con 194 una variante del metal pasa a +1.

**Giro recomendado: 6.8° (`giro_optimo.py`, `giro_optimo.txt`).** Mantiene la fase -1 de 185 a 220 meV en las dos variantes (gap de 0.07 a 0.17 entre 195 y 215).
Codo 4°/6.8° (t = 33, Γ = 6, hasta ±20 meV de desorden, `codo_nivel.txt`):

| Nivel de contacto | Nivel 1 | Nivel 2 | Nivel 3 |
|---|---|---|---|
| 194 meV | hasta 0.016 | hasta 0.038 | desde 0.099 |
| 215 meV | hasta 0.006 | hasta 0.033 | desde 0.112 |

Falta el nivel en el lado de 4° (celdas de 5.8° y 4.7°, en cálculo). Con otros t (29, 38), formas del salto y nivel del metal (±20 meV), 6.8° da -1 en
200 y 220 meV en 8 de 10 casos (`fases_giro_6.8_robustez.txt`). Fallan los dos de `NbSe2-DFT` con el metal desplazado ±20 meV, en uno de los
dos niveles cada uno: los mismos que a 7°. El nivel de las bandas del NbSe2 es, por tanto, la incertidumbre que más pesa.

**Γ, con datos medidos.** arXiv:2511.08466 (leído) cita para la monocapa entre hBN un recorrido libre de unos 15 nm en transporte
(sus refs. 40, 41 y 45), y en la tabla S3 una resistencia de 240 Ω por cuadro y Tc = 3.5 K (Khestanova et al., Nano Lett. 18, 2623). Con ħv = 1.67 eV·Å
y 2.7 estados/eV por celda (`gamma_real.py`):

| Vía | Recorrido | Γ | Codo 4°/7° (nivel 2 / nivel 3, hasta ±20 meV de desorden) |
|---|---|---|---|
| Transporte citado | 15 nm | 6 meV | hasta 0.017 / desde 0.099 |
| Resistencia de 240 Ω | 8 nm | 11 meV | hasta 0.018 / desde 0.089 |
| Prueba | 3 nm | 30 meV | hasta 0.048 / desde 0.079: el par ya no se separa bien |
| Microondas del mismo artículo | ~0.6 nm | ~140 meV | no hay par; una variante pierde la fase opuesta |

La vía de microondas sale de tomar su ec. 26 con ξ0 = 8 nm y Lk/Lk,limpio = 14.95. Contradice al transporte y los autores lo atribuyen a
superficie, varias bandas o confinamiento. Si fuera el Γ real, el dispositivo no funcionaría: hace falta NbSe2 entre hBN, limpio.

**Novedad.** En dos búsquedas no aparece un codo de pocos grados sobre un superconductor Ising ni la fase que vuelve al barrer la puerta. No
prueba que no exista. Antecedentes a citar: Ma et al. (transiciones con puerta en esta clase de cinta) y Ojanen (inversión del espín-órbita).

### Prueba experimental que sale de aquí

Girar el campo dentro del plano, de paralelo a perpendicular a la cinta, debe separar los dos niveles de la frontera sin
tocar los de los extremos, y al volver deben juntarse. Un nivel trivial no tiene por qué hacerlo.

### Cintas dopadas (zigzag de 3 filas, un dopante de cada tipo cada 4 celdas)

| | DFT | Modelo con los parámetros N/B de tbkit |
|---|---|---|
| Solo N: momento por celda | 1.00 μB (60 meV más estable que sin imán) | 1.00 μB |
| Solo N: ancho de la banda útil | 0.60 eV | 0.46 eV |
| Solo N: hueco hasta la banda del otro espín | 0.06 eV | 0.23 eV |
| N/B: momento de cada borde | 0: el cálculo parte con imán y lo pierde | 0 |

- El modelo acierta en lo esencial: el N solo conserva el imán y el par N/B lo apaga. No hace falta cambiar la energía de sitio.
- Los guiones de codopaje con ±1 eV puestos a mano daban una cinta magnética. El DFT no lo confirma a esta concentración: sus
  resultados no sirven aquí. Con menos dopante no se ha calculado en DFT (el modelo recupera imán en los bordes).

## Pendiente, por orden

1. **Acoplamiento real cinta-NbSe2 (lo más importante).** El margen está entre 10 y 30 meV y se usa 20, que es de grafeno.
   DFT de la Janus sobre NbSe2: carga transferida, altura, magnetismo y desdoblamiento de bandas. Son cientos de átomos:
   necesita el clúster. Descarta: t de 40 meV o más, o pérdida del imán.
   Resultado arriba, a tres alturas y con la distancia de equilibrio. Falta: giro real de 4°, relajación y espín-órbita.
2. **Γ real.** Buscar o medir el recorrido libre de la monocapa de NbSe2. Descarta: Γ menor de unos 2 meV.
3. **Δ autoconsistente.** El imán de la cinta puede debilitar el Δ de debajo.
4. **Fluctuaciones del imán.** El campo medio da un imán fijo. Falta su temperatura y el campo necesario para orientarlo.
5. **Señal medible.** Conductancia local y no local de la cinta finita.
6. **Estadística.** Cientos de sorteos de desorden, con vacantes y bordes imperfectos.

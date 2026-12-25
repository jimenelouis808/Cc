# Idea candidata: un cable recto que cruza un escalón de 2H-NbSe2

Sustituye a la versión anterior (doblar el cable), que queda como caso particular. Resultado nuevo **en modelo**; novedad por confirmar.

**Principio.** El apareamiento tipo p de un cable de un solo espín hereda el signo del espín-órbita Ising de la capa que toca.
En 2H-NbSe2 las capas contiguas están giradas 180 grados y ese signo se alterna (Bawden 2016, arXiv:1603.05207). Un cable recto que
cruza un escalón de una capa, o una macla de 60 grados, pasa de +p a -p: unión pi sin campo, sin flujo y sin doblar el cable.

**Control experimental.** Un escalón de dos capas no cambia el signo: no debería dar el par. Un estado trivial de escalón saldría en ambos.
(Deducción por simetría; el escalón doble no se ha calculado.)

## Modelo mínimo (`reglas.py`, `rashba_macla.py`; Delta = 0.3 t, no es un material; parche R=10)

| Caso | Modos a cero en el centro | Gap/Delta |
|---|---|---|
| recta (control) | 0 | 0.31 |
| macla | 2 | 0.32 |
| escalón, salto entre capas 0 a 0.5 t | 2 | 0.29 a 0.32 |
| escalón, enlace del cable al 10 % | 2 | 0.32 |
| codo 60 / codo 120 | 2 / 0 | 0.32 / 0.26 |
| T de 60 / Y de 120 | 1 / 3 | 0.25 / 0.32 |

- Regla: brazo que sale a 0, 120 o 240 cuenta +1; a 60, 180 o 300, -1. Mínimo protegido = |suma|. La estrella de 6 brazos
  (mínimo 0) conserva unos 4 modos por debajo de 0.02 Delta: la regla da un mínimo, no el número exacto.
- Cable a 30 grados de la red: sin gap inducido distinguible del caso sin Ising. Una T de 90 grados tendría un brazo así.
- El par sigue por debajo de 0.0016 Delta con desorden 0.3 t e inclinación de 15 grados a la vez (3 realizaciones).
- Rashba de hasta 0.2 t (lambda = 0.3 t) lo separa menos de 0.015 Delta. La dependencia con la dirección del espín no converge con R.
- El gap oscila entre 0.19 y 0.36 Delta según R (7 a 18); con R=6 los resultados no valen.

## Cinta de grafeno (`zgnr_macla.py`; modelo de Ma et al., Delta = 1 meV, SC de 3 filas, macla por giro del cristal)

| mu, w (eV) | Celdas | Par en la macla, E/Delta | Siguiente nivel |
|---|---|---|---|
| -0.05, 0.1 | 6000 | 0.011, 0.013 | 1.18 |
| -0.05, 0.1 | 9000 | 0.0015, 0.0022 | 1.08 |
| -0.05, 0.02 | 9000 | 0.0017, 0.0017 | 1.08 |
| -0.15, 0.1 | 9000 | 0.013, 0.033 | 0.38 |

Sin macla no queda ningún modo a cero en el tercio central. El gap próximo a Delta sale con solo 3 filas de SC: no convergido.

## Lo que puede matarla

1. **Acoplamiento.** La longitud del Majorana va como v/w^2 (ver "Longitud"). Con w = 20 meV es de 57 a 500 nm; con 100 meV, de 4 a 28 nm
   en los casos con gap mayor de 0.1 Delta. Las 800 celdas de `zgnr_macla.py` eran un efecto del SC de 3 filas.
2. **Prioridad.** El par en una inversión del espín-órbita ya está publicado: Ojanen, PRB 87, 100506 (arXiv:1210.3990), en cables Rashba,
   y Pöyhönen et al. (arXiv:1308.6108), en cadenas helicoidales. Lo que no se ha encontrado es obtenerlo con el escalón 2H o la macla,
   ni el control del escalón doble.
3. **Protección.** Los dos modos comparten sitio y dependen de una simetría; no equivalen a Majoranas separados.
4. **Contacto.** La cinta debe seguir el escalón (unos 6 A) sin romper el acoplamiento.

## Qué aportan los artículos leídos

- 1308.5664: Majorana en esquinas de 120 grados de MoS2 por alternar borde Mo (topológico) y S (trivial); no usa el cambio de signo.
- 1605.01847: propone uniones en T sobre SC Ising sin discutir la dirección cristalina.
- 1912.03279: cable curvo Rashba con simetría temporal; transición 0-pi por curvatura. Otro mecanismo.
- 2603.27214: CrBr2 (aislante) sobre NbSe2 es trivial; J << 0.1 meV. Recomiendan imanes metálicos. Bordes limpios sin estados en el gap.
- 2202.00460: superconductividad inducida en nanografeno sobre Ag/Nb(110), sin señal magnética a 4.7 K. Salen redes irregulares, no cintas.
- 2406.05608: Janus (4,2) y (5,2), un solo borde magnético, banda en el nivel de Fermi sobre Au(111), rendimiento bajo.
- 2511.22713: grafeno con Rashba 0.5 t y Delta 0.2 t, valores irreales; útil su Pfaffiano con desorden (H5).

## Longitud (`longitud.py`, `cinta_finita.py`): SC infinito, Delta = 1 meV, parámetros de SC de Ma et al. (no NbSe2 real)

xi = v/D0, con D0 el apareamiento inducido a energía cero. Control: con lambda = 0 todas dan gap nulo.
d es la profundidad del nivel de Fermi bajo el tope de la banda de valencia.

| Cinta | w = 20 meV | w = 60 meV | w = 100 meV |
|---|---|---|---|
| ZGNR F=.12, d=0.10 | 244 nm (gap 0.411) | 27 nm (gap 0.640) | 10 nm (gap 0.656) |
| ZGNR F=.12, d=0.20 | 501 nm (gap 0.316) | 56 nm (gap 0.555) | 20 nm (gap 0.588) |
| N/B m=4 V=1, d=0.10 | 265 nm (gap 0.382) | 29 nm (gap 0.601) | 11 nm (gap 0.625) |
| N/B m=4 V=1, d=0.20 | 506 nm (gap 0.312) | 55 nm (gap 0.566) | 20 nm (gap 0.571) |
| Janus (4,2), d=0.10 | 100 nm (gap 0.465) | 11 nm (gap 0.711) | 4 nm (gap 0.748) |
| Janus (4,2), d=0.20 | 57 nm (gap 0.472) | 12 nm (gap 0.450) | 28 nm (gap 0.180) |
| Janus (5,2), d=0.10 | 118 nm (gap 0.480) | 13 nm (gap 0.778) | 6 nm (gap 0.752) |
| Janus (5,2), d=0.20 | 70 nm (gap 0.484) | 8 nm (gap 0.691) | 174 nm (gap 0.027) |

- El codopaje N/B probado (m=4, V=1 eV) quita el campo externo pero no acorta el Majorana: la velocidad es la misma.
- La Janus lo acorta porque su banda es más lenta. Con w alto y d = 0.2 eV pierde el gap: ese punto no sirve.
- Cintas finitas, w = 100 meV, d = 0.1 eV: el nivel más bajo de la Janus uniforme baja de 0.68 a 0.003 Delta entre 15 y 44 nm (cota superior).
  Con macla, el par central queda en 0.6 a 1.2 Delta como cota; con el factor gap/D0 (1/34) serían unos 0.04 Delta. No se ve aún que tienda a cero,
  y los términos cruzados de la macla son aproximados.

## Segunda tanda de artículos

- 1603.05207: ARPES con espín en 2H-NbSe2; el signo se alterna por capa y la señal es sobre todo de la capa superior. La polarización se anula en
  Gamma-M, lo que apoya la regla de dirección del cable.
- 1308.6108: dos modos protegidos por simetría quiral en la pared; pico de conductancia de 4e2/h (un Majorana solo da 2e2/h). Un campo débil fuera
  del plano no los separa, igual que aquí la inclinación del espín.
- Cheng y Sun, PRB 99, 184507: unión Ising/semimetal/Ising. Corriente triplete máxima con el imán en el plano y nula fuera de él. Los dos
  superconductores tienen la misma orientación: no tratan la opuesta.
- 2303.03784: lo mismo con interfaces magnéticas; tampoco invierte la orientación.
- 1908.11625: usa un acoplamiento supuesto de 120 Delta = 60 meV con InSb/NbSe2. Los parámetros de NbSe2 están en He et al., Commun. Phys. 1, 40 (2018).

## NbSe2 real (`nbse2.py`): cambia el resultado

NbSe2 de tres orbitales con su red (3.44 A) y su espín-órbita (arXiv:1906.01922, tabla II), Delta = 0.5 meV, autoenergía de segundo orden
proyectada en la banda de la cinta. |t| = 20 meV en el punto K del grafeno (Gani). La forma del salto C-Nb es un SUPUESTO: tres variantes.
Falta: Se explícito, onda de densidad de carga, relajación, transferencia de carga y desorden.

Controles: bandas periódicas y con simetría C3 (1e-15); autoenergía frente a una tira real de 750 Nb, 0.04 % en la parte anómala;
sin espín-órbita y a 30 grados el apareamiento se anula; a 60 grados cambia de signo.

| Cinta, giro 0, t = 20 meV | xi (nm), d = 0.1 | gap/Delta | xi (nm), d = 0.2 | gap/Delta |
|---|---|---|---|---|
| ZGNR F=.12 | 335 a 471 | 0.15 a 0.18 | 479 a 653 | 0.16 a 0.18 |
| N/B m=4 V=1 | 230 a 478 | 0.14 a 0.16 | 425 a 695 | 0.14 a 0.16 |
| Janus (4,2) | 15 a 21 | 0.52 a 0.54 | 170 a 334 | 0.03 a 0.07 |
| Janus (5,2) | 26 a 35 | 0.39 a 0.42 | 245 a 867 | 0 a 0.06 |

- El apareamiento es fuerte cuando kF de la cinta cae donde un espín del NbSe2 tiene más puntos de Fermi que el otro (en Janus, 0.95 a 1.00 1/A: 4 y 2).
- La ventana es estrecha: unos 60 meV en nivel de Fermi y menos de 5 grados en orientación (a 5 grados la Janus (4,2) pasa de 17 a 616 nm).

## Idea nueva: la pared sin escalón (`puerta.py`)

El apareamiento inducido cambia de signo con el nivel de Fermi, sobre NbSe2 plano y uniforme. Janus (4,2), giro 0:

| d (meV) | 20 | 40 | 50 | 60 | 80 | 100 | 120 |
|---|---|---|---|---|---|---|---|
| D0 (meV) | -1.6 | -3.3 | -10.9 | +2.1 | +3.6 | +6.5 | +5.3 |

- El signo de estos puntos es el mismo en las tres formas del salto. También cambia en la Janus a 1 grado y en la ZGNR a 3 y 25 grados; no en la ZGNR a 0.
- Dos tramos de la misma cinta con niveles a ambos lados de 55 meV tendrían número de enrollamiento opuesto y un par de Majoranas entre ellos.
- Cadena de prueba de un espín (no es la cinta): dos modos en la pared por debajo de 1e-11 Delta con rampas de 1 a 60 sitios y desorden; ninguno sin cambio de signo.
- El desnivel puede venir de una puerta o de dopar un tramo con N o B (no calculado).
- Falta: la cinta completa con la pared, el desorden, y saber si una puerta actúa sobre una cinta pegada a un metal.
- Mecanismo próximo: Ojanen (1210.3990) invierte el signo del Rashba con puertas. Aquí no cambia el espín-órbita, sino el punto de Fermi que lo muestrea.

## Tercera tanda de artículos

- 1210.3990: tres fases (+1, 0, -1); el par es degenerado a fase 0; supercorriente máxima cerca de fase cero; resiste asimetría y campo moderados.
- 1412.0151: xi = Z v/Delta_top con Z = 1/(1+Gamma/Delta); justifica Majoranas mucho más cortos que la coherencia del superconductor.
- He et al. (2018): tabla de parámetros solo en el suplemento; se usa la de 1906.01922. NbSe2 con campo en el plano por encima del límite de Pauli
  tiene nodos en Gamma-M: conviene una cinta que no necesite campo.
- Idzuchi et al. (2021): NbSe2/Cr2Ge2Te6/NbSe2; fases medidas de 59 y 259 grados en un SQUID. Es el tipo de medida que haría falta.

## Simulación de la frontera (`tbkit-majorana`, página 5)

Janus (4,2) sobre NbSe2, giro 0°, tramos a 40 y 100 meV, transición de 5 nm. Energías en Δ.

| Caso | Modos cerca de cero | Siguiente nivel | En la frontera |
|---|---|---|---|
| 442 nm | 0.014 y 0.019 | 0.28 | 2 Majoranas |
| 442 nm, desorden 20 meV | 0.011 y 0.018 | 0.23 | 2 |
| 295 nm | 0.015 y 0.037 | 0.30 | 1.9 |
| Control: 100 y 100 meV | uno, solo en los extremos | 0.53–0.56 | 0 |
| Control: 80 y 120 meV (mismo signo) | — | — | 0 |
| Control: sin espín-órbita | ninguno | sin gap | — |

La frontera se comporta como se esperaba en este modelo. Dos avisos:

- El residuo (0.01–0.04 Δ) baja despacio con la longitud, no de forma exponencial.
- La cadena tiene una sola banda y la rampa es ideal. Falta la cinta atómica completa.

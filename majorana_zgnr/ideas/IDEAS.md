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

1. **Longitud.** De 6000 a 9000 celdas la separación baja unas 7 veces: decaimiento de unas 800 celdas, 200 nm. Harían falta brazos de cerca
   de 1 micra. Afecta igual a la propuesta de Ma et al. Salida: bandas planas (superred N/B o cinta Janus). Para 10 nm con gap de 1 meV,
   hbar·v de unos 0.1 eV·A.
2. **Prioridad.** El par en una pared donde se invierte el espín-órbita efectivo ya se conoce en cadenas de Shiba (arXiv:1308.6108).
   Lo que no se ha encontrado publicado es obtenerlo con el escalón 2H o la macla.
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

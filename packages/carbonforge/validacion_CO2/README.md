# CO₂ y N₂ en la schwarzita C168: reproducción de Jiang y Sandler (2005)

J. Jiang y S. I. Sandler, *J. Am. Chem. Soc.* **127**, 11989 (2005). Ajustaron un potencial
carbono–adsorbato a cálculos MP2 sobre fragmentos de C168 y lo compararon con el de Steele
(grafito). Encontraron que el ab initio adsorbe bastante más y separa mucho mejor el CO₂ del N₂.
Aquí se reproducen sus números con el GCMC de carbonforge, paso por paso.

## Modelo (Tabla 1 del artículo)

- **CO₂:** EPM2 de Harris y Yung (C 2.785 Å / 28.999 K / +0.6645 e; O 3.064 Å / 82.997 K;
  C=O 1.161 Å). El suyo se dobla (k_θ/k_B = 153 355.79 K/rad²); **el de aquí es rígido**.
- **N₂:** el de Murthy (3.32 Å / 36.4 K, N–N 1.10 Å, −0.482 e en cada N y +0.964 e en el centro).
- **Carbono–adsorbato:** los parámetros cruzados de su Tabla 1, "ab initio" o "Steele"
  (`carbonforge.adsorption.co2.jiang_sandler`). No se combinan por Lorentz-Berthelot.
- **C168:** las coordenadas de Vanderbilt y Tersoff (*PRL* **68**, 511, 1992, Tabla I,
  a = 21.8 Å), en `c168_vanderbilt_tersoff.extxyz`, escritas por `c168_atoms` de
  nanocarbon_lab. Caja de 2×2×2 celdas, como la suya.

**La geometría importa.** El Goldberg D GC(1,1) del catálogo es la misma red relajada con
otro campo de fuerzas: enlaces de 1.406–1.455 Å contra 1.388–1.454 Å, y la misma densidad
(1.293 contra 1.294 g/cm³). Sólo con esa diferencia, K_H cambió 7 % para el N₂ y 12 % para el
CO₂. Para comparar con un artículo hay que usar su estructura.

## Tabla 2: cobertura cero, 300 K (`henry_jiang.py`)

Inserción de Widom: 10⁶ inserciones por caso y tres semillas. La energía con la pared sale de
una malla (`adsorption/grid.py`: cúbica, 0.15 Å, error medio de 2 K donde la energía es
atractiva) con su corte de 21.8 Å y la cola LJ más allá, que es su corrección de largo alcance.
A cobertura cero la parte de Coulomb no entra, porque C168 no tiene cargas.

| | q_st⁰ aquí (kJ/mol) | artículo | K_H aquí (mol/kg/kPa) | artículo |
|---|---|---|---|---|
| N₂ ab initio | 28.86 ± 0.02 | 28.85 | 0.357 ± 0.003 | 0.34 |
| N₂ Steele | 22.00 ± 0.03 | 21.98 | 0.039 | 0.038 |
| CO₂ ab initio | 43.04 ± 0.15 | 43.36 | 29.8 ± 1.0 | 34.42 |
| CO₂ Steele | 32.27 ± 0.12 | 32.45 | 0.604 ± 0.015 | 0.68 |

(± es la dispersión entre semillas.)

- **El N₂ queda reproducido:** su modelo es el mismo aquí que allá, rígido en los dos.
- **Al CO₂ le faltan unos 0.3 kJ/mol** con los dos potenciales, el mismo desplazamiento en
  ambos. Como K_H depende exponencialmente de la energía, eso da entre 11 y 13 % de K_H.
  **La causa queda abierta.** Su CO₂ se dobla y el de aquí no, pero con su constante
  (k_θ/k_B = 153 356 K/rad²) el ángulo O-C-O fluctúa unos 2.5° a 300 K, poco para explicar
  0.3 kJ/mol. Los parámetros cruzados se comprobaron contra Lorentz-Berthelot de su Steele:
  no están intercambiados.
- **Cortar a 12 Å** en vez de 21.8 Å sin la cola baja q_st entre 0.5 y 0.9 kJ/mol y K_H entre
  20 y 30 % (`--cutoffs 21.8 12`). Con una pared tan densa, el corte no es un detalle.

## Isotermas, 300 K (`isotermas_cadena.py`, figura `isotermas_jiang.png`)

GCMC en su caja de 2×2×2 celdas: pared en malla (21.8 Å más la cola), LJ entre moléculas cortado
a 12 Å, Coulomb por Ewald, 5×10⁵ movimientos de equilibrado y 3×10⁵ de producción por punto.
El reservorio es Peng-Robinson, no gas ideal como el suyo, así que el CO₂ puro llega sólo a
1 MPa (condensa a 6.7 MPa).

**Equilibrado: cada isoterma es una cadena.** Desde una caja vacía, los puntos densos no se
llenan en un tiempo razonable. Con CO₂ ab initio a 1 MPa sólo se acepta el 0.2 % de las
inserciones, y salió 6.6 mmol/g con 3×10⁵ movimientos y 7.0 con 10⁶, todavía subiendo; el
artículo usó 2×10⁷. Aquí cada punto arranca de la configuración final del anterior
(`run_mixture_gcmc(..., initial=...)`). Los 12 puntos desde caja vacía están en
`isotermas_jiang.json` y en la figura como cruces: todos quedan por debajo de la cadena.

Los valores del artículo se **leyeron a ojo de sus figuras** (±0.3 mmol/g, ±10 % en la
selectividad, que está en escala logarítmica). Cargas en mmol/g; error por bloques ≤ 0.04.

| P (kPa) | N₂ ab initio | N₂ Steele | CO₂ ab initio | CO₂ Steele |
|---|---|---|---|---|
| 0.1 | | | 1.66 (2.1) | 0.06 (0.05) |
| 1 | 0.31 (0.3) | 0.04 (0.05) | 4.67 (5.0) | 0.53 (0.5) |
| 10 | 1.64 (1.5) | 0.35 (0.3) | 6.41 (6.6) | 2.84 (2.8) |
| 100 | 4.17 (4.4) | 2.04 (2.0) | 6.91 (7.6) | 5.83 (6.0) |
| 1000 | 6.68 (7.0) | 5.60 (5.5) | 7.29 (8.5) | 6.74 (7.3) |
| 10 000 | 7.76 (7.8) | 7.43 (7.5) | | |

Mezcla CO₂:N₂ = 21:79 (CO₂ / N₂ en mmol/g, selectividad S = (x_CO₂/x_N₂)/(y_CO₂/y_N₂)):

| P total (kPa) | ab initio | S | Steele | S |
|---|---|---|---|---|
| 1 | 2.36 / 0.12 | 75 (100) | 0.13 / 0.03 | 17 (17) |
| 10 | 5.26 / 0.22 | 90 (150) | 0.94 / 0.22 | 16 (18) |
| 100 | 6.38 / 0.23 | 106 (170) | 3.55 / 0.76 | 18 (20) |
| 1000 | 6.90 / 0.22 | 118 (200) | 5.21 / 1.07 | 18 (23) |

Qué se reproduce y qué no:

- **N₂ puro, con los dos potenciales, y CO₂ puro con Steele:** dentro de lo que se puede leer
  en la figura, en toda la isoterma (el CO₂ Steele, 8 % abajo a 1 MPa).
- **CO₂ puro ab initio:** sigue la curva hasta 10 kPa y se satura antes: 9 % abajo a 100 kPa,
  14 % a 1 MPa. Es el mismo sentido que el déficit de Henry, pero más grande, y queda sin
  explicar.
- **La mezcla:** se reproduce lo que el artículo concluye. El potencial ab initio separa el
  CO₂ del N₂ de 5 a 7 veces mejor que el de Steele (S ≈ 75-120 contra 16-18), y la
  selectividad sube con la presión con el ab initio y apenas cambia con Steele. En valor
  absoluto, la S ab initio es el 60-75 % de la publicada, sobre todo por el CO₂ de menos.
  El N₂ de la Figura 8 está pegado al eje y no se puede leer con precisión; el que implican
  su S y su CO₂ (~0.11 mmol/g a 1 kPa y ~0.15 a 1 MPa) se compara con 0.12 y 0.22 de aquí.
- **A 1 kPa con Steele** hay en promedio 1.8 moléculas de N₂ en la caja: esa S se apoya en
  muy pocas.

## Para materiales nuevos

La cadena (`initial=`), las mallas de pared (`wall_grids_for`) y los parámetros cruzados por
especie (`Species.wall_sigma/wall_epsilon`) sirven igual para cualquier estructura del
catálogo: el siguiente paso natural es la selectividad CO₂/N₂ de las superestructuras con
paredes dopadas o funcionalizadas (paredes con carga: entonces sin malla, con Ewald).

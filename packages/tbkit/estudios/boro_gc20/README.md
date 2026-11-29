# Boro en Goldberg D GC(2,0): ¿prefiere el heptágono?

Celda primitiva fcc de 224 átomos (`celda_primitiva.py`, desde
`catalogo/xyz/goldberg-diamond_m2n0.xyz`): 168 átomos en dos hexágonos y un heptágono
(6,6,7) y 56 en tres hexágonos (6,6,6). La literatura (uniones de nanotubos, *Sci. Rep.* 2,
363, 2012) dice que el B prefiere la curvatura negativa, los heptágonos. Modelo: tbkit
`xu_chnob` con cargas autoconsistentes, punto Γ, kT 0.05 eV, celda fija.

| | Sin relajar (`sitios_sin_relajar.py`) | Relajado (`relajar_sitios.py`) |
|---|---|---|
| Geometría de partida | la del catálogo (campo de valencia) | prístino relajado en el modelo: 18.4 eV más bajo, fuerzas de 1.9 a 0.04 eV/Å |
| Dispersión dentro de (6,6,6) | 0.74 eV | 0.36 eV |
| Dispersión dentro de (6,6,7) | 0.76 eV | 0.36 eV |
| Mejor (6,6,7) − mejor (6,6,6) | −0.065 eV | **+0.022 eV** (sitio 19 contra sitio 49) |

Sitios relajados: los 3 de energía más baja y los 3 más alta de cada clase en el cálculo sin
relajar (12 en total, BFGS a 0.05 eV/Å).

**Lo que dice el modelo:** la clase de anillos (si el átomo toca un heptágono) no decide
nada; la diferencia entre las mejores de cada clase cambió de signo al relajar y es menor
que la precisión del modelo. Lo que sí sigue a la energía es la longitud de los enlaces B-C
relajados: el sitio más bajo (49) tiene tres enlaces de 1.512 Å, el más alto (164/7) de
1.481-1.494 Å. El B (enlace B-C ≈ 1.5 Å) quiere sitios donde la red ya está estirada, y eso
lo da la curvatura local, no el tamaño de los anillos vecinos.

Eso es una hipótesis del modelo, no un resultado. `../dft_portatil/boro_GC20_*` tiene los
tres puntos simples DFT que la prueban, sobre estas mismas geometrías: el mejor de cada
clase (49 y 19) y el peor medido (164).

Archivos: `gc20_pristino_relajado.extxyz`, `gcd20_B<sitio>.extxyz` (8 de los 12; los
otros 4 son equivalentes por simetría a alguno de estos: 13≡1, 9≡117≡37, 7≡164),
`sitios_relajados.json`, `sitios_sin_relajar.json`, `gc20_clase_de_sitio.npy`.

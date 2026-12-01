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
  Encaja con la única diferencia de modelo que queda: su CO₂ se dobla para acomodarse a la
  pared curva y el de aquí no.
- **Cortar a 12 Å** en vez de 21.8 Å sin la cola baja q_st entre 0.5 y 0.9 kJ/mol y K_H entre
  20 y 30 % (`--cutoffs 21.8 12`). Con una pared tan densa, el corte no es un detalle.

## Siguiente

Isotermas puras de CO₂ y N₂ (Figura 4) e isoterma y selectividad de la mezcla 21:79
(Figuras 8 y 9), con los dos potenciales, por GCMC con la misma malla.

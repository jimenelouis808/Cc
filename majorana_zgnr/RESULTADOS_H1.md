# H1: comparación con Ma, Pizzochero y Chaudhary (arXiv:2506.14999v3)

## Verificado
- Hoppings 0.218, 0.338, 0.057 eV: Tabla II de Liu et al., MoS2-GGA. En esa tabla eps1 = 1.046 y eps2 = 2.104 eV.
- El gap 0.149 Delta del artículo corresponde a mu = +0.25 eV (Fig. 2d y paneles de la Fig. S4); el pie de la S4 dice -0.25.

## Deducido
- **Orientación.** El artículo cierra el gap en mu = -0.360, -0.047, +0.186 y +0.498 eV. En la cinta aislada los niveles en k = pi sobre la
  subred A (sin contacto con el SC) están en -0.046 y +0.495 eV con F = -0.12, y en -0.495 y +0.046 eV con F = +0.12. Los autores usan
  la orientación equivalente a F = -0.12 en nuestro código (`h1/h1_bordes.py`).
- **mu solo en la cinta.** Las mejores soluciones con exactamente 4 cierres tienen mu fuera del SC (`h1/h1_inversa.py`). Indicio, no prueba.

## No determinado
- eps2 (y material), matrices de hopping por dirección y si w = 0.1 eV incluye el 1/sqrt(2) del giro de espín.
- 2304 variantes discretas (`h1/h1_eps1.py`) y un ajuste de t11, t12, t22 y energía de sitio (`h1/h1_ajuste.py`): ninguna reproduce la curva
  Eg(mu). El ajuste da varias soluciones distintas, así que los datos publicados no fijan los parámetros por esta vía.

## Hipótesis del codopaje frente a lo desconocido (no convergido: 7 filas de SC)
F = 0, m = 3, |V| = 0.5 eV, 2 orientaciones, 3 energías de sitio del SC, 2 valores de w, 2 de lambda, 4 de mu (`h1/h1_robustez.py`):
- con N/B, nu = -1 en 89 de 96 casos; las 7 excepciones tienen energía de sitio +1.104 eV (eps2 de Liu), lambda = 0.2 y V = +0.5;
- sin dopantes, nu = +1 en los 16 casos calculados (energía de sitio -1.0 eV; el resto del control no se terminó de correr);
- el gap va de 0.002 a 0.998 Delta: ningún valor de gap es una predicción.

## Acoplamiento realista
Con w = 20 meV (estimación DFT de Gani et al. para grafeno/NbSe2) en vez de 100 meV, mismo codopaje, lambda = 0.2 eV y 3 valores de mu (`h1/h1_w_dft.py`):
- nu = -1 en 18 de 18 casos (con w = 100 meV, 16 de 18);
- el gap baja a entre 0.0005 y 0.58 Delta. En 15 de 18 casos es menor que 0.07 Delta, es decir, 0.07 meV con Delta = 1 meV.
El límite de la propuesta pasa a ser el tamaño del gap, no la topología. No convergido.

## Versión publicada de Ma et al.
Mater. Quantum Technol. 6, 041001 repite los parámetros de la v3 y no aclara lo pendiente. Ver `ARTICULOS.md`.

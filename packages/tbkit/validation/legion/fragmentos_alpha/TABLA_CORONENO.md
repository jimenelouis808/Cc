# Coroneno: α (Å³) y dα/dQ (Å²/amu^½) por código y base

Generado por `tabla_coroneno.py`; no editar a mano. Campo 0.005 V/Å. α de GPAW y QE en +s (tbkit: equilibrio). Última columna: (xx + yy) de dα/dQ frente a GPAW FD h 0.18.

## G (mode_0079)

| cálculo | α xx | α zz | dα/dQ xx | dα/dQ yy | dα/dQ zz | plano / FD |
|---|---|---|---|---|---|---|
| GPAW FD h 0.18 | 63.7 | 19.3 | 6.06 | 6.06 | -0.05 | 1.00 |
| GPAW FD h 0.15 | 63.7 | 19.3 | 6.06 | 6.06 | -0.05 | 1.00 |
| GPAW LCAO dzp | 58.7 | 12.4 | 5.91 | 5.91 | -0.01 | 0.97 |
| QE 60 Ry | 57.8 | 18.9 | 4.96 | 5.02 | -0.04 | 0.82 |
| QE 80 Ry | 57.8 | 18.9 | 4.95 | 5.19 | -0.06 | 0.84 |
| QE 60 Ry, caja +8 Å | 60.3 | 18.9 | 5.28 | 5.54 | -0.03 | 0.89 |
| tbkit (α de equilibrio) | 64.6 | 18.6 | 7.76 | 7.76 | -0.04 | 1.28 |

## respiración (mode_0025)

| cálculo | α xx | α zz | dα/dQ xx | dα/dQ yy | dα/dQ zz | plano / FD |
|---|---|---|---|---|---|---|
| GPAW FD h 0.18 | 62.6 | 19.3 | -2.28 | -2.28 | -0.47 | 1.00 |
| GPAW FD h 0.15 | 62.6 | 19.3 | -2.28 | -2.28 | -0.47 | 1.00 |
| GPAW LCAO dzp | 57.7 | 12.4 | -2.14 | -2.14 | -0.16 | 0.94 |
| QE 60 Ry | 57.1 | 18.8 | -2.01 | -1.94 | -0.51 | 0.87 |
| tbkit (α de equilibrio) | 64.6 | 18.6 | -2.20 | -2.20 | -0.28 | 0.97 |

La caja +8 Å mueve α un 4 % y dα/dQ(G) un 6-10 %, hacia FD.
Solo hay dos tamaños de caja en QE: no se extrapola todavía.

"""Frontera sin puerta: la cinta hace un codo de pocos grados sobre el mismo NbSe2.

    uv run python majorana_zgnr/dft/contacto/codo.py METAL T GAMMA GIRO1 GIRO2 [NIVEL CELDAS]

El nivel es el del contacto (210 meV) en toda la cinta; solo cambia el giro respecto al cristal.
Cada mitad lleva el apareamiento de su giro y se pasa de uno a otro en unos 5 nm.
Imprime los niveles sin desorden y con ±10 y ±20 meV por celda (12 sorteos), y qué parte de cada
nivel está en el tercio central. Con GIRO1 = GIRO2 es el control.

SUPUESTOS: el codo no deforma el carbono ni cambia la distancia al metal, y la banda propia de
la cinta es la misma a los dos lados.
"""

import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, toeplitz

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
argumentos, sys.argv = sys.argv[1:], sys.argv[:1]     # el otro guion no debe leer estos giros
with redirect_stdout(io.StringIO()):
    from fase_con_banda_dft import cinta  # la Janus con la banda del DFT

from tbkit.majorana import nambu  # noqa: E402
from tbkit.majorana.superconductor import Salto, Superconductor  # noqa: E402

metal = argumentos[0]
t, gamma, g1, g2 = map(float, argumentos[1:5])
nivel = float(argumentos[5]) / 1e3 if len(argumentos) > 5 else 0.210
N = int(argumentos[6]) if len(argumentos) > 6 else 300
salto = Salto(Superconductor.cargar(metal), t)

# --- El metal integrado para cada giro y la banda útil de la cinta con él ---
modelos = {g: nambu.completo(cinta, salto, g, 2 * N, gamma=1e-3 * gamma, ny=1001)
           for g in {g1, g2}}
fases = [f"{modelos[g].enrollamiento(nivel)[0]:+d}·{modelos[g].gap(nivel):.2f}" for g in (g1, g2)]
bandas = [modelos[g].banda(nivel) for g in (g1, g2)]

# --- La cinta finita: cada enlace usa el giro del punto medio entre sus dos celdas ---
r = np.arange(N)
x = (r - (N - 1) / 2) * cinta.largo / 10
derecha = 0.5 * (1 + np.tanh((x[:, None] + x) / 2 / 2.5))
K = bandas[0].K
mas, menos = (np.exp(s * 1j * np.outer(r, K)) / len(K) for s in (1, -1))
h, p = np.zeros((2, 2 * N, 2 * N), complex)
for b, peso in zip(bandas, (1 - derecha, derecha), strict=True):
    for i in range(2):
        for j in range(2):
            bloque = np.s_[i * N:(i + 1) * N, j * N:(j + 1) * N]
            h[bloque] += peso * toeplitz(mas @ b.H[:, i, j], menos @ b.H[:, i, j])
            p[bloque] += peso * toeplitz(mas @ b.P[:, i, j], menos @ b.P[:, i, j])

# --- Niveles, sin y con desorden ---
centro = np.abs(x) < x[-1] / 3
print(f"{metal} t {t:g} Γ {gamma:g} nivel {1e3 * nivel:.0f} giros {g1:g}°/{g2:g}° "
      f"({x[-1] - x[0]:.0f} nm) fases {fases}")
for desorden, sorteos in ((0, 1), (10, 12), (20, 12)):
    E, C = [], []
    for semilla in range(sorteos):
        local = np.random.default_rng(semilla).uniform(-1, 1, N) * 1e-3 * desorden
        m = h + np.diag(np.r_[local, -local])
        e, v = eigh(m, p, subset_by_index=[N, N + 3])
        dens = np.abs(v[:N]) ** 2 + np.abs(v[N:]) ** 2
        E.append(e / bandas[0].delta)
        C.append(dens[centro].sum(0) / dens.sum(0))
    E, C = np.array(E), np.array(C)
    print(f"  ±{desorden:2d} meV: nivel 1 hasta {E[:, 0].max():.4f}, nivel 2 de {E[:, 1].min():.4f} a "
          f"{E[:, 1].max():.4f}, nivel 3 desde {E[:, 2].min():.3f}; en la frontera, niveles 1+2: "
          f"{2 * C[:, :2].sum(1).mean():.2f} mitades")

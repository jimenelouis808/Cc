"""Fase topológica de la Janus con la banda de valencia del DFT en lugar de la del modelo.

La forma de los estados sigue siendo la del modelo; solo se corrige su energía E(K).

    uv run python majorana_zgnr/dft/fase_con_banda_dft.py 0 4      (giros, en grados)
"""

import json
import sys
from pathlib import Path

import numpy as np

from tbkit.majorana import tasks, wall, wire

d = json.loads((Path(__file__).parent / "resultados" / "janus4.json").read_text())
K0, bandas = np.array(d["kx"]), np.array(d["bandas"][0]) - d["fermi"]
E_DFT = bandas[:, int(np.median((bandas < 0).sum(1))) - 1]
E_DFT -= E_DFT.max()


class CintaDFT(wire.Cinta):
    """La cinta del modelo con su banda de valencia movida a la energía del DFT."""

    def h(self, K, espin):
        m = super().h(K, espin)
        if espin != self.quien[1]:
            return m
        K = np.atleast_1d(K)
        e, v = np.linalg.eigh(m)
        b = self.quien[2]
        doblado = np.pi - np.abs(np.mod(K, 2 * np.pi) - np.pi)       # E(K) = E(-K)
        cambio = self.quien[0] + np.interp(doblado, K0, E_DFT) - e[:, b]
        return m + cambio[:, None, None] * v[:, :, b, None] * v[:, None, :, b].conj()


# --- Cinta del modelo con t y U ajustados, y la corrección encima ---
caso = tasks.completa({"cinta": {"t": 2.5, "U": 2.5}})
base = tasks.cinta(caso)
cinta = CintaDFT(**{k: getattr(base, k) for k in base.__dataclass_fields__})
cinta.quien = base.valencia()
niveles = np.arange(20, 341, 20)
print("nivel (meV)", *(f"{x:6d}" for x in niveles))
for giro in map(float, sys.argv[1:]):
    f = tasks.completo(cinta, caso, giro, 600, 701)
    r = [(f.enrollamiento(x / 1e3)[0], f.gap(x / 1e3)) for x in niveles]
    print(f"giro {giro:4.0f}°  ", *(f"{a:+d}·{g:.2f}" for a, g in r))
    # --- La mejor pareja de fases opuestas, y su frontera ---
    parejas = [(min(r[i][1], r[j][1]), i, j) for i in range(len(r)) for j in range(i)
               if r[i][0] * r[j][0] < 0]
    if parejas:
        _, i, j = max(parejas)
        q = wall.pared(f, niveles[j] / 1e3, niveles[i] / 1e3, 300)
        print(f"  tramos {niveles[j]}/{niveles[i]} meV:", q.niveles[:4].round(3),
              f"Majoranas en la frontera {q.en_pared:.1f}")

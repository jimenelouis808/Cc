"""Compara las bandas y el imán del DFT con el modelo de Hubbard, y ajusta t y U.

    uv run python majorana_zgnr/dft/compara.py janus4 zz4     (desde el entorno de tbkit)
"""

import json
import sys
from pathlib import Path

import numpy as np
from ase import Atoms

from tbkit.majorana import wire

AQUI = Path(__file__).parent


def valencia_y_conduccion(bandas, ocupadas):
    """Última banda llena y primera vacía de un espín, dadas cuántas hay llenas."""
    return bandas[:, ocupadas - 1], bandas[:, ocupadas]


for nombre in sys.argv[1:]:
    # --- Datos del DFT: energías desde el nivel de Fermi ---
    d = json.loads((AQUI / "resultados" / f"{nombre}.json").read_text())
    K, bandas = np.array(d["kx"]), np.array(d["bandas"]) - d["fermi"]
    llenas = [int(np.median((b < 0).sum(1))) for b in bandas]
    arriba, abajo = (valencia_y_conduccion(b, n) for b, n in zip(bandas, llenas, strict=True))
    print(f"\n{nombre}: momento DFT {d['momento']:.2f} μB, E(imán) - E(sin imán) = "
          f"{1e3 * (d['energia'] - d['energia_sin_iman']):.0f} meV por celda")
    tope = max(arriba[0].max(), abajo[0].max())

    def fila(texto, a, b):
        """Las cifras que decide el modelo: bandas magnéticas junto al nivel de Fermi."""
        t0 = max(a[0].max(), b[0].max())
        print(f"{texto:18s} valencia ↑ [{a[0].min() - t0:+.2f}, {a[0].max() - t0:+.2f}]  "
              f"↓ [{b[0].min() - t0:+.2f}, {b[0].max() - t0:+.2f}]  conducción ↑ "
              f"[{a[1].min() - t0:+.2f}, {a[1].max() - t0:+.2f}]  ↓ [{b[1].min() - t0:+.2f}, "
              f"{b[1].max() - t0:+.2f}]")
    fila("DFT", arriba, abajo)
    # --- El modelo, en la geometría relajada, con varias t y U ---
    atoms = Atoms(d["simbolos"], d["posiciones"], cell=[d["largo"], 40, 20],
                  pbc=[True, False, False])
    mejor = None
    for t in (2.4, 2.5, 2.6, 2.7, 2.88):
        for razon in (0.9, 1.0, 1.1, 1.2):
            w = wire.resuelve(atoms, t=t, U=razon * t, puntos_k=24)
            e = [w.bandas(K, s) for s in (1, -1)]
            n = [int(np.median((b < 0).sum(1))) for b in e]
            if w.momentos.sum() * d["momento"] < 0:
                e, n = e[::-1], n[::-1]
            a, b = (valencia_y_conduccion(x, m) for x, m in zip(e, n, strict=True))
            t0 = max(a[0].max(), b[0].max())
            error = np.sqrt(np.mean([(p - t0 - (q - tope)) ** 2 for p, q in
                                     zip((*a, *b), (*arriba, *abajo), strict=True)]))
            if (t, razon) == (2.88, 1.0):
                fila("modelo 2.88/2.88", a, b)
                print(f"{'':18s} error {1e3 * error:.0f} meV")
            if mejor is None or error < mejor[0]:
                mejor = (error, t, razon * t, a, b)
    fila(f"mejor {mejor[1]:.2f}/{mejor[2]:.2f}", *mejor[3:])
    print(f"{'':18s} error {1e3 * mejor[0]:.0f} meV")

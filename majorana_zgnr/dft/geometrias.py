"""Escribe las geometrías del DFT con los momentos del modelo como punto de partida.

    uv run python majorana_zgnr/dft/geometrias.py      (desde el entorno de tbkit)
"""

from pathlib import Path

import numpy as np
from ase.io import write

from tbkit.majorana import wire

DESTINO = Path(__file__).parent / "geometrias"

# --- Janus (la del resultado principal), zigzag limpia y dopadas cada 4 celdas ---
CASOS = {"janus4": wire.janus(4), "zz4": wire.zigzag(4), "zz3N": wire.zigzag(3, 4, "N"),
         "zz3NB": wire.zigzag(3, 4, "N/B")}

if __name__ == "__main__":
    DESTINO.mkdir(exist_ok=True)
    for nombre, atoms in CASOS.items():
        w = wire.resuelve(atoms)
        m0 = np.zeros(len(atoms))
        m0[w.sitios] = w.momentos
        # El modelo puede salir sin imán (N/B): se parte de los bordes con imán opuesto y que
        # el DFT decida.
        if np.abs(m0).max() < 0.01:
            y = atoms.positions[:, 1]
            c = np.array(atoms.get_chemical_symbols()) != "H"
            m0[c & (y < y[c].min() + 1)], m0[c & (y > y[c].max() - 1)] = 0.25, -0.25
        atoms.arrays["m0"] = m0
        write(DESTINO / f"{nombre}.extxyz", atoms)
        print(nombre, atoms.get_chemical_formula(), f"m modelo {w.momentos.sum():.2f}")

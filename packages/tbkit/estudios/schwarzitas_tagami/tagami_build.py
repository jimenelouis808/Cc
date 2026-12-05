"""Construye las celdas de las cuatro schwarzitas de Tagami a partir de los átomos extraídos
por figatoms.py: pasa a coordenadas fraccionarias, quita repetidos y comprueba coordinación."""
import numpy as np
from ase import Atoms
from ase.io import write
S = "/tmp/claude-0/-home-user-Cc/0495242d-7cd2-5e51-b6e4-d3296f40ec00/scratchpad/"
spec = {"mmc2": ("6-1-1-p", 14.48, 176), "mmc4": ("6-1-2-p", 13.52, 152),
        "mmc6": ("6-1-3-p", 13.12, 152), "mmc8": ("8-4-2-p", 14.25, 168)}
# --- Cada estructura: figura → celda cúbica de lado a (Å), átomos sin repetir --------------
for key, (name, a, natoms) in spec.items():
    A = np.load(S + f"tagami_supp/1-s2.0-S0008622314004096-{key}_atoms.npy")
    f = np.mod(A + 50.0, 100.0) / 100.0
    f[f > 1 - 1e-4] = 0.0
    uniq = []
    for p in f:
        if not any(np.linalg.norm(((p - q) + 0.5) % 1.0 - 0.5) < 1e-3 for q in uniq):
            uniq.append(p)
    at = Atoms("C" * len(uniq), scaled_positions=uniq, cell=[a] * 3, pbc=True)
    # Comprobación: todos los C con 3 vecinos y longitudes de enlace razonables.
    d = at.get_all_distances(mic=True); np.fill_diagonal(d, 9)
    coord = (d < 1.75).sum(1); bonds = d[d < 1.75]
    print(name, "atoms", len(at), "(paper", natoms, ") coordination", np.unique(coord, return_counts=True), "bonds", bonds.min().round(3), bonds.max().round(3))
    write(S + f"elec/tagami_{name}.extxyz", at)

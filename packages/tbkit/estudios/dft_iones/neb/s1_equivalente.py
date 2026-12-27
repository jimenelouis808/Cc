"""Escribe ``s1b.extxyz``: el Na en un sitio equivalente a s1 por simetría, junto a s2 pero distinto
del s1 calculado, con los átomos del anfitrión en el orden de las relajaciones DFT (lo que el NEB
necesita para emparejar átomos). Es el extremo del trayecto s2 → s1b, que cierra el canal
s1 → s2 → s1b de la difusión de largo alcance.

    /home/user/Cc/.venv/bin/python s1_equivalente.py
"""
import itertools
from pathlib import Path

import numpy as np
from ase.geometry import find_mic
from ase.io import read, write
from scipy.spatial import cKDTree

DFT = Path(__file__).resolve().parent.parent

# --- Estructuras DFT relajadas: anfitrión, Na en s1 y Na en s2 -------------------------------
host = read(DFT / "Dtb_GC10" / "tareas" / "relax" / "final.extxyz")
s1 = read(DFT / "Dtb_GC10_Na_s1" / "tareas" / "relax" / "final.extxyz")
s2 = read(DFT / "Dtb_GC10_Na_s2" / "tareas" / "relax" / "final.extxyz")
frac = host.get_scaled_positions() % 1
tree = cKDTree(frac, boxsize=1.0)

# --- Operaciones de simetría del anfitrión: las 48 rotaciones cúbicas con su traslación -----
ops = []
for perm in itertools.permutations(range(3)):
    for signs in itertools.product((1, -1), repeat=3):
        rot = np.zeros((3, 3))
        for row, (col, sign) in enumerate(zip(perm, signs)):
            rot[row, col] = sign
        for k in range(len(frac)):
            shift = (frac[k] - rot @ frac[0]) % 1
            if tree.query((frac @ rot.T + shift) % 1)[0].max() < 0.01:
                ops.append((rot, shift))

# --- Sitio s1 equivalente más cercano a s2 que no sea el s1 calculado -----------------------
na1 = s1.get_scaled_positions()[-1] % 1
na2 = s2.positions[-1]
own = find_mic(s1.positions[-1] - na2, host.cell)[1]
best = None
for rot, shift in ops:
    site = (rot @ na1 + shift) % 1
    dist = find_mic(site @ host.cell - na2, host.cell)[1]
    if abs(dist - own) > 0.05 and (best is None or dist < best[0]):
        best = (dist, rot, shift)
dist, rot, shift = best
print(f"s2 → s1 calculado {own:.2f} Å; s2 → s1b {dist:.2f} Å")

# --- s1 transformado por esa operación y reordenado al orden de los átomos del anfitrión ----
moved = (s1.get_scaled_positions() @ rot.T + shift) % 1
order = cKDTree(moved[:-1] % 1, boxsize=1.0).query(frac)[1]
assert len(set(order)) == len(order), "la operación no empareja los átomos uno a uno"
out = s1.copy()
target = np.vstack([moved[:-1][order], moved[-1:]])
# Imagen mínima respecto de s2 para que el NEB no cruce la celda con ningún átomo.
ref = s2.get_scaled_positions()
target = ref + ((target - ref + 0.5) % 1 - 0.5)
out.set_scaled_positions(target)
write(Path(__file__).resolve().parent / "s1b.extxyz", out)
print("desplazamiento máx. de un C respecto de s2 (Å):",
      np.linalg.norm(out.positions[:-1] - s2.positions[:-1], axis=1).max().round(3))

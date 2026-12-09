"""Goldberg D GC(2,0): conventional cubic cell -> 224-atom fcc primitive; site classes by ring membership."""
import itertools
from collections import Counter, deque

import numpy as np
from pathlib import Path
from ase import Atoms
from ase.io import read, write

# --- Celda cúbica convencional del catálogo y su celda primitiva fcc (1/4 del volumen) ----
conv = read(Path(__file__).resolve().parents[4] / "catalogo/xyz/goldberg-diamond_m2n0.xyz")
a = conv.cell.lengths()[0]
prim_cell = 0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
# Coordenadas fraccionarias en la primitiva; se quedan solo los átomos no repetidos.
frac = np.linalg.solve(prim_cell.T, conv.get_positions().T).T
frac = np.mod(frac + 1e-6, 1.0) - 1e-6
keep, seen = [], []
for i, f in enumerate(frac):
    g = np.mod(np.round(f, 5), 1.0)
    if not any(np.allclose(g, s, atol=1e-4) or np.allclose(np.abs(g - s), 1, atol=1e-4) for s in seen):
        seen.append(g)
        keep.append(i)
prim = Atoms("C" * len(keep), scaled_positions=np.mod(frac[keep], 1.0), cell=prim_cell, pbc=True)
print("primitive atoms", len(prim), "a_conv", round(a, 3))
# Comprobación: coordinación de cada átomo (todos deberían tener 3) y rango de enlaces.
d = prim.get_all_distances(mic=True)
np.fill_diagonal(d, 9)
coord = (d < 1.7).sum(1)
print("coordination", np.unique(coord, return_counts=True), "bond range", d[d < 1.7].min().round(3), d[d < 1.7].max().round(3))
write(Path(__file__).resolve().parent / "gc20_primitiva.extxyz", prim)
# --- Clase de cada sitio: tamaños de los tres anillos que pasan por el átomo -------------
# ring membership: shortest-cycle rings through each bond pair (C168: faces are 6 and 7 rings)
nb = [list(np.where(d[i] < 1.7)[0]) for i in range(len(prim))]
def shortest_ring(i, j, k):
    # smallest cycle containing path j-i-k
    target = k
    start = j
    prev = {start: None}
    q = deque([start])
    while q:
        u = q.popleft()
        if u == target:
            break
        for v in nb[u]:
            if v == i or v in prev:
                continue
            prev[v] = u
            q.append(v)
    n, u = 0, target
    while u is not None:
        n += 1
        u = prev[u]
    return n + 1
sig = []
for i in range(len(prim)):
    rings = sorted(shortest_ring(i, j, k) for j, k in itertools.combinations(nb[i], 2))
    sig.append(tuple(rings))

print("site classes (ring sizes at the atom):", Counter(sig))
np.save(Path(__file__).resolve().parent / "gc20_clase_de_sitio.npy", np.array([str(s) for s in sig]))

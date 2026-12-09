# ruff: noqa: E701, E702, E731  (registro del cálculo tal como corrió; estilo sin tocar)
"""Pyrrolic option (a): N in the pentagon of a reconstructed monovacancy, no H.

One vacancy per screw orbit (orbits.json). Around the vacancy V each pair of its three
neighbours (ri, rj) closes the ring they share with V; if that ring was a hexagon the new
ring is a pentagon (5-9 reconstruction; the third neighbour stays two-coordinated in the
big ring). N goes on either atom of the new bond. Initial guess: ri and rj pulled toward each
other to 1.60 Å. Writes q{V}_{N}_{partner}.extxyz with info['anchor'] = the N.
C478N: odd electron count, like graphitic N."""
import json
import sys
from collections import deque
from pathlib import Path
import numpy as np
from ase.io import read, write
from ase.neighborlist import neighbor_list

host = read(sys.argv[1]); spec = json.load(open(sys.argv[2])); out = Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
i, j = neighbor_list("ij", host, 1.8)
nbr = {k: set(j[i == k].tolist()) for k in range(len(host))}


def path_nodes(a, b, banned):
    """Nodes on the shortest path a -> b avoiding `banned` (BFS), including a and b."""
    prev = {a: None}; q = deque([a])
    while q:
        x = q.popleft()
        if x == b:
            break
        for y in nbr[x]:
            if y != banned and y not in prev:
                prev[y] = x; q.append(y)
    n, x = 0, b
    while x is not None:
        n += 1; x = prev[x]
    return n


count = 0
for o in spec["atom_orbits"]:
    v = o["atom"]
    rim = sorted(nbr[v])
    if len(rim) != 3:
        continue
    for a in range(3):
        for b in range(a + 1, 3):
            ri, rj = rim[a], rim[b]
            if path_nodes(ri, rj, v) + 1 != 6:          # the ring V shares with ri, rj
                continue
            for n_at, partner in ((ri, rj), (rj, ri)):
                x = host.copy()
                d = x.get_distance(n_at, partner, mic=True, vector=True)
                r = np.linalg.norm(d); shift = 0.5 * (r - 1.60) * d / r
                x.positions[n_at] += shift; x.positions[partner] -= shift
                x[n_at].symbol = "N"
                del x[v]
                new = lambda k: k - (k > v)
                x.info = {"anchor": new(n_at), "vacancy": v, "partner": new(partner)}
                write(out / f"q{v:03d}_{n_at:03d}_{partner:03d}.extxyz", x)
                count += 1
print("candidates", count)

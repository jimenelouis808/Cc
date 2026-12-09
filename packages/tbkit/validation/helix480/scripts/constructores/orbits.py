# ruff: noqa: E701, E702, E731  (registro del cálculo tal como corrió; estilo sin tocar)
"""tbkit side: screw orbits of atoms, bonds and pentagon-exterior pairs of the relaxed helix
-> JSON for the candidate builder (nanocarbon_lab side reads only the JSON and the extxyz)."""
import json
import sys
from ase.io import read
from ase.neighborlist import neighbor_list
sys.path.insert(0, "/home/user/Cc/packages/tbkit")
from tbkit import screw as S
from tbkit.sites import ring_cycles

a = read(sys.argv[1]); out = sys.argv[2]
sc = S.find(a, 10)
orb_of = {}
for o, orbit in enumerate(sc.orbits()):
    for i in orbit: orb_of[i] = o
i, j = neighbor_list("ij", a, 1.8)
bonds = sorted({tuple(sorted((int(x), int(y)))) for x, y in zip(i, j)})
def bond_key(b):  # orbit of a bond: the set of its images
    return min(tuple(sorted((int(sc.perms[k][b[0]]), int(sc.perms[k][b[1]])))) for k in range(10))
bond_orbits = {}
for b in bonds: bond_orbits.setdefault(bond_key(b), b)
rings = [list(p) for p, _ in ring_cycles(a, 7)]
env = {}
for r in rings:
    for x in r: env.setdefault(x, []).append(len(r))
pent = [r for r in rings if len(r) == 5]
nbr = {k: [] for k in range(len(a))}
for x, y in zip(i, j): nbr[int(x)].append(int(y))
pyrrolic = {}
for r in pent:
    for x in r:
        for y in nbr[x]:
            if y not in r:
                key = min((int(sc.perms[k][x]), int(sc.perms[k][y])) for k in range(10))
                pyrrolic.setdefault(key, (x, y))
reps = sc.representatives()
json.dump({"screw_deviation": sc.deviation,
           "atom_orbits": [{"atom": r, "rings": sorted(env.get(r, []))} for r in reps],
           "bond_orbits": [list(b) for b in bond_orbits.values()],
           "pyrrolic_pairs": [list(p) for p in pyrrolic.values()],
           "neighbours": {str(k): v for k, v in nbr.items()}}, open(out, "w"))
print(len(reps), "atom orbits,", len(bond_orbits), "bond orbits,", len(pyrrolic), "pyrrolic pairs")

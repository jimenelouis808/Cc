import numpy as np
from ase.io import read
from tbkit.params import xu_carbon
from tbkit.hamiltonian import System
from tbkit.solver import diagonalise
at = read("/tmp/claude-0/-home-user-Cc/0495242d-7cd2-5e51-b6e4-d3296f40ec00/scratchpad/elec/tagami_6-1-1-p.extxyz")
s = System.build(at, xu_carbon()); h = 2 * len(at)
g = np.linspace(0, 0.5, 26)
ks = np.array([[kx, ky, 0.5] for kx in g for ky in g])
E = np.sort(diagonalise(s, ks, None, vectors_too=False)[0], axis=1)
gap = (E[:, h] - E[:, h - 1]).reshape(len(g), len(g))
small = np.argwhere(gap < 0.01)
print("kz = pi/a: points with direct gap < 10 meV:", len(small), "of", gap.size)
r = np.sqrt((0.5 - g[small[:, 0]]) ** 2 + (0.5 - g[small[:, 1]]) ** 2)
print("their distance from R(0.5,0.5) in units of 2pi/a: min %.3f max %.3f mean %.3f" % (r.min(), r.max(), r.mean()))
mid = (E[:, h] + E[:, h - 1]) / 2
print("energy of the crossings: %.3f to %.3f eV (spread %.0f meV)" % (mid[gap.ravel() < 0.01].min(), mid[gap.ravel() < 0.01].max(), 1000 * np.ptp(mid[gap.ravel() < 0.01])))
for row in range(0, 26, 2):
    print("".join("#" if gap[row, c] < 0.01 else ("+" if gap[row, c] < 0.05 else ".") for c in range(26)))

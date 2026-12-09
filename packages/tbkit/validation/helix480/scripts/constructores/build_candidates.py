# ruff: noqa: E701, E702, E731  (registro del cálculo tal como corrió; estilo sin tocar)
"""nanocarbon_lab side: dopant candidates of the relaxed helix, one per screw orbit.
Graphitic N (one per atom orbit), pyridinic N4V2 (one per bond orbit), pyrrolic N-H (one per
pentagon-exterior pair orbit), -NH2 + H (one per atom orbit x each neighbour for the H).
Writes extxyz files with info['anchor'] (and 'h_on') for structure_screening's free radius."""
import json
import sys
from pathlib import Path
import numpy as np
from ase import Atoms
from ase.io import read, write
from ase.neighborlist import neighbor_list
from nanocarbon_lab.dopants.substitutional import substitute_atoms
from nanocarbon_lab.dopants.nitrogen import pyridinic_divacancy, pyrrolic_vacancy
from nanocarbon_lab.functionalize.attach import functionalize

host = read(sys.argv[1]); spec = json.load(open(sys.argv[2])); out = Path(sys.argv[3])
for d in ("graphitic", "pyridinic", "pyrrolic", "amine"): (out / d).mkdir(parents=True, exist_ok=True)
nbr = {int(k): v for k, v in spec["neighbours"].items()}
refused = []
for o in spec["atom_orbits"]:
    r = o["atom"]
    if (out / "graphitic" / f"g{r:03d}.extxyz").exists():
        continue
    x = substitute_atoms(host, [r], "N"); x.info = {"anchor": r}
    write(out / "graphitic" / f"g{r:03d}.extxyz", x)
for b in spec["bond_orbits"]:
    try:
        x = pyridinic_divacancy(host, tuple(b)); x.info = {"anchor": int(b[0])}
        write(out / "pyridinic" / f"p{b[0]:03d}_{b[1]:03d}.extxyz", x)
    except ValueError as e:
        refused.append(("pyridinic", b, str(e)))
for ra, rm in spec["pyrrolic_pairs"]:
    try:
        x = pyrrolic_vacancy(host, ra, rm); x.info = {"anchor": int(ra)}
        write(out / "pyrrolic" / f"y{ra:03d}_{rm:03d}.extxyz", x)
    except ValueError as e:
        refused.append(("pyrrolic", [ra, rm], str(e)))
# amine: NH2 grafted by nanocarbon_lab (outer face, steric check), H on a neighbour placed on
# a cone around its POAV (<= 35 deg, every C-C at >= 90 deg: the relaxation pyramidalises it) and the NH2 turned about C-N, the
# pair chosen for the largest clearance (the lesson of the 204 coil: never along bare POAVs).
i, j, D = neighbor_list("ijD", host, 1.8)
L = float(host.cell[2, 2])
def poav(k):
    v = -D[i == k].sum(axis=0); return v / np.linalg.norm(v)
def dist(p, q):
    """Distances from points p (m,3) to q (n,3), periodic along z only."""
    d = p[:, None, :] - q[None, :, :]
    d[..., 2] -= L * np.round(d[..., 2] / L)
    return np.linalg.norm(d, axis=2)
only = [x for x in sys.argv[4:]]          # optional: subset of anchors
for o in spec["atom_orbits"]:
    r = o["atom"]
    if only and str(r) not in only:
        continue
    if all((out / "amine" / f"a{r:03d}_h{h:03d}.extxyz").exists() for h in nbr[r]):
        continue
    try:
        g = functionalize(host, "amine", count=1, where=f"atoms:{r}", face="outer", seed=0)
    except ValueError as e:
        refused.append(("amine", r, str(e))); continue
    if len(g) != len(host) + 3:
        refused.append(("amine", r, "steric")); continue
    nN = len(host); axis = g.positions[nN] - g.positions[r]; axis /= np.linalg.norm(axis)
    others = [k for k in range(nN) if k != r]
    for h_on in nbr[r]:
        v = poav(h_on); bonds = D[i == h_on] / np.linalg.norm(D[i == h_on], axis=1)[:, None]
        w1 = np.cross(v, [1.0, 0, 0]); w1 /= np.linalg.norm(w1); w2 = np.cross(v, w1)
        dirs = []
        for tilt in range(0, 36, 5):
            for phi in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                u = np.cos(np.radians(tilt)) * v + np.sin(np.radians(tilt)) * (np.cos(phi) * w1 + np.sin(phi) * w2)
                if np.degrees(np.arccos(np.clip(bonds @ u, -1, 1))).min() >= 90:
                    dirs.append(u)
        if not dirs:
            refused.append(("amine", [r, h_on], "no direction")); continue
        hpos = g.positions[h_on] + 1.10 * np.array(dirs)                 # candidate H on h_on
        mask = np.ones(nN + 3, bool); mask[h_on] = False
        d_h = dist(hpos, g.positions[mask]).min(axis=1)                  # H to everything else
        best = None
        for rot in np.linspace(0, np.pi, 12, endpoint=False):
            nh = []
            for k in (nN + 1, nN + 2):
                xv = g.positions[k] - g.positions[nN]; c, s_ = np.cos(rot), np.sin(rot)
                nh.append(g.positions[nN] + xv * c + np.cross(axis, xv) * s_ + axis * (axis @ xv) * (1 - c))
            nh = np.array(nh)
            hh = dist(nh, g.positions[others]).min()                     # NH2 H to the host
            d_pair = dist(hpos, nh).min(axis=1)                          # C-H to NH2 H
            d_n = dist(hpos, g.positions[[nN]])[:, 0]
            score = np.minimum(np.minimum(d_h, d_pair), hh)
            score = np.minimum(score, d_n)
            k = int(np.argmax(score))
            if best is None or score[k] > best[0]:
                best = (float(score[k]), rot, hpos[k], nh)
        if best[0] < 1.9:
            refused.append(("amine", [r, h_on], f"clearance {round(best[0], 2)}")); continue
        t = g.copy(); t.positions[nN + 1:nN + 3] = best[3]
        t = t + Atoms("H", positions=[best[2]], cell=g.cell, pbc=g.pbc)
        t.info = {"anchor": r, "h_on": int(h_on)}
        write(out / "amine" / f"a{r:03d}_h{h_on:03d}.extxyz", t)
json.dump(refused, open(out / "refused.json", "w"), indent=1)
for d in ("graphitic", "pyridinic", "pyrrolic", "amine"):
    print(d, len(list((out / d).glob("*.extxyz"))))
print("refused", len(refused))

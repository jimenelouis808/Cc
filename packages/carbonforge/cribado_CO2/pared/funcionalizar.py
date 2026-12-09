"""Wall chemistry for the two GCMC finalists: one group per cell, one candidate per site class.

    python funcionalizar.py [--base DIR]

``--base`` is a folder with relaxed bare walls (``C168_limpia.extxyz``,
``GoldbergP_limpia.extxyz``, same atom order), normally tbkit's
``estudios/pared_co2/relajadas``. The candidates are then built on those geometries, with the
site classes still taken from the symmetric catalogue geometry (a relaxation keeps the
symmetry only to its tolerance, and 0.1 deg bins could split an orbit).

Frameworks:

* **C168** (``goldberg-diamond_m1n1``). It is face-centred cubic: the 672-atom cubic cell is
  four copies of a 168-atom primitive cell (checked: translations by (1/2, 1/2, 0) map the
  structure onto itself to 0.000 A). The primitive cell is what is decorated.
* **Goldberg P GC(2,0)** (``goldberg-primitive_m2n0``). It is body-centred, but its 192-atom
  cubic cell is used as it is: one group per 192 carbons is the same coverage as one per 168.

**Site classes.** Every carbon is classified by the sizes of its three faces and by its
pyramidalization (to 0.1 deg), which together separate the symmetry orbits: seven of 24 atoms
in C168 (all 6-6-7), three in Goldberg P (48 + 48 atoms 6-6-6, 96 atoms 6-6-8). The face of the
angle j-i-k is the shortest ring through j-i-k, found by a breadth-first search that carries
the lattice offsets, so a loop that wraps round the cell is never mistaken for a ring. Two
numbers describe each class:

* the **combinatorial curvature** of the vertex, kappa = 1 - d/2 + sum_f 1/n_f for degree d
  (Higuchi, J. Graph Theory 38, 220, 2001): zero for three hexagons, negative next to a
  heptagon or octagon. It is the discrete Gaussian curvature of the net, and its sum over a
  cell is the cell's Euler characteristic (Gauss-Bonnet).
* the **pyramidalization angle** theta_p = theta_sigma-pi - 90 deg of the POAV1 analysis
  (Haddon, Acc. Chem. Res. 21, 243, 1988): the pi-orbital axis is the vector at equal angles
  to the three sigma bonds, the normal of the plane through the tips of the three bond unit
  vectors. theta_p measures local strain.

**Candidates.** For each chemistry and each class, one structure, on the class's most
pyramidalized carbon (or, for the epoxide, the bond class's most pyramidalized bond, a bond
being classed by its two faces). Which site a group actually takes is decided afterwards by
the relaxed tbkit energies, comparing candidates of the same composition; the choice of the
most pyramidalized member is only a representative, not a claim about reactivity.

* ``OH``, ``COOH``: attached along the POAV axis, on the side away from the neighbours.
* ``epoxi``: O bridging the bond, along the mean of its two atoms' POAV axes (taken on the
  same side of the surface).
* ``B``: graphitic boron, substituting the carbon.
* ``Npir``: the carbon removed and its three neighbours turned into pyridinic N (the
  "pyridinic N3" vacancy of ``make_pyridinic_n``).

If a group lands within 2.0 A of an atom other than its anchor it is tried on the other side;
if both fail, the candidate is dropped and reported. Writes ``estructuras/*.extxyz`` (each
with its class, anchor, kappa and theta_p in ``info``) and ``sitios.json``.
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read, write
from ase.neighborlist import neighbor_list

from carbonforge.functionalization.attach import attach_bridging_group, attach_group
from carbonforge.functionalization.sites import AttachmentSite

# --- Rutas, distancia de enlace y distancia mínima del grupo a otros átomos -------------
HERE = Path(__file__).resolve().parent
CATALOGUE = HERE.parents[3] / "catalogo" / "xyz"
OUT = HERE / "estructuras"
BOND = 1.8
CLEARANCE = 2.0


# --- Celda primitiva fcc (1/4 de la cúbica), quitando átomos repetidos -----------------
def fcc_primitive(atoms: Atoms) -> Atoms:
    """The 1/4-volume primitive cell of an fcc structure given in its cubic cell."""
    a = np.diag(atoms.cell)[0]
    cell = 0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], float)
    frac = np.linalg.solve(cell.T, atoms.positions.T).T % 1.0
    keep: list[np.ndarray] = []
    for f in frac:
        if not keep:
            keep.append(f)
            continue
        d = np.array(keep) - f
        d -= np.round(d)
        if np.min(np.linalg.norm(d @ cell, axis=1)) > 0.3:
            keep.append(f)
    prim = Atoms("C" * len(keep), scaled_positions=np.array(keep), cell=cell, pbc=True)
    if len(prim) * 4 != len(atoms):
        raise ValueError(f"primitive cell has {len(prim)} atoms, expected {len(atoms) // 4}")
    return prim


# --- Topología: vecinos con su vector y su desplazamiento de red --------------------------
def bonds(atoms: Atoms):
    """Neighbour lists with bond vectors and lattice offsets."""
    i, j, d, s = neighbor_list("ijDS", atoms, BOND)
    nbr: dict[int, list[tuple[int, np.ndarray, np.ndarray]]] = {k: [] for k in range(len(atoms))}
    for a, b, v, off in zip(i, j, d, s):
        nbr[a].append((b, v, off))
    return nbr


# Tamaño del anillo más pequeño que pasa por j-i-k (búsqueda en anchura que lleva la cuenta
# de en qué celda está cada átomo, para no confundir un lazo que cruza la celda con un anillo).
def face(nbr, i: int, j: tuple, k: tuple, limit: int = 8) -> int:
    """Size of the shortest ring through j-i-k (j, k given as (index, offset))."""
    start, goal = (j[0], tuple(j[1])), (k[0], tuple(k[1]))
    seen = {start: 0, (i, (0, 0, 0)): -1}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        depth = seen[node]
        if depth + 2 >= limit:
            continue
        a, off = node
        for b, _v, s in nbr[a]:
            nxt = (b, tuple(np.add(off, s)))
            if nxt in seen:
                continue
            if nxt == goal:
                return depth + 3
            seen[nxt] = depth + 1
            queue.append(nxt)
    return 0


# Eje π (POAV1) y ángulo de piramidalización de un C a partir de sus tres enlaces.
def poav(vectors: np.ndarray) -> tuple[np.ndarray, float]:
    """POAV1 axis (pointing away from the neighbours) and pyramidalization angle (deg)."""
    u = vectors / np.linalg.norm(vectors, axis=1)[:, None]
    n = np.cross(u[0], u[1]) + np.cross(u[1], u[2]) + np.cross(u[2], u[0])
    n /= np.linalg.norm(n)
    if n @ u.sum(axis=0) > 0:
        n = -n
    theta_sp = np.degrees(np.arccos(np.clip((u @ n).mean(), -1, 1)))
    return n, float(theta_sp - 90.0)


# --- Clase de cada C: tamaños de sus tres caras, curvatura combinatoria y piramidalización
def classify(atoms: Atoms) -> list[dict]:
    """Per carbon: neighbours, faces, curvature, POAV axis and theta_p."""
    nbr = bonds(atoms)
    out = []
    for i in range(len(atoms)):
        if len(nbr[i]) != 3:
            raise ValueError(f"atom {i} has {len(nbr[i])} neighbours: not a trivalent net")
        pairs = [(0, 1), (1, 2), (0, 2)]
        faces = []
        for p, q in pairs:
            jj, kk = nbr[i][p], nbr[i][q]
            faces.append(face(nbr, i, (jj[0], jj[2]), (kk[0], kk[2])))
        axis, theta = poav(np.array([v for _b, v, _s in nbr[i]]))
        out.append({"i": i, "env": "", "neighbours": [b for b, _v, _s in nbr[i]],
                    "faces": faces, "rings": "-".join(map(str, sorted(faces))),
                    "kappa": -0.5 + sum(1.0 / f for f in faces),
                    "theta_p": theta, "axis": axis,
                    "pair_faces": {nbr[i][p][0] * 0 + p * 10 + q: f for (p, q), f
                                   in zip(pairs, faces)}, "nbr": nbr[i]})
    # Symmetry orbits: same rings and same theta_p to 0.1 deg. In C168 they are the seven
    # inequivalent sites of Vanderbilt and Tersoff, 24 atoms each.
    for s in out:
        s["env"] = f"{s['rings']}_p{s['theta_p']:.1f}"
    return out


# Las dos caras que comparten un enlace (para clasificar enlaces del epóxido).
def bond_faces(site: dict, n: int) -> tuple[int, int]:
    """The two faces that share the bond from ``site`` to its neighbour number ``n``."""
    pairs = [(0, 1), (1, 2), (0, 2)]
    return tuple(sorted(f for (p, q), f in zip(pairs, site["faces"]) if n in (p, q)))


# ¿El grupo nuevo queda a ≥ CLEARANCE de todo salvo de su ancla?
def clear(atoms: Atoms, added: int, anchors: list[int]) -> bool:
    """No atom of the new group closer than CLEARANCE to any atom but its anchors."""
    new = range(len(atoms) - added, len(atoms))
    old = [k for k in range(len(atoms) - added) if k not in anchors]
    d = atoms.get_distances
    return all(np.min(d(n, old, mic=True)) >= CLEARANCE for n in new)


# --- Pone un grupo: B sustituye, Npir quita el C y hace N a sus vecinos; OH, COOH y epóxido
# se colocan a lo largo del eje π, primero por un lado y, si chocan, por el otro ----------
def decorate(atoms: Atoms, chem: str, site: dict, sites: list[dict]) -> Atoms | None:
    i = site["i"]
    if chem == "B":
        out = atoms.copy()
        out[i].symbol = "B"
        return out
    if chem == "Npir":
        out = atoms.copy()
        for b in site["neighbours"]:
            out[b].symbol = "N"
        del out[i]
        return out
    for sign in (1.0, -1.0):
        if chem == "epoxi":
            j = site["epoxi_partner"]
            vec = site["epoxi_vector"]
            mid = atoms.positions[i] + 0.5 * vec
            # POAV axes point away from each atom's neighbours, which on a saddle flips
            # from one atom to the next: bring the partner's to the same side first.
            other = sites[j]["axis"]
            normal = sign * (site["axis"] + np.sign(site["axis"] @ other) * other)
            normal /= np.linalg.norm(normal)
            out = attach_bridging_group(atoms, (i, j, mid, normal), "epoxy")
            n_add, anchors = 1, [i, j]
        else:
            s = AttachmentSite(index=i, kind="basal", origin=atoms.positions[i].copy(),
                               direction=sign * site["axis"], coordination=3)
            out = attach_group(atoms, s, chem)
            n_add, anchors = len(out) - len(atoms), [i]
        out.wrap()
        if clear(out, n_add, anchors):
            return out
    return None


def candidates(name: str, atoms: Atoms, reference: Atoms | None = None) -> list[dict]:
    # Clases tomadas de la geometría simétrica de referencia si se da (la relajada podría
    # separar una órbita por diferencias de 0.1°).
    sites = classify(atoms)
    if reference is not None:
        for s, r in zip(sites, classify(reference)):
            s["env"] = r["env"]
    # Un candidato por química y clase de átomo, en el átomo más piramidalizado de la clase.
    report = []
    envs = sorted({s["env"] for s in sites})
    for env in envs:
        members = [s for s in sites if s["env"] == env]
        best = max(members, key=lambda s: abs(s["theta_p"]))
        for chem in ("OH", "COOH", "B", "Npir"):
            report.append((chem, env, best))
    # Epoxide: bond classes by their two faces.
    by_bond: dict[tuple, tuple[float, dict, int]] = {}
    for s in sites:
        for n, (b, v, _off) in enumerate(s["nbr"]):
            if b < s["i"]:
                continue
            key = bond_faces(s, n) + tuple(sorted((s["env"].split("_")[1],
                                                   sites[b]["env"].split("_")[1])))
            score = abs(s["theta_p"]) + abs(sites[b]["theta_p"])
            if key not in by_bond or score > by_bond[key][0]:
                by_bond[key] = (score, s, n)
    for key, (_score, s, n) in sorted(by_bond.items()):
        s = dict(s)
        s["epoxi_partner"] = s["nbr"][n][0]
        s["epoxi_vector"] = s["nbr"][n][1]
        report.append(("epoxi", "enlace " + "-".join(map(str, key[:2])) + "_"
                       + "_".join(key[2:]), s))
    # Construye cada candidato y lo escribe (o anota por qué se descartó).
    rows = []
    for chem, env, site in report:
        out = decorate(atoms, chem, site, sites)
        tag = env.replace("enlace ", "e").replace("-", "").replace(".", "")
        row = {"marco": name, "quimica": chem, "clase": env, "ancla": int(site["i"]),
               "kappa": round(site["kappa"], 5), "theta_p": round(site["theta_p"], 2),
               "archivo": None}
        if out is None:
            row["descartado"] = "el grupo choca con la pared por los dos lados"
        else:
            fname = f"{name}_{chem}_{tag}.extxyz"
            out.info.update({k: v for k, v in row.items() if k != "archivo"})
            out.info.pop("functionalization", None)
            write(OUT / fname, out)
            row["archivo"] = fname
        rows.append(row)
    return rows, sites


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", type=Path)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    # Las dos paredes: C168 (celda primitiva) y Goldberg P GC(2,0) (celda cúbica).
    frames = {"C168": fcc_primitive(read(CATALOGUE / "goldberg-diamond_m1n1.xyz")),
              "GoldbergP": read(CATALOGUE / "goldberg-primitive_m2n0.xyz")}
    table = {}
    for name, atoms in frames.items():
        atoms.pbc = True
        write(OUT / f"{name}_limpia.extxyz", atoms)
        if args.base:
            relaxed = read(args.base / f"{name}_limpia.extxyz")
            relaxed.pbc = True
            rows, sites = candidates(name, relaxed, reference=atoms)
        else:
            rows, sites = candidates(name, atoms)
        # Resumen por clase y comprobación de Gauss-Bonnet (suma de curvaturas de la celda).
        envs = {}
        for s in sites:
            e = envs.setdefault(s["env"], {"n": 0, "kappa": s["kappa"], "theta_p": []})
            e["n"] += 1
            e["theta_p"].append(s["theta_p"])
        summary = {k: {"atomos": v["n"], "kappa": round(v["kappa"], 5),
                       "theta_p_min": round(min(v["theta_p"]), 2),
                       "theta_p_max": round(max(v["theta_p"]), 2)} for k, v in envs.items()}
        gb = sum(s["kappa"] for s in sites)
        table[name] = {"atomos": len(atoms), "clases": summary,
                       "suma_kappa": round(gb, 6), "candidatos": rows}
        print(name, len(atoms), "átomos; Σκ =", round(gb, 4))
        for k, v in summary.items():
            print("  ", k, v)
        for r in rows:
            print("    ", r["quimica"], r["clase"], r["ancla"], r.get("archivo") or r["descartado"])
    (HERE / "sitios.json").write_text(json.dumps(table, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

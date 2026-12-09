"""Henry screening of the catalogue's 3D-periodic superstructures for CO2/N2 separation.

    python henry_catalogo.py [--samples 500000] [--workers 4] [--temperature 298]
                             [--cutoff 14] [--only NAME ...] [--validate]

For every 3D-periodic structure in ``catalogo/xyz`` of the workspace (files only: this
package imports nothing from nanocarbon_lab), Widom insertion of rigid CO2 (EPM2) and N2
(Murthy) with Jiang and Sandler's two framework potentials, "steele" (graphite) and
"ab_initio" (fitted to MP2 on C168 fragments; whether it transfers to other curvatures is
NOT established, so Steele is the screening's main column). Zero coverage: the walls are
neutral, so only the LJ wall term enters.

What is reported per structure and potential: K_H (mol/kg/kPa), q_st at zero coverage
(kJ/mol), the Henry selectivity S0 = K_H(CO2)/K_H(N2) (the mixture's selectivity in the
limit of zero loading), the density, the largest included and free sphere diameters, and
the share of the Boltzmann weight that sat in BLOCKED pockets and was removed.

Method, and why each piece:

* **Vectorised direct sum, not a grid.** A 0.15 A grid of a 90 A cell has 2e8 points.
  The wall energy of each site is summed over the framework and its periodic images out to
  ``--cutoff`` (21.8 A, Jiang and Sandler's) with the analytic LJ tail of a uniform
  framework beyond it (``lj_tail``). ``--validate`` reruns Vanderbilt and Tersoff's C168
  at 300 K: at 21.8 A it gives what ``validacion_CO2/henry_jiang.py`` gives (CO2 Steele
  0.612 against 0.604 mol/kg/kPa, N2 0.0388 against 0.039); at 14 A K_H drops 5-7 % and
  S0 does not move.
* **Overlaps are dropped before the sum.** A molecule with a site nearer than 2.2 A to a
  carbon has a wall energy above ~10^4 K (weight < e^-30) and is counted with weight 0.
* **Blocked pockets are removed.** Widom counts every cavity, also one a molecule cannot
  reach from outside. A free-distance grid (``--grid`` A) is thresholded at
  ``--access`` A from the nearest carbon, its components are labelled, and only those that
  cross the periodic cell (percolate) are accessible; points of the grid nearer the wall
  take the label of the nearest open point. Insertions in other components get weight 0,
  and the weight they would have had is reported (``bloqueado``).
* **Error** is the spread of five blocks of the samples (standard error of the mean).

Rows go to ``henry_catalogo.jsonl`` beside this script as each structure finishes; a rerun
skips what is there.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from ase.io import read
from scipy import ndimage
from scipy.spatial import cKDTree

from carbonforge.adsorption.co2 import jiang_sandler
from carbonforge.adsorption.grid import lj_tail

# --- Rutas, potenciales, constantes físicas y ajustes del muestreo ----------------------
HERE = Path(__file__).resolve().parent
CATALOGUE = HERE.parents[2] / "catalogo" / "xyz"
C168 = HERE.parent / "validacion_CO2" / "c168_vanderbilt_tersoff.extxyz"
RESULTS = HERE / "henry_catalogo.jsonl"
POTENTIALS = ("steele", "ab_initio")
BOLTZMANN = 1.380649e-23
AVOGADRO = 6.02214076e23
GAS_R = 8.314462618e-3            # kJ/mol/K
OVERLAP = 2.2                     # A: any site this near a carbon -> weight 0
BLOCKS = 5
PAIR_BUDGET = 1.5e7               # site-carbon pairs per chunk


# --- Celda ortorrómbica y todas las imágenes periódicas de los C hasta el corte ---------
def _images(atoms, cutoff: float):
    cell = np.diag(np.asarray(atoms.cell, dtype=float)).copy()
    if not np.allclose(np.asarray(atoms.cell) - np.diag(cell), 0.0):
        raise ValueError("orthorhombic cells only")
    reps = np.ceil(cutoff / cell).astype(int)
    base = np.asarray(atoms.get_positions(), float) % cell
    shifts = np.array([[i, j, k] for i in range(-reps[0], reps[0] + 1)
                       for j in range(-reps[1], reps[1] + 1)
                       for k in range(-reps[2], reps[2] + 1)]) * cell
    return cell, base, (base[None] + shifts[:, None]).reshape(-1, 3)


def accessibility(base: np.ndarray, cell: np.ndarray, access: float, spacing: float):
    """``(label grid, set of percolating labels, LCD, PLD)``. Diameters are of the largest
    included and free spheres measured to carbon CENTRES minus 1.7 A (carbon vdW radius)."""
    # Rejilla de la celda y distancia de cada punto al C más cercano.
    tree = cKDTree(base, boxsize=cell)
    counts = np.maximum(2, np.ceil(cell / spacing).astype(int))
    axes = [np.linspace(0.0, c, n, endpoint=False) for c, n in zip(cell, counts)]
    mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    dist = tree.query(mesh, k=1)[0].reshape(counts)
    # Puntos abiertos (a ≥ access Å de un C), agrupados en regiones; solo cuentan las que
    # cruzan la celda (un gas puede llegar a ellas desde fuera).
    labels, percolating = _percolating_labels(dist >= access)
    # Grid points nearer the wall than ``access`` take the nearest open point's label.
    if labels.max() > 0:
        idx = ndimage.distance_transform_edt(labels == 0, return_distances=False,
                                             return_indices=True)
        labels = labels[tuple(idx)]
    # LCD: esfera más grande que cabe. PLD: la más grande que atraviesa la celda, buscada
    # por bisección sobre el umbral de distancia.
    lcd = 2.0 * (float(dist.max()) - 1.7)
    low, high = 0.0, float(dist.max())
    for _ in range(18):
        trial = 0.5 * (low + high)
        if _percolating_labels(dist >= trial)[1]:
            low = trial
        else:
            high = trial
    pld = 2.0 * (low - 1.7)
    return labels, percolating, lcd, pld


def _percolating_labels(mask: np.ndarray):
    """Label ``mask`` and return the labels of components that wrap the periodic cell
    (reach themselves in another image), via union-find over face contacts."""
    labels, count = ndimage.label(mask)
    if count == 0:
        return labels, set()
    parent = list(range(count + 1))
    offset = [np.zeros(3, int) for _ in range(count + 1)]
    looped: set[int] = set()

    def find(n):
        shift = np.zeros(3, int)
        while parent[n] != n:
            shift = shift + offset[n]
            n = parent[n]
        return n, shift

    for axis in range(3):
        last = np.take(labels, -1, axis=axis).ravel()
        first = np.take(labels, 0, axis=axis).ravel()
        touch = (last > 0) & (first > 0)
        pairs = set(zip(last[touch].tolist(), first[touch].tolist()))
        step = np.zeros(3, int)
        step[axis] = 1
        for a, b in pairs:
            ra, sa = find(a)
            rb, sb = find(b)
            through = sa + step - sb
            if ra == rb:
                if np.any(through != 0):
                    looped.add(ra)
                continue
            parent[rb] = ra
            offset[rb] = through
            if rb in looped:
                looped.add(ra)
    roots = {lab: find(lab)[0] for lab in range(1, count + 1)}
    return labels, {lab for lab, r in roots.items() if r in looped}


# Orientaciones al azar uniformes (cuaterniones normalizados → matrices de rotación).
def _rotations(rng, m: int) -> np.ndarray:
    q = rng.normal(size=(m, 4))
    w, x, y, z = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], axis=1)


def widom(atoms, name: str, temperature: float, samples: int, seed: int, cutoff: float,
          access_grid) -> dict:
    """Wall energies of ``samples`` random insertions of ``name`` with both potentials;
    returns per potential K_H, q_st, their errors and the blocked share."""
    # --- Preparación: imágenes de los C, parámetros LJ de cada sitio de la molécula y la
    # corrección de cola más allá del corte para cada potencial ---------------------------
    cell, base, images = _images(atoms, cutoff)
    tree = cKDTree(images)
    density = len(atoms) / float(np.prod(cell))
    species = {p: jiang_sandler(name, p) for p in POTENTIALS}
    frame = species["steele"].frame()
    sites = [s for s in range(3) if species["steele"].wall_sigma[s] > 0.0]
    params = {p: (np.array(species[p].wall_sigma), np.array(species[p].wall_epsilon))
              for p in POTENTIALS}
    tails = {p: sum(lj_tail(density, params[p][0][s], params[p][1][s], cutoff)
                    for s in sites) for p in POTENTIALS}
    labels, percolating, *_ = access_grid
    shape = np.array(labels.shape)
    rng = np.random.default_rng(seed)
    energy = {p: np.full(samples, np.inf) for p in POTENTIALS}
    blocked = np.zeros(samples, bool)
    pairs_per_site = density * 4.0 / 3.0 * np.pi * cutoff ** 3
    chunk = int(max(2000, PAIR_BUDGET / (pairs_per_site * len(sites))))
    # --- Inserciones por tandas: centro y orientación al azar, descarte de solapamientos,
    # marca de bolsillos bloqueados y energía LJ con la pared (suma sobre pares < corte) ---
    for start in range(0, samples, chunk):
        m = min(chunk, samples - start)
        centres = rng.random((m, 3)) * cell
        rot = _rotations(rng, m)
        pos = centres[:, None, :] + np.einsum("mij,sj->msi", rot, frame)
        pos = pos[:, sites, :]                                  # (m, ns, 3)
        near = tree.query(pos.reshape(-1, 3), k=1)[0].reshape(m, len(sites)).min(1)
        cell_index = np.minimum((centres / cell * shape).astype(int), shape - 1)
        lab = labels[tuple(cell_index.T)]
        blk = ~np.isin(lab, list(percolating))
        blocked[start:start + m] = blk
        keep = np.flatnonzero(near >= OVERLAP)
        if keep.size == 0:
            continue
        pts = pos[keep].reshape(-1, 3)
        site_of = np.tile(np.arange(len(sites)), keep.size)
        mol_of = np.repeat(keep, len(sites))
        d = cKDTree(pts).sparse_distance_matrix(tree, cutoff, output_type="coo_matrix")
        r6 = d.data ** -6
        for p in POTENTIALS:
            sig = params[p][0][sites][site_of[d.row]]
            eps = params[p][1][sites][site_of[d.row]]
            s6 = sig ** 6 * r6
            u = np.bincount(mol_of[d.row], weights=4.0 * eps * (s6 * s6 - s6),
                            minlength=m)
            energy[p][start + keep] = u[keep] + tails[p]
    # --- De energías a K_H (media de exp(−U/kT)) y q_st (−<U> pesada + kT), con su error por
    # bloques; el peso en bolsillos bloqueados se quita y se informa aparte ------------------
    out = {}
    volume = float(np.prod(cell))
    mass_kg = float(np.sum(atoms.get_masses())) * 1e-3 / AVOGADRO
    # molecules/Pa -> mol/kg/kPa
    factor = volume * 1e-30 / (BOLTZMANN * temperature) / AVOGADRO / mass_kg * 1000.0
    for p in POTENTIALS:
        u = np.minimum(energy[p], 5e4)
        w = np.exp(-u / temperature)
        open_w = np.where(blocked, 0.0, w)
        k_blocks = [factor * b.mean() for b in np.array_split(open_w, BLOCKS)]
        q_blocks = [(-np.sum(bw * bu) / np.sum(bw) + temperature) * GAS_R
                    for bw, bu in zip(np.array_split(open_w, BLOCKS),
                                      np.array_split(u, BLOCKS)) if np.sum(bw) > 0]
        total = float(np.sum(w))
        out[p] = {"K_H": factor * float(open_w.mean()),
                  "K_H_err": float(np.std(k_blocks, ddof=1) / np.sqrt(BLOCKS)),
                  "q_st": (-float(np.sum(open_w * u)) / float(np.sum(open_w)) + temperature)
                  * GAS_R if np.sum(open_w) > 0 else float("nan"),
                  "q_st_err": float(np.std(q_blocks, ddof=1) / np.sqrt(len(q_blocks)))
                  if len(q_blocks) > 1 else float("nan"),
                  "bloqueado": float(np.sum(w[blocked]) / total) if total > 0 else 0.0,
                  "K_H_con_bloqueados": factor * float(w.mean())}
    return out


# --- Una estructura: geometría de poros, Widom de CO2 y N2 y selectividad S0 -------------
def screen(args) -> dict:
    path, temperature, samples, seed, cutoff, access, spacing = args
    t0 = time.time()
    atoms = read(path)
    cell, base, _ = _images(atoms, 0.0)
    grid = accessibility(base, cell, access, spacing)
    row = {"estructura": Path(path).stem, "atomos": len(atoms),
           "densidad_g_cm3": float(np.sum(atoms.get_masses()) / 0.60221408 / np.prod(cell)),
           "LCD_A": grid[2], "PLD_A": grid[3], "T_K": temperature, "muestras": samples,
           "corte_A": cutoff, "acceso_A": access}
    for name in ("CO2", "N2"):
        row[name] = widom(atoms, name, temperature, samples, seed, cutoff, grid)
    for p in POTENTIALS:
        k_c, k_n = row["CO2"][p]["K_H"], row["N2"][p]["K_H"]
        row[f"S0_{p}"] = k_c / k_n if k_n > 0 else float("nan")
    row["segundos"] = round(time.time() - t0, 1)
    return row


# Estructuras del catálogo: solo las periódicas en 3D con celda ortorrómbica.
def catalogue() -> list[Path]:
    """Every 3D-periodic orthorhombic structure in the catalogue."""
    out = []
    for path in sorted(CATALOGUE.glob("*.xyz")):
        atoms = read(path)
        c = np.asarray(atoms.cell)
        if atoms.pbc.all() and np.allclose(c - np.diag(np.diag(c)), 0.0):
            out.append(path)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=int, default=500_000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=298.0)
    parser.add_argument("--cutoff", type=float, default=21.8)
    parser.add_argument("--access", type=float, default=3.0,
                        help="A from the nearest carbon centre for an open grid point")
    parser.add_argument("--grid", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--validate", action="store_true",
                        help="C168 (Vanderbilt-Tersoff) at 300 K, cutoffs 12/14/21.8")
    args = parser.parse_args()
    # --validate: C168 con tres cortes, para comparar con validacion_CO2/henry_jiang.py.
    if args.validate:
        jobs = [(C168, 300.0, args.samples, args.seed, c, args.access, args.grid)
                for c in (12.0, 14.0, 21.8)]
        with ProcessPoolExecutor(args.workers) as pool:
            for row in pool.map(screen, jobs):
                print(json.dumps({k: row[k] for k in ("corte_A", "CO2", "N2",
                                                       "S0_steele", "S0_ab_initio",
                                                       "LCD_A", "PLD_A", "segundos")}))
        return
    # Cribado: salta las ya hechas, empieza por las más grandes, una fila por estructura en
    # henry_catalogo.jsonl en cuanto termina.
    done = set()
    if RESULTS.exists():
        done = {json.loads(line)["estructura"] for line in RESULTS.read_text().splitlines()}
    paths = [p for p in catalogue() if p.stem not in done
             and (not args.only or p.stem in args.only)]
    paths.sort(key=lambda p: -p.stat().st_size)        # big ones first
    jobs = [(p, args.temperature, args.samples, args.seed, args.cutoff, args.access,
             args.grid) for p in paths]
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(screen, jobs):
            with RESULTS.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            s, a = row["CO2"]["steele"], row["N2"]["steele"]
            print(f"{row['estructura']:48s} CO2 {s['K_H']:.3g} ({s['q_st']:.1f}) "
                  f"N2 {a['K_H']:.3g} ({a['q_st']:.1f}) S0 {row['S0_steele']:.1f} "
                  f"PLD {row['PLD_A']:.1f} {row['segundos']}s", flush=True)


if __name__ == "__main__":
    main()

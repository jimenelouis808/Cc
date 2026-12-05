"""Requests to check the Steele CO2-wall potential against periodic PBE-D3 (GPAW, Legion).

    python steele_dft.py [--base DIR] [--sitios 2]

The GCMC's wall is Jiang and Sandler's Steele cross parameters: a flat-graphite LJ, with no
electrostatics on a bare wall. Curvature can matter in two ways that potential cannot see: it
changes the dispersion per atom, and it polarizes the pi cloud, so a bare curved wall has an
electrostatic potential that a CO2 quadrupole feels. Periodic DFT with a dispersion correction
sees both, with no fragment edges and no basis-set superposition error (plane waves).

For each wall (the tbkit-relaxed C168 primitive cell and Goldberg P GC(2,0) cubic cell):

1. U(r) = min over 300 orientations of the Steele wall energy of a rigid EPM2 CO2 (the GCMC's
   own grids, 21.8 A plus the LJ tail), on a 0.3 A grid; its local minima, deepest first,
   at least 4 A and 1 kJ/mol apart (not symmetry images of each other): ``--sitios`` of
   them, each with its best orientation.
2. Each site three times, moved along the direction from its nearest carbon by -0.3, 0 and
   +0.3 A, so the comparison is a short distance profile and not one point.
3. A ``nanocarbon-dft/1`` folder per structure (wall + CO2), plus the wall alone and the CO2
   alone in the same cell: E_int = E(wall+CO2) - E(wall) - E(CO2), and its D3 part apart.

GPAW: PBE, plane waves at 500 eV, Gamma point, D3(BJ) (``vdw_corr: dft-d3bj``), Fermi-Dirac
0.05 eV. The CO2 is EPM2's rigid linear molecule (C=O 1.161 A) in every folder, the reference
included, so its strain is the same everywhere. ``steele.json`` holds the Steele energy of
every configuration, for the comparison when the results come back.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read, write
from scipy import ndimage

from carbonforge.adsorption.co2 import jiang_sandler, wall_grids_for
from carbonforge.exchange.prepare import prepare

# --- Rutas y ajustes del DFT (PBE + D3(BJ), ondas planas 500 eV, solo Γ) ----------------
HERE = Path(__file__).resolve().parent
OUT = HERE / "dft_steele"
GAS_R = 8.314462618e-3
SETTINGS = {"xc": "PBE", "modo": "pw", "ecut_ev": 500, "kpts": [1, 1, 1], "gamma": True,
            "ensanchamiento_ev": 0.05, "espin": False, "carga": 0, "vdw_corr": "dft-d3bj"}
OFFSETS = (-0.3, 0.0, 0.3)


# Orientaciones del eje del CO2 repartidas en media esfera (espiral áurea).
def hemisphere(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    z = 1.0 - i / n
    phi = np.pi * (3.0 - np.sqrt(5.0)) * i
    r = np.sqrt(1.0 - z ** 2)
    return np.c_[r * np.cos(phi), r * np.sin(phi), z]


# CO2 rígido (C=O 1.161 Å, EPM2) centrado en «centre» a lo largo de «axis».
def co2(centre, axis) -> Atoms:
    half = 1.161
    return Atoms("OCO", positions=[centre - half * axis, centre, centre + half * axis])


def steele(grids, along, centre, axis) -> float:
    """Steele wall energy (K) of a CO2 at ``centre`` along ``axis``."""
    pos = centre[None, :] + along[:, None] * axis[None, :]
    return float(sum(g.energy(pos[s][None])[0] for (_k, s), g in grids.items()))


# La pared en una celda ortorrómbica (las rejillas de energía lo necesitan).
def orthorhombic(wall: Atoms) -> Atoms:
    """The wall in an orthorhombic cell: the grids need one. C168's fcc primitive cell
    (rows a/2 (0,1,1), (1,0,1), (1,1,0)) goes back to its cubic cell."""
    cell = wall.cell[:]
    if np.allclose(cell - np.diag(np.diag(cell)), 0.0):
        return wall
    from ase.build import make_supercell
    cubic = make_supercell(wall, [[-1, 1, 1], [1, -1, 1], [1, 1, -1]])
    cubic.set_cell(np.diag(np.round(np.diag(cubic.cell[:]), 10)), scale_atoms=False)
    if not np.allclose(cubic.cell[:] - np.diag(np.diag(cubic.cell[:])), 0.0, atol=1e-6):
        raise ValueError("the cell is not the fcc primitive of a cubic one")
    cubic.wrap()
    return cubic


# --- Sitios de adsorción: para cada punto de una rejilla, la energía Steele de la mejor
# orientación; mínimos locales, del más profundo al menos, distintos entre sí -------------
def sites(wall: Atoms, count: int, spacing: float = 0.3):
    wall = orthorhombic(wall)
    sp = jiang_sandler("CO2", "steele")
    grids = wall_grids_for(wall, (sp,), 21.8)
    along = sp.frame()[:, 2]
    cell = wall.cell[:]
    # Fractional grid, so a triclinic (fcc primitive) cell works too.
    counts = np.maximum(2, np.ceil(wall.cell.lengths() / spacing).astype(int))
    axes = [np.arange(n) / n for n in counts]
    frac = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    centres = frac @ cell
    dirs = hemisphere(300)
    best_u = np.full(len(centres), np.inf)
    best_d = np.zeros(len(centres), int)
    for a in range(0, len(centres), 20_000):
        c = centres[a:a + 20_000]
        u = np.zeros((len(c), len(dirs)))
        for (_k, s), g in grids.items():
            pos = c[:, None, :] + along[s] * dirs[None]
            u += g.energy(pos.reshape(-1, 3)).reshape(len(c), len(dirs))
        best_u[a:a + 20_000] = u.min(axis=1)
        best_d[a:a + 20_000] = u.argmin(axis=1)
    field = best_u.reshape(counts)
    local = field == ndimage.minimum_filter(field, size=5, mode="wrap")
    order = np.argsort(field[local])
    idx = np.argwhere(local)[order]
    chosen = []
    for ijk in idx:
        flat = np.ravel_multi_index(ijk, counts)
        r = centres[flat]
        # Distinct sites: 4 A apart AND 1 kJ/mol (120 K) apart in energy, or the second
        # pick is the first one's symmetry image.
        if all(np.linalg.norm(_mic(wall, r - c["centro"])) >= 4.0
               and abs(best_u[flat] - c["U_K"]) > 120.0 for c in chosen):
            chosen.append({"centro": r, "eje": dirs[best_d[flat]],
                           "U_K": float(best_u[flat])})
        if len(chosen) == count:
            break
    return chosen, grids, along


def _mic(wall: Atoms, v: np.ndarray) -> np.ndarray:
    f = np.linalg.solve(wall.cell[:].T, v)
    f -= np.round(f)
    return f @ wall.cell[:]


# Escribe una carpeta nanocarbon-dft/1 (estructura + solicitud) y la deja lista con run_dft.py.
def request(folder: Path, atoms: Atoms, name: str, why: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    atoms = atoms.copy()
    atoms.info = {"nombre": name}          # not the tbkit energy of the bare wall
    write(folder / "estructura.extxyz", atoms)
    (folder / "solicitud.json").write_text(json.dumps({
        "esquema": "nanocarbon-dft/1", "nombre": name,
        "origen": {"programa": "carbonforge", "fecha": time.strftime("%Y-%m-%d %H:%M"),
                   "motivo": why},
        "estructura": "estructura.extxyz", "codigo": "gpaw", "ajustes": SETTINGS,
        "tareas": [{"id": "sp", "tipo": "punto_simple"}],
        "recursos": {"mpi": 4, "hilos": 1, "memoria_gb": 16}}, indent=1, ensure_ascii=False),
        encoding="utf-8")
    prepare(folder)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", type=Path,
                        default=HERE.parents[2] / "tbkit" / "estudios" / "pared_co2" / "relajadas")
    parser.add_argument("--sitios", type=int, default=2)
    args = parser.parse_args()
    table = {}
    for frame in ("C168", "GoldbergP"):
        wall = read(args.base / f"{frame}_limpia.extxyz")
        wall.pbc = True
        wall.calc = None
        # Sitios de la pared, y las dos referencias: pared sola y CO2 solo en la misma celda.
        chosen, grids, along = sites(wall, args.sitios)
        why = "CO2 en la pared limpia: PBE-D3 periódico frente al Steele de Jiang y Sandler"
        request(OUT / f"{frame}_pared", wall, f"{frame}_pared", why)
        request(OUT / f"{frame}_co2", Atoms(cell=wall.cell, pbc=True) + co2(
            wall.cell[:].sum(axis=0) / 2, np.array([0.0, 0.0, 1.0])), f"{frame}_co2", why)
        # Cada sitio a tres distancias (−0.3, 0, +0.3 Å a lo largo de la normal al C más
        # cercano): una carpeta DFT por configuración y su energía Steele para comparar.
        rows = []
        for n, site in enumerate(chosen, 1):
            # Nearest carbon, in the orthorhombic cell (a rounded fractional vector is the
            # minimum image there, not in the skewed fcc primitive cell).
            ortho = orthorhombic(wall)
            d = np.array([_mic(ortho, site["centro"] - p) for p in ortho.positions])
            nearest = d[np.argmin(np.linalg.norm(d, axis=1))]
            normal = nearest / np.linalg.norm(nearest)
            for off in OFFSETS:
                centre = site["centro"] + off * normal
                u = steele(grids, along, centre, site["eje"])
                name = f"{frame}_sitio{n}_{off:+.1f}".replace("+", "p").replace("-", "m")
                complex_ = wall.copy() + co2(centre, site["eje"])
                request(OUT / name, complex_, name, why)
                rows.append({"carpeta": name, "sitio": n, "desplazamiento_A": off,
                             "distancia_C_mas_cercano_A": float(np.linalg.norm(nearest) + off),
                             "steele_kJ_mol": u * GAS_R})
                print(f"{name:24s} Steele {u * GAS_R:7.2f} kJ/mol  "
                      f"d(C) {np.linalg.norm(nearest) + off:.2f} A", flush=True)
        table[frame] = rows
    (OUT / "steele.json").write_text(json.dumps(table, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

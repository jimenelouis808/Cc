"""Free-energy barriers to diffusion of CO2 and N2 through the GCMC finalists.

    python barreras.py [--spacing 0.3] [--directions 300] [--only NAME ...]

The grand-canonical runs say how much a framework holds, not how fast the gas gets in. Two of
the finalists have a pore-limiting diameter of 3.3 A, the kinetic diameter of CO2, so the
question is real. This computes the free-energy barrier of the percolation path, the method of
Haldoupis, Nair and Sholl (J. Am. Chem. Soc. 132, 7528, 2010): tabulate the energy over the
cell, and find the lowest level E* at which the region below it percolates through the periodic
cell. The barrier is E* minus the lowest point of that percolating region.

The molecules are linear, so the landscape is the orientational free energy of the centre,

    A(r) = -kT ln < exp(-U(r, w)/kT) >_w

averaged over ``--directions`` axes spread evenly on a hemisphere (a linear molecule is the
same either way round). U is the wall energy of the GCMC: Jiang and Sandler's Steele cross
parameters, 21.8 A plus the LJ tail, from the same cubic-spline grids (``wall_grids_for``).
Neutral rigid walls, one molecule (zero loading), 298 K.

Convergence, measured on goldberg-primitive_m2n0 (CO2 / N2, kJ/mol): 30 directions give
9.71 / 5.43, 100 give 8.46 / 5.89, 300 give 8.32 / 5.99 and 1000 give 8.25 / 6.01. At the saddle
the molecule has to line up with the neck, a narrow cone of orientations that a sparse set
misses, so too few directions over-state the CO2 barrier. The grid spacing matters less: 0.3 and
0.15 A differ by 0.1 kJ/mol (30 directions). The defaults are 0.3 A and 300 directions.

A coarse grid can step over the saddle and report it a little high, never low: E* is an upper
bound that falls with ``--spacing``. The output, ``barreras.json``, has per structure and
species the barrier in kJ/mol and in kT, the minimum and the percolation level.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from ase.io import read

from carbonforge.adsorption.co2 import jiang_sandler, wall_grids_for
from henry_catalogo import _percolating_labels

# --- Rutas, temperatura y las seis estructuras finalistas del cribado --------------------
HERE = Path(__file__).resolve().parent
CATALOGUE = HERE.parents[2] / "catalogo" / "xyz"
C168 = HERE.parent / "validacion_CO2" / "c168_vanderbilt_tersoff.extxyz"
TEMPERATURE = 298.0
GAS_R = 8.314462618e-3
TOP = ("goldberg-diamond_m1n1", "knee-schwarzite-diamond_k18_r5", "goldberg-primitive_m2n0",
       "super-bcc_m2n0_f3_r1_w1", "knee-schwarzite-lonsdaleite_k18_r5",
       "goldberg-diamond_m2n0")


# Direcciones del eje de la molécula repartidas por igual en media esfera (espiral áurea).
def hemisphere(n: int) -> np.ndarray:
    """``n`` unit vectors spread evenly over the upper hemisphere (golden spiral)."""
    i = np.arange(n) + 0.5
    z = 1.0 - i / n                       # uniform in z on (0, 1]: equal areas
    phi = np.pi * (3.0 - np.sqrt(5.0)) * i
    r = np.sqrt(1.0 - z ** 2)
    return np.c_[r * np.cos(phi), r * np.sin(phi), z]


def landscape(cell_atoms, name: str, spacing: float, directions: int) -> np.ndarray:
    """A(r) in K on a grid over the cell, for species ``name`` with Steele."""
    # Rejillas de energía de pared (Steele) de cada sitio de la molécula y rejilla de centros.
    sp = jiang_sandler(name, "steele")
    grids = wall_grids_for(cell_atoms, (sp,), 21.8)
    along = sp.frame()[:, 2]                     # site offsets along the molecular axis
    cell = np.diag(np.asarray(cell_atoms.cell))
    counts = np.maximum(2, np.ceil(cell / spacing).astype(int))
    axes = [np.arange(n) * c / n for c, n in zip(cell, counts)]
    centres = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    dirs = hemisphere(directions)
    free = np.empty(len(centres))
    chunk = 20_000
    # Para cada centro: energía en todas las orientaciones y energía libre orientacional
    # A = −kT ln <exp(−U/kT)> (restando el mínimo antes de exponenciar, para no desbordar).
    for a in range(0, len(centres), chunk):
        c = centres[a:a + chunk]
        u = np.zeros((len(c), directions))
        for (_k, s), grid in grids.items():
            pos = c[:, None, :] + along[s] * dirs[None, :, :]
            u += grid.energy(pos.reshape(-1, 3)).reshape(len(c), directions)
        umin = u.min(axis=1)
        w = np.exp(-(u - umin[:, None]) / TEMPERATURE).mean(axis=1)
        free[a:a + chunk] = umin - TEMPERATURE * np.log(w)
    return free.reshape(counts)


def barrier(free: np.ndarray) -> dict:
    """Lowest level E* (K) at which {A < E*} percolates, and the minimum of that region."""
    # Bisección sobre el nivel E*: el más bajo al que la región {A < E*} cruza la celda.
    low, high = float(free.min()), float(free.max())
    if not _percolating_labels(free < high)[1]:
        return {"percola": False}
    for _ in range(40):
        mid = 0.5 * (low + high)
        if _percolating_labels(free < mid)[1]:
            high = mid
        else:
            low = mid
    # Barrera = E* menos el mínimo de la región que percola.
    labels, perc = _percolating_labels(free < high)
    region = np.isin(labels, list(perc))
    floor = float(free[region].min())
    return {"percola": True, "E_star_K": high, "A_min_K": floor,
            "A_min_global_K": float(free.min()),
            "barrera_kJ_mol": (high - floor) * GAS_R,
            "barrera_kT": (high - floor) / TEMPERATURE}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spacing", type=float, default=0.3)
    parser.add_argument("--directions", type=int, default=300)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    out_path = HERE / "barreras.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    # Cada estructura y gas: paisaje A(r), barrera, y guardado en barreras.json.
    for name in [n for n in TOP if not args.only or n in args.only]:
        atoms = read(C168 if name == "c168_vanderbilt_tersoff"
                     else CATALOGUE / f"{name}.xyz")
        row = {"espaciado_A": args.spacing, "direcciones": args.directions}
        for gas in ("CO2", "N2"):
            t0 = time.time()
            row[gas] = barrier(landscape(atoms, gas, args.spacing, args.directions))
            b = row[gas]
            print(f"{name:36s} {gas:3s} barrera "
                  f"{b.get('barrera_kJ_mol', float('nan')):6.2f} kJ/mol "
                  f"({b.get('barrera_kT', float('nan')):5.2f} kT)  {time.time() - t0:5.0f} s",
                  flush=True)
        out[f"{name}@{args.spacing:g}A@{args.directions}dir"] = row
        out_path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

"""Table 2 of Jiang and Sandler (JACS 127, 11989, 2005): zero-coverage q_st and K_H of
CO2 and N2 in C168 at 300 K, with their ab initio and Steele framework potentials.

    python henry_jiang.py [--samples 200000] [--workers 4]

Widom insertion of rigid molecules (random centre and orientation) in their 2x2x2 box.
The wall energy is tabulated (``wall_grids_for``, cubic, 0.15 A) at their 21.8 A cutoff
with the LJ tail beyond it, which is their long-range correction; ``--cutoffs 21.8 12``
shows what a 12 A cut would cost. The direct neighbour sum gave the same numbers to the
tail (N2 ab initio K_H 0.338 direct without tail, 0.348 grid with it). At zero coverage only the framework counts, and C168
carries no charge, so the Coulomb part of the model does not enter. Results go to
``henry_jiang.json`` beside this script.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ase.io import read

from carbonforge.adsorption.co2 import henry_co2, jiang_sandler, wall_grids_for

HERE = Path(__file__).resolve().parent
#: Vanderbilt & Tersoff's own coordinates (their Table I, a = 21.8 A), written by
#: nanocarbon_lab's ``c168_atoms``. The catalogue's Goldberg D GC(1,1) is the same net
#: relaxed by another force field (bonds 1.406-1.455 against 1.388-1.454 A), and that
#: alone moved N2's Henry constant by 7 % and CO2's by 12 %.
C168 = HERE / "c168_vanderbilt_tersoff.extxyz"
TEMPERATURE = 300.0
#: Their Table 2: q_st0 (kJ/mol), K_H (mol/kg/kPa).
PAPER = {("N2", "ab_initio"): (28.85, 0.34), ("CO2", "ab_initio"): (43.36, 34.42),
         ("N2", "steele"): (21.98, 0.038), ("CO2", "steele"): (32.45, 0.68)}


# --- Un caso: rejilla de energía de pared y Widom en la caja 2×2×2 → K_H y q_st ---------
def one(args):
    name, potential, cutoff, samples, seed = args
    cell = read(C168)
    species = jiang_sandler(name, potential)
    grids = wall_grids_for(cell, (species,), cutoff)
    k_h, q_st = henry_co2(cell.repeat(2), TEMPERATURE, samples=samples, seed=seed,
                          cutoff=12.0, species=species, wall_grids=grids)
    return {"species": name, "potential": potential, "cutoff": cutoff, "samples": samples,
            "seed": seed, "K_H_mol_kg_kPa": k_h / 1000.0, "q_st0_kJ_mol": q_st}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=int, default=1_000_000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cutoffs", type=float, nargs="+", default=[21.8])
    parser.add_argument("--seeds", type=int, default=3,
                        help="independent runs per case, for the spread")
    args = parser.parse_args()
    # Todos los casos de la tabla del artículo, con varias semillas, en paralelo; se añade el
    # valor publicado a cada fila para comparar.
    jobs = [(n, p, c, args.samples, s) for n, p in PAPER for c in args.cutoffs
            for s in range(args.seeds)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(one, jobs))
    for r in rows:
        q, k = PAPER[r["species"], r["potential"]]
        r["paper_q_st0"], r["paper_K_H"] = q, k
    (HERE / "henry_jiang.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(f"{r['species']:3s} {r['potential']:9s} rc {r['cutoff']:4.1f} seed {r['seed']}: "
              f"q_st0 {r['q_st0_kJ_mol']:6.2f} (paper {r['paper_q_st0']}), "
              f"K_H {r['K_H_mol_kg_kPa']:8.3f} (paper {r['paper_K_H']})")


if __name__ == "__main__":
    main()

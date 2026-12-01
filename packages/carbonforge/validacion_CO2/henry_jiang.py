"""Table 2 of Jiang and Sandler (JACS 127, 11989, 2005): zero-coverage q_st and K_H of
CO2 and N2 in C168 at 300 K, with their ab initio and Steele framework potentials.

    python henry_jiang.py [--samples 200000] [--workers 4]

Widom insertion of rigid molecules (random centre and orientation) in their 2x2x2 box,
the Lennard-Jones cut at 21.8 A as theirs (without their long-range correction) and at
12 A to show what the cut costs. At zero coverage only the framework counts, and C168
carries no charge, so the Coulomb part of the model does not enter. Results go to
``henry_jiang.json`` beside this script.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ase.io import read

from carbonforge.adsorption.co2 import henry_co2, jiang_sandler

HERE = Path(__file__).resolve().parent
C168 = HERE.parents[2] / "catalogo" / "xyz" / "goldberg-diamond_m1n1.xyz"
TEMPERATURE = 300.0
#: Their Table 2: q_st0 (kJ/mol), K_H (mol/kg/kPa).
PAPER = {("N2", "ab_initio"): (28.85, 0.34), ("CO2", "ab_initio"): (43.36, 34.42),
         ("N2", "steele"): (21.98, 0.038), ("CO2", "steele"): (32.45, 0.68)}


def one(args):
    name, potential, cutoff, samples, seed = args
    framework = read(C168).repeat(2)
    k_h, q_st = henry_co2(framework, TEMPERATURE, samples=samples, seed=seed,
                          cutoff=cutoff, species=jiang_sandler(name, potential))
    return {"species": name, "potential": potential, "cutoff": cutoff, "samples": samples,
            "seed": seed, "K_H_mol_kg_kPa": k_h / 1000.0, "q_st0_kJ_mol": q_st}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=int, default=200_000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seeds", type=int, default=2,
                        help="independent runs per case, for the spread")
    args = parser.parse_args()
    jobs = [(n, p, c, args.samples, s) for n, p in PAPER for c in (21.8, 12.0)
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

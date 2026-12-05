"""Figures 4, 8 and 9 of Jiang and Sandler (JACS 127, 11989, 2005): CO2 and N2 in C168 at
300 K, pure and as a 21:79 flue gas, with their ab initio and Steele potentials.

    python isotermas_jiang.py [--workers 4] [--equilibration 300000] [--production 300000]

Grand-canonical Monte Carlo (``run_mixture_gcmc``) in their 2x2x2 box of Vanderbilt and
Tersoff's C168. The wall is tabulated at their 21.8 A cutoff with the LJ tail
(``wall_grids_for``); molecule-molecule LJ is cut at 12 A and Coulomb is Ewald. CO2 is
rigid (theirs bends), and the reservoir is Peng-Robinson rather than their ideal gas,
which is why pure CO2 stops at 1 MPa: at 300 K it condenses at 6.7 MPa. Each point is
written to ``isotermas_jiang.json`` when it lands and skipped on a rerun.

The paper's values in ``PAPER`` were READ OFF their figures by eye (about +-0.3 mmol/g,
+-10 % in the selectivity): they say where the curve is, not to three figures.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ase.io import read

from carbonforge.adsorption.co2 import jiang_sandler, wall_grids_for
from carbonforge.adsorption.mixture import run_mixture_gcmc

# --- Rutas, temperatura y valores leídos de las figuras del artículo ---------------------
HERE = Path(__file__).resolve().parent
C168 = HERE / "c168_vanderbilt_tersoff.extxyz"
RESULTS = HERE / "isotermas_jiang.json"
TEMPERATURE = 300.0
#: (case, potential) -> {kPa: mmol/g, ...}, read from Figs. 4 and 8; for the
#: mixture the CO2 and N2 loadings and Fig. 9's selectivity.
PAPER = {
    ("N2", "ab_initio"): {1: 0.3, 10: 1.5, 100: 4.4, 1000: 7.0, 10000: 7.8},
    ("N2", "steele"): {1: 0.05, 10: 0.3, 100: 2.0, 1000: 5.5, 10000: 7.5},
    ("CO2", "ab_initio"): {0.1: 2.1, 1: 5.0, 10: 6.6, 100: 7.6, 1000: 8.5},
    ("CO2", "steele"): {0.1: 0.05, 1: 0.5, 10: 2.8, 100: 6.0, 1000: 7.3},
    ("mezcla", "ab_initio"): {1: (2.9, 0.03, 100), 10: (6.0, 0.05, 150),
                              100: (7.2, 0.06, 170), 1000: (8.0, 0.08, 200)},
    ("mezcla", "steele"): {1: (0.1, 0.02, 17), 10: (1.0, 0.2, 18),
                           100: (3.9, 0.6, 20), 1000: (5.7, 0.9, 23)},
}
FLUE = (0.21, 0.79)


# --- Un punto de isoterma: especies (gas puro o mezcla 21:79), rejillas de pared y GCMC ---
def point(args) -> dict:
    case, potential, kpa, equilibration, production, seed = args
    cell = read(C168)
    if case == "mezcla":
        species = (jiang_sandler("CO2", potential), jiang_sandler("N2", potential))
        fractions = FLUE
    else:
        species = (jiang_sandler(case, potential),)
        fractions = (1.0,)
    grids = wall_grids_for(cell, species, 21.8)
    result = run_mixture_gcmc(cell.repeat(2), TEMPERATURE, kpa / 1000.0,
                              fractions=fractions, species=species,
                              equilibration=equilibration, production=production,
                              seed=seed, cutoff=12.0, wall_grids=grids)
    return {"case": case, "potential": potential, "kpa": kpa,
            # mol/kg IS mmol/g.
            "mmol_g": list(result.mol_per_kg),
            "mmol_g_error": [x * e / m if m else 0.0 for x, e, m in
                             zip(result.mol_per_kg, result.count_errors,
                                 result.mean_counts)],
            "unidades": "mmol/g",
            "molecules": result.mean_counts,
            "selectivity": result.selectivity,
            "selectivity_error": result.selectivity_error,
            "acceptance": result.acceptance, "drift_k": result.energy_drift_k,
            "warnings": result.warnings, "moves": [equilibration, production],
            "paper": PAPER[case, potential][kpa]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--equilibration", type=int, default=300_000)
    parser.add_argument("--production", type=int, default=300_000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    done = json.loads(RESULTS.read_text()) if RESULTS.exists() else []
    # The first run stored mol/kg times 1000 under "mmol_g": put those right.
    for row in done:
        if "unidades" not in row:
            row["mmol_g"] = [x / 1000.0 for x in row["mmol_g"]]
            row["mmol_g_error"] = [x / 1000.0 for x in row["mmol_g_error"]]
            row["unidades"] = "mmol/g"
    if done:
        RESULTS.write_text(json.dumps(done, indent=1))
    # Puntos que faltan, los más caros primero; cada uno se guarda en cuanto termina.
    have = {(r["case"], r["potential"], r["kpa"]) for r in done}
    # Most expensive (most molecules) first, so the pool ends evenly.
    todo = sorted(((c, p, k) for (c, p), table in PAPER.items() for k in table
                   if (c, p, k) not in have), key=lambda x: -x[2])
    jobs = [(c, p, k, args.equilibration, args.production, args.seed) for c, p, k in todo]
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(point, jobs):
            done.append(row)
            RESULTS.write_text(json.dumps(done, indent=1))
            print(f"{row['case']:6s} {row['potential']:9s} {row['kpa']:>7g} kPa: "
                  f"{[round(x, 2) for x in row['mmol_g']]} mmol/g, "
                  f"S {row['selectivity']:.1f}; paper {row['paper']}", flush=True)


if __name__ == "__main__":
    main()

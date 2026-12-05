"""Figures 4, 8 and 9 of Jiang and Sandler, each isotherm run as a CHAIN of pressures.

    python isotermas_cadena.py [--workers 4] [--equilibration 500000] [--production 300000]

Same model and points as ``isotermas_jiang.py``, but every point after the first starts
from the final configuration of the point below it, as an experiment walks up an isotherm.
From an empty box a dense point fills too slowly to be trusted: CO2 at 1 MPa (ab initio)
gave 6.6 mmol/g after 3e5 equilibration moves and 7.0 after 1e6, still climbing, with 0.2 %
of insertions accepted. Here a chain's top point has the whole chain's moves behind it.

One process per isotherm (six chains); each point is written to ``isotermas_cadena.json``
when it lands, its configuration to ``configuraciones/`` (not versioned), and a rerun
continues every chain from its last finished point.
"""
from __future__ import annotations

import argparse
import fcntl
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ase.io import read

from carbonforge.adsorption.co2 import jiang_sandler, wall_grids_for
from carbonforge.adsorption.mixture import run_mixture_gcmc
from isotermas_jiang import C168, FLUE, PAPER, TEMPERATURE

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "isotermas_cadena.json"
CONFIGS = HERE / "configuraciones"


# --- Una isoterma como cadena: cada presión arranca de la configuración de la anterior ---
def chain(args) -> list[dict]:
    case, potential, equilibration, production, seed = args
    cell = read(C168)
    if case == "mezcla":
        species = (jiang_sandler("CO2", potential), jiang_sandler("N2", potential))
        fractions = FLUE
    else:
        species = (jiang_sandler(case, potential),)
        fractions = (1.0,)
    grids = wall_grids_for(cell, species, 21.8)
    box = cell.repeat(2)
    rows, initial = [], None
    for kpa in sorted(PAPER[case, potential]):
        config = CONFIGS / f"{case}_{potential}_{kpa:g}kPa.json"
        if config.exists():                       # finished before: continue from it
            initial = json.loads(config.read_text())
            continue
        result = run_mixture_gcmc(box, TEMPERATURE, kpa / 1000.0, fractions=fractions,
                                  species=species, equilibration=equilibration,
                                  production=production, seed=seed, cutoff=12.0,
                                  wall_grids=grids, keep_configuration=True,
                                  initial=initial)
        initial = result.configuration
        config.write_text(json.dumps(initial))
        row = {"case": case, "potential": potential, "kpa": kpa,
               "mmol_g": list(result.mol_per_kg), "unidades": "mmol/g",
               "mmol_g_error": [x * e / m if m else 0.0 for x, e, m in
                                zip(result.mol_per_kg, result.count_errors,
                                    result.mean_counts)],
               "molecules": result.mean_counts, "selectivity": result.selectivity,
               "selectivity_error": result.selectivity_error,
               "acceptance": result.acceptance, "drift_k": result.energy_drift_k,
               "warnings": result.warnings, "moves": [equilibration, production],
               "paper": PAPER[case, potential][kpa]}
        # Several chains append to one file: read, add, write, under a lock.
        with open(HERE / ".isotermas_cadena.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            done = json.loads(RESULTS.read_text()) if RESULTS.exists() else []
            done.append(row)
            RESULTS.write_text(json.dumps(done, indent=1))
        print(f"{case:6s} {potential:9s} {kpa:>7g} kPa: "
              f"{[round(x, 2) for x in row['mmol_g']]} mmol/g, "
              f"S {row['selectivity']:.1f}; paper {row['paper']}", flush=True)
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--equilibration", type=int, default=500_000)
    parser.add_argument("--production", type=int, default=300_000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    CONFIGS.mkdir(exist_ok=True)
    # The CO2-rich chains are the slow ones: start them first.
    # Seis cadenas (gas × potencial) en paralelo, las más lentas primero.
    order = [("CO2", "ab_initio"), ("mezcla", "ab_initio"), ("CO2", "steele"),
             ("mezcla", "steele"), ("N2", "ab_initio"), ("N2", "steele")]
    jobs = [(c, p, args.equilibration, args.production, args.seed) for c, p in order]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(chain, jobs))


if __name__ == "__main__":
    main()

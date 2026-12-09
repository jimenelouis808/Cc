"""Flue-gas GCMC (CO2:N2 = 15:85, 298 K, 0.1-1 bar) on the Henry screening's top six.

    python gcmc_humos.py [--workers 4] [--equilibration 500000] [--production 300000]
                         [--potential steele] [--seeds 11] [--only NAME ...]

Same model as ``henry_catalogo.py`` and ``validacion_CO2/isotermas_cadena.py``: EPM2 CO2 and
Murthy N2, Jiang and Sandler's cross parameters, wall energy on a grid at 21.8 A plus the LJ
tail (``wall_grids_for``), molecule-molecule LJ cut at 12 A and Coulomb by Ewald, Peng-Robinson
reservoir. Each structure is one CHAIN up in pressure, every point starting from the last
configuration, because a dense point filled from an empty box under-counts (see
``validacion_CO2/README.md``). The simulation box is the cell repeated until every edge is at
least 24 A (twice the 12 A cutoff).

The six have NO blocked weight in the screening (``henry_catalogo.jsonl``), which matters:
``run_mixture_gcmc`` inserts anywhere in the box and cannot exclude a pocket.

**Replicas.** ``--seeds 21 22 23`` runs one independent chain per seed and structure. In the
small boxes (2-5 CO2 at 0.1 bar) the block error of one chain under-states the real scatter:
Goldberg P GC(2,0) at 1 bar gave S = 18.0 +- 0.4 in the chain and 15.7 +- 0.4 from an empty box
with another seed. The spread between replicas is the honest error; n replicas of a box carry
the statistics of one box n times larger, at a fraction of the cost per move.

Each row also carries the isosteric heat at that loading, from the fluctuations of U and N
(``MixtureResult.isosteric_heat``).

Rows go to ``gcmc_humos.json`` as each point lands; final configurations to
``configuraciones/`` (not versioned); a rerun continues each chain from its last point.
"""
from __future__ import annotations

import argparse
import fcntl
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from ase.io import read

from carbonforge.adsorption.co2 import jiang_sandler, wall_grids_for
from carbonforge.adsorption.mixture import run_mixture_gcmc

# --- Rutas, condiciones (298 K, 15 % CO2 / 85 % N2, presiones) y estructuras -------------
HERE = Path(__file__).resolve().parent
CATALOGUE = HERE.parents[2] / "catalogo" / "xyz"
C168 = HERE.parent / "validacion_CO2" / "c168_vanderbilt_tersoff.extxyz"
RESULTS = HERE / "gcmc_humos.json"
CONFIGS = HERE / "configuraciones"
TEMPERATURE = 298.0
FLUE = (0.15, 0.85)
#: Total pressure, bar. 1 bar is the adsorption step of a vacuum swing, 0.1 bar its
#: desorption (Bae and Snurr, Angew. Chem. Int. Ed. 50, 11586, 2011).
BAR = (0.1, 0.2, 0.5, 1.0)
#: The six best by Steele S0, and C168 with Vanderbilt and Tersoff's coordinates as the
#: validated reference.
TOP = ("goldberg-diamond_m1n1", "knee-schwarzite-diamond_k18_r5", "goldberg-primitive_m2n0",
       "super-bcc_m2n0_f3_r1_w1", "knee-schwarzite-lonsdaleite_k18_r5",
       "goldberg-diamond_m2n0", "c168_vanderbilt_tersoff")
MIN_EDGE = 24.0


# Archivo de cada estructura (C168 viene de la validación, las demás del catálogo).
def path_of(name: str) -> Path:
    return C168 if name == "c168_vanderbilt_tersoff" else CATALOGUE / f"{name}.xyz"


def chain(args) -> list[dict]:
    name, potential, equilibration, production, seed = args
    tag = "" if seed == 11 else f"_s{seed}"          # seed 11 is the first campaign
    # Especies (CO2 EPM2 y N2), rejillas de energía de pared y caja de simulación: la celda
    # repetida hasta que cada lado mida ≥ 24 Å.
    cell = read(path_of(name))
    species = (jiang_sandler("CO2", potential), jiang_sandler("N2", potential))
    grids = wall_grids_for(cell, species, 21.8)
    edges = np.diag(np.asarray(cell.cell))
    reps = tuple(int(np.ceil(MIN_EDGE / e)) for e in edges)
    box = cell.repeat(reps)
    rows, initial = [], None
    # Cadena en presión: cada punto arranca de la configuración final del anterior; si un punto
    # ya tiene configuración guardada, se toma como arranque y se salta.
    for bar in BAR:
        config = CONFIGS / f"{name}_{potential}_{bar:g}bar{tag}.json"
        if config.exists():
            initial = json.loads(config.read_text())
            continue
        r = run_mixture_gcmc(box, TEMPERATURE, bar / 10.0, fractions=FLUE, species=species,
                             equilibration=equilibration, production=production, seed=seed,
                             cutoff=12.0, wall_grids=grids, keep_configuration=True,
                             initial=initial)
        initial = r.configuration
        config.write_text(json.dumps(initial))
        row = {"estructura": name, "potencial": potential, "bar": bar, "T_K": TEMPERATURE,
               "y": list(FLUE), "repeticiones": list(reps),
               "mmol_g": list(r.mol_per_kg),
               "mmol_g_error": [x * e / m if m else 0.0 for x, e, m in
                                zip(r.mol_per_kg, r.count_errors, r.mean_counts)],
               "moleculas": r.mean_counts, "selectividad": r.selectivity,
               "selectividad_error": r.selectivity_error, "aceptacion": r.acceptance,
               "deriva_K": r.energy_drift_k, "avisos": r.warnings, "semilla": seed,
               "q_st_kJ_mol": r.isosteric_heat, "q_st_error": r.isosteric_heat_error,
               "movimientos": [equilibration, production]}
        # Añade la fila a gcmc_humos.json con un candado (varios procesos escriben el mismo).
        with open(HERE / ".gcmc_humos.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            done = json.loads(RESULTS.read_text()) if RESULTS.exists() else []
            done.append(row)
            RESULTS.write_text(json.dumps(done, indent=1))
        print(f"{name:36s} {bar:4g} bar: CO2 {row['mmol_g'][0]:.3f} N2 {row['mmol_g'][1]:.3f}"
              f" mmol/g, S {r.selectivity:.1f}, q_st {r.isosteric_heat[0]:.1f} kJ/mol"
              f" (semilla {seed})", flush=True)
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--equilibration", type=int, default=500_000)
    parser.add_argument("--production", type=int, default=300_000)
    parser.add_argument("--potential", default="steele", choices=("steele", "ab_initio"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[11])
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    CONFIGS.mkdir(exist_ok=True)
    # Una cadena por estructura y semilla, repartidas entre «workers» procesos.
    names = [n for n in TOP if not args.only or n in args.only]
    jobs = [(n, args.potential, args.equilibration, args.production, s)
            for n in names for s in args.seeds]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(chain, jobs))


if __name__ == "__main__":
    main()

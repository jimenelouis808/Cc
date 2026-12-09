"""CO2/N2 on the decorated walls: Henry screening and flue-gas GCMC, bare against decorated.

    python gcmc_pared.py henry [--workers 2]
    python gcmc_pared.py gcmc [--workers 4] [--seeds 11] [--only NAME ...]

The walls are tbkit's relaxed ones (``tbkit/estudios/pared_co2/relajadas``): each bare wall and,
per chemistry, its lowest-energy site (``cargas.json``, 2x2x2 k-points). C168 is decorated in
its primitive cell and simulated in its cubic one, so it carries four equivalent groups per
672 carbons; Goldberg P GC(2,0), one per 192.

Every wall gets the same model as ``gcmc_humos.py`` (EPM2 CO2, Murthy N2, 298 K, 15:85, wall on
grids at 21.8 A plus the tail, Ewald between molecules), and:

* **carbon keeps Jiang and Sandler's Steele cross parameters**, decorated or not, so a
  decorated wall differs from its parent only by what was added;
* **heteroatoms** (O, H, N, B) get Lorentz-Berthelot with ``ADSORPTION_PARAMS``;
* **charges**, two sets, as the wall's Ewald potential on a grid (``build_potential_grid``):
  ``tabla``, carbonforge's adsorption force field (published charges for OH and COOH,
  representative ones for pyridinic N, B and epoxide, the net charge spread over the sp2
  carbons), ``tbkit``, the self-consistent Mulliken charges of ``xu_chnob``, and ``dft``,
  tbkit's charges with the atoms within 3 A of the group refitted to the DFT electrostatic
  potential (``tbkit/estudios/pared_co2/ajuste_local.py``, ``dft/cargas_locales.json``), only
  for the walls that file covers.

``henry`` writes ``henry_pared.json``; ``gcmc`` appends to ``gcmc_pared.json`` as points land,
with configurations in ``configuraciones/`` (a rerun continues every chain).
"""
from __future__ import annotations

import argparse
import fcntl
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import make_supercell
from ase.io import read

from carbonforge.adsorption.co2 import henry_co2, jiang_sandler, wall_grids_for, wall_parameters
from carbonforge.adsorption.mixture import run_mixture_gcmc

# --- Rutas y condiciones: 298 K, humos 15:85, presiones, caja ≥ 24 Å, corte 21.8 Å ------
HERE = Path(__file__).resolve().parent
TB = HERE.parents[2] / "tbkit" / "estudios" / "pared_co2"
CONFIGS = HERE / "configuraciones"
T = 298.0
FLUE = (0.15, 0.85)
BAR = (0.1, 0.2, 0.5, 1.0)
MIN_EDGE = 24.0
CUTOFF = 21.8


# --- Qué paredes: cada pared limpia y, por química, su sitio de menor energía en tbkit ---
def walls() -> list[dict]:
    """Bare walls and the lowest site of each chemistry, from tbkit's files."""
    rows = json.loads((TB / "cargas.json").read_text())
    best = {}
    for r in rows:
        if r["quimica"]:
            key = (r["marco"], r["quimica"])
            if key not in best or r["relativa_eV"] < best[key]["relativa_eV"]:
                best[key] = r
    out = []
    for frame in ("C168", "GoldbergP"):
        out.append({"pared": f"{frame}_limpia", "marco": frame, "quimica": "limpia",
                    "archivo": f"{frame}_limpia.extxyz"})
        for (f, chem), r in sorted(best.items()):
            if f == frame:
                out.append({"pared": r["nombre"], "marco": frame, "quimica": chem,
                            "archivo": f"{r['nombre']}.extxyz"})
    return out


# Celda ortorrómbica que necesitan las rejillas (C168: de primitiva fcc a cúbica).
def cubic(atoms: Atoms) -> Atoms:
    """The orthorhombic cell the grids need (C168: fcc primitive -> cubic)."""
    cell = atoms.cell[:]
    if np.allclose(cell - np.diag(np.diag(cell)), 0.0):
        return atoms
    big = make_supercell(atoms, [[-1, 1, 1], [1, -1, 1], [1, 1, -1]])
    big.set_cell(np.diag(np.round(np.diag(big.cell[:]), 10)), scale_atoms=False)
    big.wrap()
    return big


def local_charges() -> dict:
    path = TB / "dft" / "cargas_locales.json"
    return json.loads(path.read_text()) if path.exists() else {}


# Pared con sus cargas: las de tbkit, o con el ajuste local a DFT cerca del grupo.
def load(wall: dict, charges: str = "tbkit") -> Atoms:
    atoms = read(TB / "relajadas" / "cargas" / wall["archivo"])
    if charges == "dft":
        fit = local_charges()[wall["pared"]]
        q = atoms.get_initial_charges()
        q[fit["indices_pared"]] = fit["cargas"]
        atoms.set_initial_charges(q)
    atoms.pbc = True
    atoms = cubic(atoms)
    if len(atoms.get_initial_charges()) != len(atoms):
        raise ValueError("charges lost in the cubic cell")
    return atoms


# --- Rejillas de energía de pared para CO2 y N2: LJ (Steele en C, Lorentz-Berthelot en
# heteroátomos) más el potencial electrostático de las cargas elegidas -------------------
def grids_for(wall: dict, charges: str) -> tuple[Atoms, dict, tuple]:
    """Atoms, grids for (CO2, N2) and the species, for one wall and charge set."""
    atoms = load(wall, charges)
    species = (jiang_sandler("CO2", "steele"), jiang_sandler("N2", "steele"))
    if wall["quimica"] == "limpia" and charges == "tabla":
        return atoms, wall_grids_for(atoms, species, CUTOFF), species
    params = wall_parameters(atoms)
    q = None if charges == "tabla" else atoms.get_initial_charges()  # tbkit or dft
    if q is not None:
        q = q - q.mean()               # exact neutrality for the Ewald sum
    return atoms, wall_grids_for(atoms, species, CUTOFF, wall=params, charges=q), species


# --- Henry: inserciones de Widom de cada gas → K_H, q_st y selectividad S0 -------------
def henry(args) -> dict:
    wall, charges = args
    atoms, grids, species = grids_for(wall, charges)
    out = {"pared": wall["pared"], "marco": wall["marco"], "quimica": wall["quimica"],
           "cargas": charges, "atomos": len(atoms)}
    reps = tuple(int(np.ceil(MIN_EDGE / e)) for e in np.diag(atoms.cell[:]))
    box = atoms.repeat(reps)
    for k, sp in enumerate(species):
        sub = {(0, s): g for (kk, s), g in
               ((key, g) for key, g in grids.items() if key != "phi") if kk == k}
        if "phi" in grids:
            sub["phi"] = grids["phi"]
        kh, q = henry_co2(box, T, samples=200_000, seed=5, species=sp, wall_grids=sub)
        out[sp.name] = {"K_H_mol_kg_kPa": kh / 1000.0, "q_st_kJ_mol": q}
    out["S0"] = out["CO2"]["K_H_mol_kg_kPa"] / out["N2"]["K_H_mol_kg_kPa"]
    print(f"{wall['pared']:30s} {charges:6s} K_H CO2 {out['CO2']['K_H_mol_kg_kPa']:.3f} "
          f"q_st {out['CO2']['q_st_kJ_mol']:.1f}  S0 {out['S0']:.1f}", flush=True)
    return out


# --- GCMC de mezcla en cadena de presión (cada punto arranca del anterior) ----------------
def chain(args) -> list[dict]:
    wall, charges, equilibration, production, seed = args
    atoms, grids, species = grids_for(wall, charges)
    reps = tuple(int(np.ceil(MIN_EDGE / e)) for e in np.diag(atoms.cell[:]))
    box = atoms.repeat(reps)
    rows, initial = [], None
    for bar in BAR:
        config = CONFIGS / f"{wall['pared']}_{charges}_{bar:g}bar_s{seed}.json"
        if config.exists():
            initial = json.loads(config.read_text())
            continue
        r = run_mixture_gcmc(box, T, bar / 10.0, fractions=FLUE, species=species,
                             equilibration=equilibration, production=production, seed=seed,
                             cutoff=12.0, wall_grids=grids, keep_configuration=True,
                             initial=initial)
        initial = r.configuration
        config.write_text(json.dumps(initial))
        row = {"pared": wall["pared"], "marco": wall["marco"], "quimica": wall["quimica"],
               "cargas": charges, "bar": bar, "semilla": seed, "repeticiones": list(reps),
               "mmol_g": list(r.mol_per_kg),
               "mmol_g_error": [x * e / m if m else 0.0 for x, e, m in
                                zip(r.mol_per_kg, r.count_errors, r.mean_counts)],
               "moleculas": r.mean_counts, "selectividad": r.selectivity,
               "selectividad_error": r.selectivity_error, "q_st_kJ_mol": r.isosteric_heat,
               "q_st_error": r.isosteric_heat_error, "aceptacion": r.acceptance,
               "deriva_K": r.energy_drift_k, "avisos": r.warnings,
               "movimientos": [equilibration, production]}
        with open(HERE / ".gcmc_pared.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = HERE / "gcmc_pared.json"
            done = json.loads(path.read_text()) if path.exists() else []
            done.append(row)
            path.write_text(json.dumps(done, indent=1))
        print(f"{wall['pared']:30s} {charges:6s} {bar:4g} bar: CO2 {row['mmol_g'][0]:.3f} "
              f"N2 {row['mmol_g'][1]:.3f} S {r.selectivity:.1f} q_st {r.isosteric_heat[0]:.1f}",
              flush=True)
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("modo", choices=("henry", "gcmc"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11])
    parser.add_argument("--cargas", nargs="+", default=["tabla", "tbkit"],
                        choices=("tabla", "tbkit", "dft"))
    parser.add_argument("--equilibration", type=int, default=500_000)
    parser.add_argument("--production", type=int, default=300_000)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    # Paredes a calcular y, según el modo, Henry (todas de una) o cadenas GCMC por semilla.
    todo = [w for w in walls() if not args.only or w["pared"] in args.only]
    if args.modo == "henry":
        jobs = [(w, c) for w in todo for c in args.cargas
                if c != "dft" or w["pared"] in local_charges()]
        with ProcessPoolExecutor(args.workers) as pool:
            rows = list(pool.map(henry, jobs))
        (HERE / "henry_pared.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
        return
    CONFIGS.mkdir(exist_ok=True)
    jobs = [(w, c, args.equilibration, args.production, s)
            for w in todo for c in args.cargas for s in args.seeds
            if not (w["quimica"] == "limpia" and c != "tabla")
            and (c != "dft" or w["pared"] in local_charges())]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(chain, jobs))


if __name__ == "__main__":
    main()

"""H2 at 77 K in the catalogue's best candidates by porosity, by LAMMPS.

``catalogo_porosidad.py`` measured all 78 structures; the slit series and
the GCMC runs say uptake at 77 K wants large area AND narrow channels
(about 6-12 Å). These six have both, and none had been simulated. They
are packed exactly as their porosity was measured (the same ``packed``),
and the excess uses that measurement's helium void fraction.

    LAMMPS_EXECUTABLE=/path/to/lmp python candidatos_lammps.py salida/ [--workers 3]

Points already in ``candidatos_lammps.json`` are not rerun.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from catalogo_porosidad import RESULTS as POROSITY
from catalogo_porosidad import packed

from carbonforge.adsorption.lammps import run_lammps_gcmc

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "candidatos_lammps.json"
CANDIDATES = (
    "goldberg-primitive_m4n0.xyz",
    "goldberg-primitive_m3n1.xyz",
    "super-square_m1n0_f6_r1_w4.xyz",
    "wythoff-cantellated-cubic_m1n0_f6_r1_w2.xyz",
    "goldberg-diamond_m2n1.xyz",
    "knee-schwarzite-primitive_k20_r7.xyz",
)
PRESSURES = (1.0, 3.8, 10.0)
EQUILIBRATION = PRODUCTION = 1_500_000


# --- Un punto (estructura, presión): GCMC de H2 con LAMMPS fix gcmc ----------------------
def run_point(out: Path, catalogue: Path, name: str, pressure: float,
              helium: float) -> dict:
    atoms, _how = packed(catalogue / name)
    result = run_lammps_gcmc(
        atoms, out / f"{Path(name).stem}_P{pressure:g}", 77.0, pressure,
        equilibration=EQUILIBRATION, production=PRODUCTION, seed=11,
        void_fraction=helium)
    excess_g = result.excess_density_g_cm3 * float(atoms.get_volume()) * 1e-24
    return {"name": name, "pressure_mpa": pressure, "atoms": len(atoms),
            "rho_o": result.absolute_density_g_cm3,
            "weight_percent": result.weight_percent,
            "excess_weight_percent": 100 * excess_g
            / (excess_g + result.carbon_mass_g),
            "count": result.mean_count, "error": result.count_error,
            "warnings": result.warnings}


# --- Programa principal: puntos que faltan, en paralelo; cada fila se guarda al terminar ---
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--catalogue", type=Path,
                        default=HERE.parents[2] / "catalogo" / "xyz")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    pores = json.loads(POROSITY.read_text())
    done = json.loads(RESULTS.read_text()) if RESULTS.exists() else []
    have = {(r["name"], r["pressure_mpa"]) for r in done}
    todo = [(n, p, pores[n]["helium_void_fraction"])
            for n in CANDIDATES for p in PRESSURES if (n, p) not in have]
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run_point, args.out, args.catalogue, *job)
                   for job in todo]
        for future in futures:
            row = future.result()
            done.append(row)
            RESULTS.write_text(json.dumps(done, indent=1))
            print(f"{row['name']} {row['pressure_mpa']:g} MPa: "
                  f"{row['weight_percent']:.2f} wt% abs, "
                  f"{row['excess_weight_percent']:.2f} exc, N {row['count']:.0f}"
                  f" +- {row['error']:.0f}", flush=True)


if __name__ == "__main__":
    main()

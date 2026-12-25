"""Corrección del error de base en la energía de contacto (contrapeso de Boys-Bernardi).

    mpiexec -n 4 gpaw python contrapeso.py SISTEMA ALTURA metal|carbono

Una capa por proceso: GPAW no devuelve la memoria del cálculo anterior.

Con orbitales localizados, cada capa toma prestados los orbitales de la otra y el contacto
parece más fuerte y más corto. Se corrige calculando cada capa sola con los orbitales de las
dos: los átomos de la otra quedan como "fantasmas" (orbitales sin núcleo ni electrones).
La energía de unión corregida es E(juntas) - E(metal, fantasma C) - E(C, fantasma metal).
"""

import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read
from ase.parallel import parprint, world
from gpaw import GPAW

sys.path.insert(0, str(Path(__file__).resolve().parent))     # "gpaw python" no la incluye
from contacto_gpaw import AQUI, MALLA, METODO, SALIDA  # noqa: E402

sistema, altura = sys.argv[1], float(sys.argv[2])
for quien, fantasmas in (("metal", ("C", "H")), ("carbono", ("Nb", "Se"))):
    destino = SALIDA / f"contrapeso_{sistema}_{altura:.2f}_{quien}.json"
    if destino.exists() or quien not in sys.argv[3:]:
        continue
    # --- La misma celda y altura que en contacto_gpaw.py ---
    atoms = read(AQUI / "geometrias" / f"{sistema}.extxyz")
    s = np.array(atoms.get_chemical_symbols())
    carbono = (s == "C") | (s == "H")
    atoms.positions[carbono, 2] = atoms.positions[s == "Se", 2].max() + altura
    m0 = atoms.arrays.pop("m0")
    con_iman = quien == "carbono" and np.abs(m0).max() > 0.01
    if con_iman:
        atoms.set_initial_magnetic_moments(1.5 * m0)
    # --- Una capa real y la otra fantasma ---
    atoms.calc = GPAW(**METODO, kpts=MALLA[sistema], spinpol=con_iman,
                      setups={x: "ghost" for x in fantasmas if x in s},
                      txt=str(destino.with_suffix(".txt")))
    energia = atoms.get_potential_energy()
    if world.rank == 0:
        destino.write_text(json.dumps({"energia": energia}))
    parprint(destino.name, f"{energia:.4f} eV")

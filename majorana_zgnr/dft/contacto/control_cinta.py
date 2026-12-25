"""Control: la cinta Janus sin el NbSe2, en la misma celda, base y malla.

    python control_cinta.py CARGA [CARGA...]

CARGA son los electrones que se quitan por celda (dos periodos): 0 dice si la malla reproduce
el imán de la cinta aislada; más de 0, si basta con la cesión de carga para debilitarlo. La
carga se compensa con un fondo uniforme.
"""

import json
import sys

import numpy as np
from ase.io import read
from gpaw import GPAW

from contacto_gpaw import AQUI, MALLA, METODO, SALIDA  # isort: skip

for carga in map(float, sys.argv[1:]):
    destino = SALIDA / f"control_{carga:.2f}.json"
    if destino.exists():
        continue
    # --- Solo la cinta, periódica también en vertical para admitir el fondo de carga ---
    atoms = read(AQUI / "geometrias" / "janus.extxyz")
    s = np.array(atoms.get_chemical_symbols())
    atoms = atoms[(s == "C") | (s == "H")]
    atoms.pbc = True
    atoms.set_initial_magnetic_moments(1.5 * atoms.arrays.pop("m0"))
    atoms.calc = GPAW(**METODO, kpts=MALLA["janus"], charge=carga,
                      txt=str(destino.with_suffix(".txt")))
    energia = atoms.get_potential_energy()
    destino.write_text(json.dumps({"carga": carga, "energia": energia,
                                   "momento": float(atoms.calc.get_magnetic_moment()),
                                   "momentos": atoms.calc.get_magnetic_moments().tolist()}))
    print(destino.name, "momento", round(atoms.calc.get_magnetic_moment(), 3), flush=True)

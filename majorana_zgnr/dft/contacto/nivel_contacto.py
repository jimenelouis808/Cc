"""El nivel que deja el contacto: cuánto queda el tope de la banda útil sobre el de Fermi.

    python nivel_contacto.py SISTEMA_ALTURA...      (p. ej. janus_3.50 janus7_3.50; entorno de GPAW)

Misma definición que en ``fragmentos.py``: estados del bloque del carbono, espín mayoritario. Solo
mira los dos momentos donde puede estar el tope, así que cabe en memoria con celdas grandes.
Con más de una celda compara giros: el codo supone 210 meV en todos.
"""

import json
import sys

import numpy as np
from ase.io import read
from contacto_gpaw import AQUI, SALIDA, completa, orbitales
from gpaw import GPAW
from gpaw.lcao.tools import get_lcao_hamiltonian
from scipy.linalg import eigh

for nombre in sys.argv[1:]:
    sistema = nombre.rsplit("_", 1)[0]
    simbolos = np.array(read(AQUI / "geometrias" / f"{sistema}.extxyz").get_chemical_symbols())
    carbono = np.where((simbolos == "C") | (simbolos == "H"))[0]
    calc = GPAW(str(SALIDA / f"{nombre}.gpw"), txt=None)
    fermi = calc.get_fermi_level()
    # --- Estados del carbono en el centro y en el borde de la zona plegada ---
    cerca = {}
    for x in (0.0, 0.5):
        f = calc.fixed_density(kpts=[[x, 0, 0]], symmetry="off", txt=None)
        H, S = get_lcao_hamiltonian(f)
        c = np.ix_(*[orbitales(f, carbono)] * 2)
        e = eigh(completa(H[0, 0])[c], completa(S[0])[c], eigvals_only=True) - fermi
        cerca[x] = [round(float(v), 4) for v in e if abs(v) < 0.8]
        del f, H, S
    datos = json.loads((SALIDA / f"{nombre}.json").read_text())
    tope = max(v for e in cerca.values() for v in e if v < 0.5)
    (SALIDA / f"nivel_{nombre}.json").write_text(json.dumps({"nivel_meV": 1e3 * tope,
                                                             "estados": cerca}))
    print(f"{nombre}: nivel {1e3 * tope:.0f} meV bajo el tope; momento de la celda "
          f"{datos['momento']:.2f} μB; estados {cerca}", flush=True)

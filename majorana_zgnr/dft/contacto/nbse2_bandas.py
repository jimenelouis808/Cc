"""Bandas de la monocapa de NbSe2 con DFT, para decidir qué banda del metal es la buena.

    mpiexec -n 2 gpaw python nbse2_bandas.py A_RED lcao|pw

PBE con espín-órbita añadido al final (no autoconsistente). Los momentos son los
que ve el grafeno (|p| = 4π/3a con a = 2.46 Å) para giros de 0 a 30°, y las líneas Γ-K y Γ-M.
"""

import json
import sys
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.parallel import world
from gpaw import GPAW
from gpaw.spinorbit import soc_eigenstates

a, modo = float(sys.argv[1]), sys.argv[2]
U = 1.679                                   # semiespesor Se-Se, Å (Gani et al.)
# --- Celda primitiva 2H: el eje x es la dirección metal-metal, como en tbkit.majorana ---
celda = np.array([[a, 0, 0], [a / 2, a * np.sqrt(3) / 2, 0], [0, 0, 16.0]])
b = (celda[0] + celda[1]) / 3
atoms = Atoms("NbSe2", [[0, 0, 8], [b[0], b[1], 8 + U], [b[0], b[1], 8 - U]], cell=celda,
              pbc=[True, True, False])
atoms.calc = GPAW(xc="PBE", **({"mode": "lcao", "basis": "dzp", "h": 0.2} if modo == "lcao"
                                    else {"mode": {"name": "pw", "ecut": 400}}),
                  kpts=(24, 24, 1),
                  occupations={"name": "fermi-dirac", "width": 0.02},
                  convergence={"density": 1e-4},
                  txt=str(Path(__file__).with_name("salida") / f"nbse2_bandas_{modo}_{a:.2f}.txt"))
atoms.get_potential_energy()

# --- Momentos: círculo del grafeno y las dos líneas de simetría ---
kg = 4 * np.pi / 3 / 2.46
giros = np.arange(0, 31, 2)
circulo = [[kg * np.cos(np.radians(-g)), kg * np.sin(np.radians(-g)), 0] for g in giros]
n = np.linspace(0, 1, 41)
gk = [[x * 4 * np.pi / 3 / a, 0, 0] for x in n]
gm = [[0, x * 2 * np.pi / np.sqrt(3) / a, 0] for x in n]
# Y una malla de la zona irreducible (0 a 30°), para reajustar el modelo de tres orbitales.
malla = [[x, y, 0] for x in np.linspace(0, 4 * np.pi / 3 / a, 25)
         for y in np.linspace(0, 2 * np.pi / np.sqrt(3) / a, 22)
         if y <= x / np.sqrt(3) + 1e-9 and x + y / np.sqrt(3) <= 4 * np.pi / 3 / a + 1e-9]
k = np.array(circulo + gk + gm + malla) @ celda.T / (2 * np.pi)
calc = atoms.calc.fixed_density(kpts=k, symmetry="off", txt=None)
# El nivel de Fermi es el de la malla completa: esta lista de momentos no sirve para fijarlo.
e = soc_eigenstates(calc, zora=True).eigenvalues() - atoms.calc.get_fermi_level()

# --- Las dos bandas (una por espín) que cruzan el nivel de Fermi: las 26 y 27 de 0 ---
electrones = int(round(calc.get_number_of_electrons()))
if world.rank == 0:
    par = e[:, electrones - 1:electrones + 1]
    q = len(giros)
    Path(__file__).with_name("salida").joinpath(f"nbse2_bandas_{modo}_{a:.2f}.json").write_text(
        json.dumps({"a": a, "electrones": electrones, "giros": giros.tolist(),
                    "circulo": par[:q].tolist(), "gk": par[q:q + 41].tolist(),
                    "gm": par[q + 41:q + 82].tolist(),
                    "malla": malla, "par_malla": par[q + 82:].tolist()}))
    print(a, electrones, modo, "momentos:", len(k))

"""DFT del contacto carbono-NbSe2: energía e imán a cada altura. El salto y la carga los saca
fragmentos.py de las densidades que se guardan aquí.

    mpiexec -n 4 gpaw python contacto_gpaw.py SISTEMA ALTURA [ALTURA...]

SISTEMA es una celda de ``geometrias/`` (grafeno, janus, janus7...); ALTURA, la distancia en Å entre el carbono y el plano de Se.
Reanudable: cada altura es un cálculo aparte y se salta si ya tiene resultado.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from ase.io import read
from ase.parallel import parprint, world
from gpaw import GPAW, FermiDirac

AQUI = Path(__file__).parent
SALIDA = AQUI / "salida"

# --- Método: PBE con orbitales localizados (hacen falta para separar carbono y metal). La
#     dispersión (D3) se suma después, en analiza.py, porque no cambia los electrones. ---
METODO = dict(mode="lcao", basis=os.environ.get("BASE", "dzp"), xc="PBE", h=0.2,
              occupations=FermiDirac(0.02), convergence={"density": 1e-4}, maxiter=300,
              mixer={"backend": "pulay", "beta": 0.03, "nmaxold": 7, "weight": 50.0})
# --- Puntos k: la misma densidad, unos 0.03 1/Å, en las dos celdas ---
MALLA = {"prueba": (4, 4, 1), "grafeno": (3, 3, 1), "janus": (3, 2, 1), "janus7": (2, 2, 1),
         "janus6": (2, 2, 1), "janus5": (2, 2, 1)}


def orbitales(calc, atomos):
    """Índices de los orbitales de base de una lista de átomos."""
    n = [setup.nao for setup in calc.dft.setups]
    inicio = np.cumsum([0, *n])
    return np.concatenate([np.arange(inicio[a], inicio[a + 1]) for a in atomos])


def completa(m):
    """Matriz hermítica entera a partir del triángulo inferior."""
    baja = np.tril(m, -1)
    return baja + baja.conj().T + np.diag(np.diag(m).real)


def calcula(sistema, altura):
    destino = SALIDA / f"{sistema}_{altura:.2f}{os.environ.get('SUFIJO', '')}.json"
    if destino.exists():
        parprint(destino.name, "ya está hecho")
        return
    # --- El carbono se mueve en bloque hasta la altura pedida ---
    atoms = read(AQUI / "geometrias" / f"{sistema}.extxyz")
    s = np.array(atoms.get_chemical_symbols())
    carbono = (s == "C") | (s == "H")
    atoms.positions[carbono, 2] = atoms.positions[s == "Se", 2].max() + altura
    m0 = atoms.arrays.pop("m0")
    con_iman = np.abs(m0).max() > 0.01
    if con_iman:
        atoms.set_initial_magnetic_moments(1.5 * m0)
    # --- Densidad y energía ---
    guardado = destino.with_suffix(".gpw")
    if guardado.exists():
        calc = GPAW(str(guardado), txt=None)
        energia = calc.get_potential_energy()
    else:
        atoms.calc = calc = GPAW(**METODO, kpts=MALLA[sistema], spinpol=con_iman,
                                 txt=str(destino.with_suffix(".txt")))
        energia = atoms.get_potential_energy()
        calc.write(str(guardado))
    momentos = calc.get_magnetic_moments() if con_iman else np.zeros(len(atoms))
    datos = {"sistema": sistema, "altura": altura, "energia": energia,
             "fermi": calc.get_fermi_level(),
             "momento": float(calc.get_magnetic_moment()) if con_iman else 0.0,
             "momento_carbono": float(momentos[carbono].sum()), "momentos": momentos.tolist()}
    if world.rank == 0:
        destino.write_text(json.dumps(datos))
    parprint(destino.name, f"E={energia:.3f} eV  m(carbono)={datos['momento_carbono']:.2f} μB")


if __name__ == "__main__":
    SALIDA.mkdir(exist_ok=True)
    for h in sys.argv[2:]:
        calcula(sys.argv[1], float(h))

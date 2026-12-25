"""DFT de las cintas aisladas: ¿son magnéticas como dice el modelo de Hubbard?

Sirve para sustituir dos supuestos del modelo: t y U de la cinta Janus, y la energía de sitio
de N y B. Se ejecuta con GPAW (``herramientas/instalar_gpaw.sh``)::

    mpiexec -n 4 gpaw python cintas_gpaw.py janus4 zz4 zz3N zz3NB

Reanudable: salta lo que ya tiene resultado. Escribe ``NOMBRE.json`` y ``NOMBRE.gpw``.
"""

import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read
from ase.optimize import BFGS
from ase.parallel import parprint, world
from gpaw import GPAW, FermiDirac

AQUI = Path(__file__).parent
SALIDA = AQUI / "salida"

# --- Método: PBE, base dzp, malla de 0.2 Å. El ancho de Fermi es pequeño porque el
#     magnetismo de borde se apaga con una temperatura electrónica alta. ---
METODO = dict(mode="lcao", basis="dzp", xc="PBE", h=0.2, occupations=FermiDirac(0.02),
              convergence={"density": 1e-5}, maxiter=400)


def calcula(nombre: str) -> None:
    destino = SALIDA / f"{nombre}.json"
    if destino.exists():
        parprint(nombre, "ya está hecho")
        return
    # --- Geometría de partida: la misma del modelo (la escribe geometrias.py) ---
    atoms = read(AQUI / "geometrias" / f"{nombre}.extxyz")
    atoms.pbc = (True, False, False)
    atoms.center(vacuum=5.0, axis=(1, 2))
    # --- Imán inicial: los momentos del modelo, exagerados para no caer en el estado sin imán ---
    m0 = atoms.arrays.pop("m0")
    atoms.set_initial_magnetic_moments(2 * m0 + 0.02)
    k = max(4, int(round(60 / atoms.cell[0, 0])))
    # --- Relajación de los átomos ---
    atoms.calc = GPAW(**METODO, kpts=(k, 1, 1), spinpol=True, txt=str(SALIDA / f"{nombre}.txt"))
    BFGS(atoms, logfile=str(SALIDA / f"{nombre}.log")).run(fmax=0.05, steps=60)
    energia = atoms.get_potential_energy()
    momento, por_atomo = atoms.get_magnetic_moment(), atoms.get_magnetic_moments()
    fermi = atoms.calc.get_fermi_level()
    # --- Bandas a lo largo de la cinta, por espín ---
    kx = np.linspace(0, 0.5, 41)
    bs = atoms.calc.fixed_density(kpts=np.c_[kx, 0 * kx, 0 * kx], symmetry="off",
                                  txt=str(SALIDA / f"{nombre}_bandas.txt"))
    bandas = [[bs.get_eigenvalues(kpt=i, spin=s).tolist() for i in range(len(kx))] for s in (0, 1)]
    # --- La misma cinta sin imán: la diferencia de energía dice si el imán es estable ---
    copia = atoms.copy()
    copia.set_initial_magnetic_moments(None)
    copia.calc = GPAW(**METODO, kpts=(k, 1, 1), spinpol=False,
                      txt=str(SALIDA / f"{nombre}_sin.txt"))
    sin_iman = copia.get_potential_energy()
    if world.rank == 0:
        destino.write_text(json.dumps({
            "nombre": nombre, "energia": energia, "energia_sin_iman": sin_iman,
            "momento": momento, "momentos": por_atomo.tolist(), "fermi": fermi,
            "kx": (2 * kx * np.pi).tolist(), "bandas": bandas,
            "simbolos": atoms.get_chemical_symbols(), "posiciones": atoms.positions.tolist(),
            "largo": float(atoms.cell[0, 0])}))
    parprint(nombre, f"m={momento:.3f} μB  E(imán)-E(sin)={1e3 * (energia - sin_iman):.1f} meV")


if __name__ == "__main__":
    SALIDA.mkdir(exist_ok=True)
    for nombre in sys.argv[1:]:
        calcula(nombre)

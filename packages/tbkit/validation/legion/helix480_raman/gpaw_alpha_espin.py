"""α estático en el plano con espín libre (spin-polarized), para un modo de L5 (pentágono 1378).

El pentágono dopado tiene número impar de electrones (1917): spin-paired, la banda 958 queda
semillena en E_F, que no es el estado fundamental de un radical. Aquí se repite el mismo cálculo
que gpaw_alpha.py con spinpol=True y el resto de ajustes importados de allí (idénticos: LCAO dzp,
PBE, h 0.2, k (1,1,2), Fermi-Dirac 0.01 eV, campo 0.005 V/Å, mismas geometrías y celda). Se
corre dentro de la carpeta del dopante:

    python ../gpaw_alpha_espin.py mode_1378

Momento inicial: 1 μB repartido por igual entre los átomos del anillo de cinco que contiene el
N (0.2 cada uno); el momento total queda libre (sin fixmagmom). Seis SCF (± desplazamiento ×
campo 0, x, y); el −s parte de la densidad convergida de +s, como en L5.

Escribe mode_KKKK_espin.json, reanudable por SCF. Por cada SCF: dipolo, energía, momento total
y autovalores ↑/↓ con ocupación de las bandas 940-979 en el k irreducible, y E_F.
"""
# --- Módulos ---------------------------------------------------------------------------
import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read
from gpaw import GPAW

# Ajustes de L5 importados de gpaw_alpha.py (misma carpeta), aunque `gpaw python` no ponga la
# carpeta del guion en sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpaw_alpha import SETTINGS, field_of  # noqa: E402

# --- Ajustes propios: espín y momento inicial ---------------------------------------------
BANDAS = range(940, 980)
MOMENTO_INICIAL = 1.0      # μB en total, repartido en el anillo de cinco con el N
ANILLO_DIST = 1.75         # Å: enlaces C-N/C-C del anillo


# --- Anillo de cinco que contiene el N (sin depender de tbkit) ------------------------------
def anillo_de_n(atoms):
    pos = atoms.positions
    n = int(np.nonzero(np.array(atoms.get_chemical_symbols()) == "N")[0][0])
    vec = {}
    for i in range(len(atoms)):
        d = np.linalg.norm(pos - pos[i], axis=1)
        vec[i] = set(np.nonzero((d > 0.1) & (d < ANILLO_DIST))[0].tolist())
    # Caminos simples de 5 átomos que vuelven al N.
    for a in vec[n]:
        for b in vec[a] - {n}:
            for c in vec[b] - {n, a}:
                for d in vec[c] - {n, a, b}:
                    if n in vec[d]:
                        return sorted([n, a, b, c, d])
    raise RuntimeError("no se encontró un anillo de cinco con el N")


# --- Lo que se guarda de cada SCF -----------------------------------------------------------
def resultado(atoms):
    calc = atoms.calc
    fila = {"dipolo": [float(x) for x in calc.get_dipole_moment()],
            "energia_eV": float(atoms.get_potential_energy()),  # extrapolada a kT → 0
            "energia_libre_eV": float(atoms.get_potential_energy(force_consistent=True)),
            "momento_total": float(calc.get_magnetic_moment()),
            "E_F": float(np.ravel(calc.get_fermi_level())[0])}
    for s, nombre in ((0, "arriba"), (1, "abajo")):
        e = calc.get_eigenvalues(kpt=0, spin=s)
        f = calc.get_occupation_numbers(kpt=0, spin=s)
        fila[nombre] = [[b, float(e[b]), float(f[b])] for b in BANDAS]
    return fila


# --- Un modo: para cada campo, +s desde cero y −s desde la densidad de +s -------------------
def run(mode):
    out = Path(f"{mode}_espin.json")
    data = json.loads(out.read_text()) if out.exists() else {}
    for tag in ("0", "x", "y"):
        atoms = None
        for geom in ("p", "m"):
            key = f"{geom}_{tag}"
            if key in data:
                continue
            new = read(f"{mode}_{geom}.extxyz")
            if atoms is None:
                # Primer SCF de este campo (o reanudación): calculador nuevo con momento inicial.
                atoms = new
                anillo = anillo_de_n(atoms)
                magmoms = np.zeros(len(atoms))
                magmoms[anillo] = MOMENTO_INICIAL / len(anillo)
                atoms.set_initial_magnetic_moments(magmoms)
                data.setdefault("anillo_momento_inicial", anillo)
                atoms.calc = GPAW(txt=f"{mode}_espin_{key}.txt", external=field_of(tag),
                                  spinpol=True, **SETTINGS)
            else:
                # Mismo calculador y campo, átomos movidos: parte de la densidad anterior.
                atoms.calc.set(txt=f"{mode}_espin_{key}.txt")
                atoms.set_positions(new.positions)
            data[key] = resultado(atoms)
            out.write_text(json.dumps(data))
            print(mode, key, data[key]["dipolo"], "M =", data[key]["momento_total"], flush=True)


if __name__ == "__main__":
    run(sys.argv[1])

"""α estático en el plano de la hélice dopada en geometrías desplazadas a lo largo de un modo
(L5). Se corre dentro de la carpeta del dopante:

    python ../gpaw_alpha.py mode_KKKK      # mode_KKKK_p/m.extxyz: dipolo con E = 0, E x, E y

LCAO dzp, PBE, h 0.2 Å, k (1,1,2) como la malla de tbkit, Fermi-Dirac 0.01 eV (gap PBE de la
hélice ~0.5 eV). La celda solo es periódica a lo largo del eje (neutra: GPAW admite bordes
mixtos), así que un campo constante en x o y está bien definido y el dipolo en x, y también.

Seis SCF por modo (± desplazamiento × sin campo, campo x, campo y). Solo el primero parte de
cero: los demás reutilizan la densidad del anterior (cambiar el campo o mover los átomos
0.01 Å apenas la cambia), lo que ahorra la mayor parte de las iteraciones. Si esa
reutilización falla con la versión de GPAW instalada, se rehace desde cero. Cada dipolo se
guarda en cuanto converge (mode_KKKK.json), así que un corte solo repite el SCF en curso.
"""
# --- Módulos ---------------------------------------------------------------------------
import json
import sys
from pathlib import Path

from ase.io import read
from gpaw import GPAW, FermiDirac
from gpaw.external import ConstantElectricField

# --- Ajustes del cálculo -----------------------------------------------------------------
FIELD = 0.005              # V/Å: con un gap de ~0.5 eV, cae ~0.2 V a lo ancho de la hélice
SETTINGS = dict(mode="lcao", basis="dzp", xc="PBE", h=0.2, kpts=(1, 1, 2),
                occupations=FermiDirac(0.01),
                convergence={"density": 1e-7, "eigenstates": 1e-10})
DIRECTIONS = {"0": [1, 0, 0], "x": [1, 0, 0], "y": [0, 1, 0]}
# Orden de los seis SCF: +s con 0, x, y; luego −s con y, x, 0 (cada paso cambia una sola cosa).
ORDER = [("p", "0"), ("p", "x"), ("p", "y"), ("m", "y"), ("m", "x"), ("m", "0")]


def field_of(tag):
    # "0" es un campo nulo del mismo tipo, para poder cambiarlo con set() como los otros.
    return ConstantElectricField(0.0 if tag == "0" else FIELD, DIRECTIONS[tag])


# --- Un modo: los seis dipolos, reutilizando la densidad entre SCF ---------------------------
def run(mode):
    out = Path(f"{mode}.json")
    data = json.loads(out.read_text()) if out.exists() else {}
    atoms = calc = None
    for geom, tag in ORDER:
        key = f"{geom}_{tag}"
        if key in data:
            continue
        new = read(f"{mode}_{geom}.extxyz")
        txt = f"{mode}_{key}.txt"
        try:
            if calc is None:
                raise RuntimeError("primer SCF")
            # Reutiliza: mismos átomos con las posiciones nuevas y el campo nuevo.
            atoms.set_positions(new.positions)
            calc.set(external=field_of(tag), txt=txt)
        except Exception as error:
            if calc is not None:
                print(f"{key}: no se pudo reutilizar la densidad ({error}); desde cero",
                      flush=True)
            atoms = new
            calc = GPAW(txt=txt, external=field_of(tag), **SETTINGS)
            atoms.calc = calc
        atoms.get_potential_energy()
        data[key] = [float(x) for x in calc.get_dipole_moment()]
        out.write_text(json.dumps(data))
        print(mode, key, data[key], flush=True)


if __name__ == "__main__":
    run(sys.argv[1])

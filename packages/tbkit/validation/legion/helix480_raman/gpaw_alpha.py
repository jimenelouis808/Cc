"""α estático en el plano de la hélice dopada en geometrías desplazadas a lo largo de un modo
(L5). Se corre dentro de la carpeta del dopante:

    python ../gpaw_alpha.py mode_KKKK      # mode_KKKK_p/m.extxyz: dipolo con E = 0, E x, E y

LCAO dzp, PBE, h 0.2 Å, k (1,1,2) como la malla de tbkit, Fermi-Dirac 0.01 eV (gap PBE de la
hélice ~0.5 eV). La celda solo es periódica a lo largo del eje (neutra: GPAW admite bordes
mixtos), así que un campo constante en x o y está bien definido y el dipolo en x, y también.

Seis SCF por modo (± desplazamiento × sin campo, campo x, campo y), con un calculador por
campo: el SCF en −s parte de la densidad convergida en +s (mover los átomos ≤ 0.01 Å apenas
la cambia). Cambiar el campo con set() no sirve para eso: GPAW 26 descarta la densidad
(medido: mismas iteraciones y el mismo dipolo, bit a bit, que desde cero). Cada dipolo se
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


def field_of(tag):
    # "0" es un campo nulo del mismo tipo que los otros dos (mismo hamiltoniano).
    return ConstantElectricField(0.0 if tag == "0" else FIELD, DIRECTIONS[tag])


# --- Un modo: para cada campo, +s desde cero y −s desde la densidad de +s -------------------
def run(mode):
    out = Path(f"{mode}.json")
    data = json.loads(out.read_text()) if out.exists() else {}
    for tag in ("0", "x", "y"):
        atoms = None
        for geom in ("p", "m"):
            key = f"{geom}_{tag}"
            if key in data:
                continue
            new = read(f"{mode}_{geom}.extxyz")
            if atoms is None:
                # Primer SCF de este campo (o reanudación): calculador nuevo, desde cero.
                atoms = new
                atoms.calc = GPAW(txt=f"{mode}_{key}.txt", external=field_of(tag),
                                  **SETTINGS)
            else:
                # Mismo calculador y campo, átomos movidos: parte de la densidad anterior.
                atoms.calc.set(txt=f"{mode}_{key}.txt")
                atoms.set_positions(new.positions)
            atoms.get_potential_energy()
            data[key] = [float(x) for x in atoms.calc.get_dipole_moment()]
            out.write_text(json.dumps(data))
            print(mode, key, data[key], flush=True)


if __name__ == "__main__":
    run(sys.argv[1])

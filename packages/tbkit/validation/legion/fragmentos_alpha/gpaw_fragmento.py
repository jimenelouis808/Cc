"""Fase 3, F3-2: α y dα/dQ de fragmentos moleculares con GPAW en dos bases.

Separa el error de la referencia (base) del de tbkit, con el protocolo de la hélice: las
geometrías x0 ± s·L de los modos elegidos (fragmentos_f3.py de tbkit, con la predicción de tbkit
ya guardada y su hash) y α por campo finito (E = 0, E x, E y, E z). Molécula aislada: rejilla con
borde cero (sin celda periódica), así que el tensor completo está definido.

Bases:
  dzp   LCAO dzp, la de la hélice (h 0.2 Å);
  fd    rejilla real (modo FD, h 0.18 Å): la base completa, sin el truncado de la LCAO;
  fd15  la misma rejilla FD con h 0.15 Å (≈1.7× puntos), resto idéntico: si α y dα/dQ no
        cambian entre 0.18 y 0.15, FD es la referencia convergida y dzp − FD el error de base;
  tzp   LCAO tzp, solo si GPAW la tiene instalada (si no, se salta y se dice). Fuera de la cola
        de la fase 3 (22-dic): generada con los ajustes por defecto (energy shift 0.1 eV, sin d
        extra, radios de la dzp) no toca la cola de los orbitales, que es el error de α.

    python gpaw_fragmento.py NOMBRE BASE      # dentro de validation/legion/fragmentos_alpha
Escribe NOMBRE/gpaw_BASE.json (dipolos por modo, geometría y campo; reanudable por SCF).
"""
# --- Módulos ---------------------------------------------------------------------------
import json
import sys
from pathlib import Path

from ase.io import read
from gpaw import GPAW, FermiDirac
from gpaw.external import ConstantElectricField

# --- Ajustes: los de la hélice salvo lo que la molécula aislada permite ---------------------
FIELD = 0.005
COMUN = dict(xc="PBE", occupations=FermiDirac(0.01),
             convergence={"density": 1e-7, "eigenstates": 1e-10})
BASES = {"dzp": dict(mode="lcao", basis="dzp", h=0.2),
         "tzp": dict(mode="lcao", basis="tzp", h=0.2),
         "fd": dict(mode="fd", h=0.18),
         "fd15": dict(mode="fd", h=0.15)}
DIRECCIONES = {"0": [1, 0, 0], "x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]}


def campo(tag):
    return ConstantElectricField(0.0 if tag == "0" else FIELD, DIRECCIONES[tag])


# --- Un fragmento en una base: cada modo, cada campo, +s desde cero y −s desde su densidad ---
def run(nombre, base):
    carpeta = Path(nombre)
    out = carpeta / f"gpaw_{base}.json"
    data = json.loads(out.read_text()) if out.exists() else {"base": base, "campo": FIELD}
    modos = json.loads((carpeta / "modes.json").read_text())["modes"]
    for m in modos:
        mode = f"mode_{m['mode']:04d}"
        for tag in DIRECCIONES:
            atoms = None
            for g in ("p", "m"):
                key = f"{mode}_{g}_{tag}"
                if key in data:
                    continue
                new = read(carpeta / f"{mode}_{g}.extxyz")
                if atoms is None:
                    atoms = new
                    atoms.pbc = False
                    atoms.calc = GPAW(txt=str(carpeta / f"gpaw_{base}_{key}.txt"),
                                      external=campo(tag), **COMUN, **BASES[base])
                else:
                    atoms.calc.set(txt=str(carpeta / f"gpaw_{base}_{key}.txt"))
                    atoms.set_positions(new.positions)
                atoms.get_potential_energy()
                data[key] = [float(x) for x in atoms.calc.get_dipole_moment()]
                out.write_text(json.dumps(data))
                print(nombre, base, key, data[key], flush=True)


if __name__ == "__main__":
    nombre, base = sys.argv[1], sys.argv[2]
    try:
        run(nombre, base)
    except Exception as error:                 # tzp sin instalar: se dice y se sigue
        if base == "tzp":
            print(f"{nombre}: base tzp no disponible ({error}); se salta", flush=True)
        else:
            raise

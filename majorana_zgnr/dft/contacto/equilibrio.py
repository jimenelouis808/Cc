"""Distancia de equilibrio carbono-NbSe2: PBE, dispersión D3(BJ) y contrapeso.

    python equilibrio.py      (en el entorno de GPAW, con dftd3)

Energía de unión por átomo de C en cada altura y mínimo de la parábola por los tres puntos.
"""

import json

import numpy as np
from ase.io import read
from contacto_gpaw import AQUI, SALIDA
from dftd3.ase import DFTD3

ALTURAS = (3.3, 3.5, 3.7)


def dispersion(atoms):
    """Energía D3(BJ) con los parámetros de PBE, en eV."""
    copia = atoms.copy()
    copia.calc = DFTD3(method="PBE", damping="d3bj")
    return copia.get_potential_energy()


for sistema in ("grafeno", "janus"):
    atoms = read(AQUI / "geometrias" / f"{sistema}.extxyz")
    s = np.array(atoms.get_chemical_symbols())
    c, n = (s == "C") | (s == "H"), (s == "C").sum()
    sin, con = [], []
    for h in ALTURAS:
        atoms.positions[c, 2] = atoms.positions[s == "Se", 2].max() + h
        d3 = dispersion(atoms) - dispersion(atoms[c]) - dispersion(atoms[~c])
        pbe = json.loads((SALIDA / f"{sistema}_{h:.2f}.json").read_text())["energia"]
        sin.append(1e3 * (pbe + d3) / n)
        partes = [SALIDA / f"contrapeso_{sistema}_{h:.2f}_{q}.json" for q in ("metal", "carbono")]
        if all(p.exists() for p in partes):
            solas = sum(json.loads(p.read_text())["energia"] for p in partes)
            con.append(1e3 * (pbe - solas + d3) / n)
            print(f"{sistema} {h}: PBE corregido {1e3 * (pbe - solas) / n:+.1f}, D3 "
                  f"{1e3 * d3 / n:+.1f}, unión {con[-1]:+.1f} meV por C")
    for nombre, e in (("sin corregir", sin), ("con contrapeso", con)):
        if len(e) == 3:
            p = np.polyfit(ALTURAS, e, 2)
            print(f"{sistema} {nombre}: equilibrio a {-p[1] / 2 / p[0]:.2f} Å")

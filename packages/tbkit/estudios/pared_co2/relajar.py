"""Relax the CO2-screening walls with tbkit's SCC model and write their charges.

    python relajar.py limpias [--kpts 1] [--workers 2]
    python relajar.py candidatos [--kpts 1] [--workers 4] [--radio 6.0]
    python relajar.py cargas [--kpts 2] [--workers 4]

The structures come as files from carbonforge (``cribado_CO2/pared/estructuras``,
``funcionalizar.py``); tbkit reads them and writes its own files here, and carbonforge reads
those back. No package imports the other.

* ``limpias``: the two bare walls (C168 primitive cell, Goldberg P GC(2,0) cubic cell), fully
  relaxed at fixed cell. The catalogue geometry comes from a valence force field and is not a
  minimum of this model (max force 1.3 eV/A on Goldberg P).
* ``candidatos``: each decorated candidate, rebuilt by carbonforge on the relaxed bare wall,
  relaxed with only the atoms within ``--radio`` of the modification free. Candidates of the
  same wall and chemistry have the same composition, so their energies rank the sites.
* ``cargas``: a single point with a ``--kpts`` mesh on every relaxed structure: total energy,
  Mulliken charges of the self-consistent solution (``initial_charges`` of the extxyz) and
  the rank of each candidate within its chemistry.

Model: ``xu_chnob`` (Xu's carbon with the H, N, O and B extensions, self-consistent charges;
README). Mulliken charges of a minimal basis are not electrostatic-potential charges: they are
checked against GPAW before any GCMC uses them (``docs`` of the study).
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from ase.constraints import FixAtoms
from ase.io import read, write
from ase.optimize import FIRE

from tbkit.calculator import TBCalculator
from tbkit.params import load_parameters

# --- Rutas y ajustes: estructuras de carbonforge, salida aquí, modelo TB y fuerza máxima --
HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[2] / "carbonforge" / "cribado_CO2" / "pared" / "estructuras"
OUT = HERE / "relajadas"
MODEL = "xu_chnob"
FMAX = 0.05


# --- Relajar una estructura (se salta si ya está relajada) -------------------------------
def _relax(args) -> dict:
    path, kpts, radius, steps = args
    atoms = read(path)
    atoms.pbc = True
    name = path.stem
    target = OUT / f"{name}.extxyz"
    if target.exists():
        return {"nombre": name, "saltado": True}
    free = None
    if radius:
        # Free: the modification (atoms not in the bare wall, heteroatoms, and the anchor
        # site) and everything within ``radius`` of it.
        marks = [i for i, s in enumerate(atoms.get_chemical_symbols()) if s != "C"]
        anchor = atoms.info.get("ancla_nueva")
        marks += list(np.atleast_1d(anchor)) if anchor is not None else []
        d = atoms.get_all_distances(mic=True)[marks].min(axis=0)
        free = d <= radius
        atoms.set_constraint(FixAtoms(mask=~free))
    # Relaja con FIRE hasta FMAX y guarda la geometría con su energía y si convergió.
    atoms.calc = TBCalculator(load_parameters(MODEL), kpts=kpts)
    t0 = time.time()
    opt = FIRE(atoms, logfile=str(OUT / f"{name}.log"))
    converged = opt.run(fmax=FMAX, steps=steps)
    energy = float(atoms.get_potential_energy())
    atoms.info.update({"energia_tb_eV": energy, "modelo": MODEL, "kpts_relax": kpts,
                       "convergida": bool(converged), "pasos": opt.get_number_of_steps(),
                       "libres": int(free.sum()) if free is not None else len(atoms)})
    atoms.set_constraint()
    write(target, atoms)
    row = {"nombre": name, "energia_eV": energy, "convergida": bool(converged),
           "pasos": opt.get_number_of_steps(), "segundos": round(time.time() - t0)}
    print(json.dumps(row), flush=True)
    return row


# --- Punto simple sobre una estructura relajada: energía y cargas de Mulliken -------------
def _charges(args) -> dict:
    path, kpts = args
    atoms = read(path)
    atoms.pbc = True
    atoms.calc = TBCalculator(load_parameters(MODEL), kpts=kpts)
    energy = float(atoms.get_potential_energy())
    q = np.asarray(atoms.get_charges())
    info = dict(atoms.info)
    # Guarda la estructura con las cargas en initial_charges (carbonforge las lee de ahí)
    # y devuelve un resumen: carga total, por elemento y la mayor en valor absoluto.
    out = atoms.copy()
    out.calc = None
    out.set_initial_charges(q)
    out.info.update({"energia_tb_eV": energy, "kpts_cargas": kpts,
                     "cargas": "Mulliken SCC, tbkit " + MODEL})
    write(OUT / "cargas" / path.name, out)
    hetero = {s: round(float(q[[i for i, x in enumerate(atoms.get_chemical_symbols())
                                 if x == s]].sum()), 4)
              for s in sorted(set(atoms.get_chemical_symbols()))}
    return {"nombre": path.stem, "marco": info.get("marco"), "quimica": info.get("quimica"),
            "clase": info.get("clase"), "energia_eV": energy, "carga_total": float(q.sum()),
            "carga_por_elemento": hetero, "q_max": float(np.abs(q).max())}


# --- Programa principal: limpias, candidatos o cargas --------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("modo", choices=("limpias", "candidatos", "cargas"))
    parser.add_argument("--kpts", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--radio", type=float, default=6.0)
    parser.add_argument("--pasos", type=int, default=600)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    # cargas: un punto simple por estructura en paralelo; luego la energía de cada candidato
    # relativa al mejor de su misma química y pared, en cargas.json y en pantalla.
    if args.modo == "cargas":
        (OUT / "cargas").mkdir(exist_ok=True)
        paths = sorted(OUT.glob("*.extxyz"))
        with ProcessPoolExecutor(args.workers) as pool:
            rows = list(pool.map(_charges, [(p, args.kpts or 2) for p in paths]))
        for chem_rows in _by_chemistry(rows).values():
            e0 = min(r["energia_eV"] for r in chem_rows)
            for r in chem_rows:
                r["relativa_eV"] = r["energia_eV"] - e0
        (HERE / "cargas.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
        for r in sorted(rows, key=lambda r: (r["marco"] or "", r["quimica"] or "",
                                             r.get("relativa_eV", 0))):
            print(f"{r['nombre']:34s} {r.get('relativa_eV', 0):7.3f} eV  "
                  f"Q {r['carga_total']:+.4f}  {r['carga_por_elemento']}")
        return
    # limpias: las paredes desnudas, todos los átomos libres. candidatos: las decoradas, solo
    # los átomos cerca de la modificación libres. Todas en paralelo con «workers» procesos.
    if args.modo == "limpias":
        paths = sorted(SOURCE.glob("*_limpia.extxyz"))
        jobs = [(p, args.kpts or 1, 0.0, args.pasos) for p in paths]
    else:
        paths = sorted(p for p in SOURCE.glob("*.extxyz") if "limpia" not in p.name)
        jobs = [(p, args.kpts or 1, args.radio, args.pasos) for p in paths]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(_relax, jobs))


# Agrupa los candidatos por (pared, química): solo dentro de un grupo se comparan energías.
def _by_chemistry(rows):
    out = {}
    for r in rows:
        if r["quimica"]:
            out.setdefault((r["marco"], r["quimica"]), []).append(r)
    return out


if __name__ == "__main__":
    main()

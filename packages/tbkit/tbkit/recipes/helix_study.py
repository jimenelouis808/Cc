"""The 480-atom armchair helix of the article: pristine and doped, with its screw symmetry.

Run from packages/tbkit (each step resumable, files in out/helix480/<name>/)::

    python -m tbkit.recipes.helix_study relax   pristine
    python -m tbkit.recipes.helix_study hessian pristine [--part r/n]

The structure is ``recipes/data/helix480_p8.219.extxyz``: 480 C, (5,5) armchair arms, ten
knees a turn, every pentagon and heptagon ringed by hexagons, period 8.219 Å so that the
turns sit 3.405 Å apart. The model has no van der Waals, so that period is a choice
(graphite's contact distance), not a minimum: the cell is held fixed.

Model ``xu_chn`` with SCC for every structure (on pure carbon it is Xu plus charges; at
the Xu geometry the charges move forces by up to 0.12 eV/Å, so the pristine reference
is relaxed again the same way the doped ones will be). k: two points along the axis;
four give the same energy and forces to 1 meV and 1 meV/Å (gap 0.35 eV).

Screw symmetry (``tbkit.screw``): the helix maps onto itself by a 36° turn with an L/10
shift to 0.16 Å; it is symmetrised (atoms move ≤ 0.09 Å) and relaxed with ``FixScrew``,
so it stays exactly symmetric. The pristine Hessian is then built from one atom per orbit
(48 atoms, 288 force calls instead of 2880) with ``screw.expand_rows``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read, write

from ..settings import Param, add_arguments, apply

WORK = Path("out/helix480")
STRUCTURE = Path(__file__).with_name("data") / "helix480_p8.219.extxyz"
ORDER = 10
MODEL = "xu_chn"
KZ = 2
KT = 0.05
FMAX = 0.02
DELTA = 0.005

PARAMS = [
    Param("MODEL", "modelo de TB", "", "xu_chn: C, H y N con SCC; en carbono es Xu + cargas",
          "cálculo"),
    Param("KZ", "puntos k a lo largo del eje", "", "2 y 4 dan la misma energía y fuerzas "
          "(gap 0,35 eV)", "convergencia"),
    Param("KT", "temperatura electrónica", "eV", "la de la coil de 204 átomos", "cálculo"),
    Param("FMAX", "fuerza máxima al relajar", "eV/Å", "la de la coil de 204 átomos",
          "convergencia"),
    Param("DELTA", "desplazamiento de las diferencias finitas", "Å",
          "el de doped_raman", "convergencia"),
    Param("ORDER", "orden del tornillo (rodillas por vuelta)", "", "10 rodillas por período",
          "cálculo"),
]


def _calc():
    from ..calculator import TBCalculator
    from ..params import load_parameters

    return TBCalculator(load_parameters(MODEL), kpts=(1, 1, KZ), kT=KT)


def folder(name: str) -> Path:
    path = WORK / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def screw_of(atoms):
    from .. import screw as S

    return S.find(atoms, ORDER)


def relaxed(name: str = "pristine"):
    """The pristine helix symmetrised and relaxed with the screw held (resumes from its
    trajectory)."""
    from ase.optimize import BFGS

    from .. import screw as S

    path = folder(name) / "relaxed.extxyz"
    if path.exists():
        return read(path)
    if name != "pristine":
        raise ValueError("Solo la hélice sin dopar se relaja con el tornillo.")
    trajectory = folder(name) / "relax.traj"
    start = read(STRUCTURE)
    if trajectory.exists() and trajectory.stat().st_size > 0:
        try:
            start = read(trajectory, -1)
        except Exception:                                   # truncated by a restart
            pass
    atoms, screw = S.symmetrize(start, ORDER)
    moved = float(np.abs(atoms.positions - start.positions).max())
    atoms.set_constraint(S.FixScrew(S.find(atoms, ORDER), float(atoms.cell[2, 2])))
    atoms.calc = _calc()
    opt = BFGS(atoms, logfile=str(folder(name) / "relax.log"), trajectory=str(trajectory),
               append_trajectory=True)
    converged = bool(opt.run(fmax=FMAX, steps=400))
    energy = float(atoms.get_potential_energy())
    fmax = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
    atoms.set_constraint()
    atoms.calc = None
    write(path, atoms)
    (folder(name) / "relax.json").write_text(json.dumps({
        "converged": converged, "steps": opt.get_number_of_steps(), "energy_eV": energy,
        "fmax_eV_A": fmax, "start_screw_deviation_A": screw.deviation,
        "symmetrise_moved_A": moved, "final_screw_deviation_A": S.find(atoms, ORDER).deviation,
        "model": MODEL, "kz": KZ, "kT_eV": KT}, indent=1))
    return atoms


def hessian(name: str = "pristine", part=(0, 1)):
    """Pristine Hessian from one atom per screw orbit (None while parts are missing)."""
    from .. import screw as S
    from ..modes import hessian_rows

    atoms = relaxed(name)
    screw = screw_of(atoms)
    reps = screw.representatives()
    rows = hessian_rows(atoms, _calc, folder(name) / "fd", reps, DELTA, part)
    if rows is None:
        return None
    full = S.expand_rows(screw, reps, rows)
    np.save(folder(name) / "hessian.npy", full)
    return full


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("relax", "hessian"))
    parser.add_argument("name", nargs="?", default="pristine")
    parser.add_argument("--part", default="0/1", help="r/n: esta parte de n procesos")
    add_arguments(parser)
    args = parser.parse_args(argv)
    apply(sys.modules[__name__], args, record=WORK)
    part = tuple(int(x) for x in args.part.split("/"))
    if args.step == "relax":
        relaxed(args.name)
        print(json.loads((folder(args.name) / "relax.json").read_text()))
    elif args.step == "hessian":
        h = hessian(args.name, part)
        print("hessiana", "completa" if h is not None else "parcial (faltan partes)")


if __name__ == "__main__":
    main()

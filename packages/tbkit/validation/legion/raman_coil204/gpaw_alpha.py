"""Static in-plane α of the coil at displaced geometries (written by
tbkit.recipes.coil_raman_check).

    python gpaw_alpha.py run NAME      # NAME.extxyz: dipole at E = 0, E x, E y (resumable)
    python gpaw_alpha.py run all       # every NAME.extxyz here

LCAO dzp, PBE, h 0.2 Å, k (1,1,4) like tbkit's mesh, Fermi-Dirac 0.01 eV (PBE gap 0.22 eV).
The cell stays periodic along z only (neutral: GPAW allows mixed boundaries), so a constant
field across the vacuum (x, y) is well defined and the dipole along x, y is meaningful.
Checked on benzene: in-plane α 10.2 Å³ (dzp; PBE complete basis ~12).
"""
import json
import sys
from pathlib import Path

from ase.io import read
from gpaw import GPAW, FermiDirac
from gpaw.external import ConstantElectricField

HERE = Path(__file__).resolve().parent
FIELD = 0.005
SETTINGS = dict(mode="lcao", basis="dzp", xc="PBE", h=0.2, kpts=(1, 1, 4),
                occupations=FermiDirac(0.01),
                convergence={"density": 1e-7, "eigenstates": 1e-10})
DIRECTIONS = {"0": None, "x": [1, 0, 0], "y": [0, 1, 0]}


def run(name):
    out = HERE / f"{name}.json"
    data = json.loads(out.read_text()) if out.exists() else {}
    for tag, direction in DIRECTIONS.items():
        if tag in data:
            continue
        atoms = read(HERE / f"{name}.extxyz")
        extra = {} if direction is None else {"external": ConstantElectricField(FIELD, direction)}
        atoms.calc = GPAW(txt=str(HERE / f"{name}_{tag}.txt"), **SETTINGS, **extra)
        atoms.get_potential_energy()
        data[tag] = [float(x) for x in atoms.calc.get_dipole_moment()]
        out.write_text(json.dumps(data))
        print(name, tag, data[tag], flush=True)


if __name__ == "__main__":
    names = [sys.argv[2]] if sys.argv[2] != "all" else sorted(
        p.stem for p in HERE.glob("mode_*.extxyz"))
    for n in names:
        run(n)

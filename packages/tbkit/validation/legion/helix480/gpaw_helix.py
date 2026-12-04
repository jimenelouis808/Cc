"""GPAW reference for the 480-atom helix (written by tbkit.recipes.helix_study).

    python gpaw_helix.py ground      # SCF at k (1,1,4): energy, forces, gap; ground.gpw
    python gpaw_helix.py bands       # non-self-consistent bands Γ→Z (21 points)

LCAO dzp, PBE, h 0.2 Å, Fermi-Dirac 0.05 eV, non-periodic across the axis (zero boundary)
and periodic along it. The forces at tbkit's geometry measure how far tbkit's relaxed
structure is from a PBE minimum; the bands and gap check the electronic structure the
resonant Raman rests on (tbkit's gap 0.35 eV; GPAW gave 0.47 eV at the 16.09 Å period).
Every step writes its JSON and is skipped if that JSON exists, so run.sh resumes.
"""
import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read
from gpaw import GPAW, FermiDirac

STRUCTURE = Path(__file__).with_name("structure.extxyz")
SETTINGS = dict(mode="lcao", basis="dzp", xc="PBE", h=0.2, kpts=(1, 1, 4),
                occupations=FermiDirac(0.05), convergence={"density": 1e-5})


def ground():
    if Path("ground.json").exists():
        return
    atoms = read(STRUCTURE)
    atoms.calc = GPAW(txt="ground.txt", **SETTINGS)
    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()
    calc = atoms.calc
    fermi = calc.get_fermi_level()
    eps = np.array([calc.get_eigenvalues(kpt=k) for k in range(len(calc.get_ibz_k_points()))])
    vbm, cbm = eps[eps <= fermi].max(), eps[eps > fermi].min()
    calc.write("ground.gpw")
    norms = np.linalg.norm(forces, axis=1)
    Path("ground.json").write_text(json.dumps({
        "energy_eV": float(energy), "fermi_eV": float(fermi), "gap_eV": float(cbm - vbm),
        "fmax_eV_A": float(norms.max()), "frms_eV_A": float(np.sqrt((norms ** 2).mean())),
        "forces_eV_A": forces.tolist()}, indent=1))


def bands():
    if Path("bands.json").exists():
        return
    line = np.c_[np.zeros(21), np.zeros(21), np.linspace(0, 0.5, 21)]
    calc = GPAW("ground.gpw").fixed_density(kpts=line, symmetry="off", txt="bands.txt")
    fermi = json.loads(Path("ground.json").read_text())["fermi_eV"]
    eps = np.array([calc.get_eigenvalues(kpt=k) for k in range(21)]) - fermi
    occupied, empty = eps[eps <= 0].max(), eps[eps > 0].min()
    Path("bands.json").write_text(json.dumps({
        "gap_eV": float(empty - occupied), "vbm_eV": float(occupied), "cbm_eV": float(empty),
        "bands_eV": eps.tolist()}, indent=1))


if __name__ == "__main__":
    {"ground": ground, "bands": bands}[sys.argv[1]]()

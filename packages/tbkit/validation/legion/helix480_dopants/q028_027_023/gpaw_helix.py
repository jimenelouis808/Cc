"""GPAW reference for the 480-atom helix (written by tbkit.recipes.helix_study).

    python gpaw_helix.py ground      # SCF at k (1,1,4): energy, forces, gap; ground.gpw
    python gpaw_helix.py bands       # non-self-consistent bands Γ→Z (21 points, KCHUNK at a time)

LCAO dzp, PBE, h 0.2 Å, Fermi-Dirac 0.05 eV, non-periodic across the axis (zero boundary)
and periodic along it. The forces at tbkit's geometry measure how far tbkit's relaxed
structure is from a PBE minimum; the bands and gap check the electronic structure the
resonant Raman rests on (tbkit's gap 0.35 eV; GPAW gave 0.47 eV at the 16.09 Å period).
Every step writes its JSON and is skipped if that JSON exists, so run.sh resumes.
"""
# --- Módulos ---------------------------------------------------------------------------
import json
import os
import sys
from pathlib import Path

import numpy as np
from ase.io import read
from gpaw import GPAW, FermiDirac

# --- Ajustes del cálculo -----------------------------------------------------------------
# La geometría es la de tbkit, en la misma carpeta que este script.
STRUCTURE = Path(__file__).with_name("structure.extxyz")
# LCAO con base dzp (orbitales atómicos dobles + polarización), funcional PBE, rejilla de
# 0.2 Å, 4 puntos k a lo largo del eje, ensanchamiento Fermi-Dirac de 0.05 eV y SCF
# convergido cuando la densidad cambia menos de 1e-5 entre iteraciones.
SETTINGS = dict(mode="lcao", basis="dzp", xc="PBE", h=0.2, kpts=(1, 1, 4),
                occupations=FermiDirac(0.05), convergence={"density": 1e-5})


# --- Paso 1: estado base (energía, gap y fuerzas) -----------------------------------------
def ground():
    # SCF, then ground.gpw and scf.json at once (before the forces: an out-of-memory in the
    # forces once lost six hours of SCF), then the forces. A rerun with ground.gpw and no
    # ground.json reads the SCF back and only does the forces.
    # Ya hecho: no se repite.
    if Path("ground.json").exists():
        return
    # SCF ya guardado de una corrida anterior: se lee y solo faltan las fuerzas.
    if Path("ground.gpw").exists() and Path("scf.json").exists():
        calc = GPAW("ground.gpw", txt="ground_forces.txt")
        atoms = calc.get_atoms()
    else:
        # SCF desde cero: la parte cara (horas).
        atoms = read(STRUCTURE)
        atoms.calc = GPAW(txt="ground.txt", **SETTINGS)
        energy = atoms.get_potential_energy()
        calc = atoms.calc
        calc.write("ground.gpw")
        # Gap: banda ocupada más alta (VBM) y vacía más baja (CBM) en los puntos k del SCF.
        fermi = calc.get_fermi_level()
        eps = np.array([calc.get_eigenvalues(kpt=k) for k in range(len(calc.get_ibz_k_points()))])
        vbm, cbm = eps[eps <= fermi].max(), eps[eps > fermi].min()
        Path("scf.json").write_text(json.dumps({
            "energy_eV": float(energy), "fermi_eV": float(fermi), "gap_eV": float(cbm - vbm)},
            indent=1))
    # Fuerzas sobre cada átomo en la geometría de tbkit: si fuese un mínimo de PBE serían ~0.
    forces = atoms.get_forces()
    norms = np.linalg.norm(forces, axis=1)
    Path("ground.json").write_text(json.dumps({
        **json.loads(Path("scf.json").read_text()),
        "fmax_eV_A": float(norms.max()), "frms_eV_A": float(np.sqrt((norms ** 2).mean())),
        "forces_eV_A": forces.tolist()}, indent=1))


# --- Paso 2: bandas a lo largo del eje ----------------------------------------------------
# 21 puntos k de Γ a Z con la densidad del paso 1 fija (sin SCF): da la forma de las
# bandas y el gap en todo el camino, no solo en los 4 puntos del SCF.
NK = 21
CHUNK = int(os.environ.get("KCHUNK", "2"))     # k points per fixed_density call


def bands():
    # Γ→Z in chunks of KCHUNK points (all 21 at once ran out of memory: 30 GB + swap with
    # 2 processes); each chunk leaves bands_part_XX.json, so a rerun resumes, and the parts
    # are joined into bands.json.
    if Path("bands.json").exists():
        return
    # Camino Γ→Z en coordenadas de la red recíproca: (0, 0, 0) → (0, 0, 1/2).
    line = np.c_[np.zeros(NK), np.zeros(NK), np.linspace(0, 0.5, NK)]
    fermi = json.loads(Path("ground.json").read_text())["fermi_eV"]
    parts = []
    for start in range(0, NK, CHUNK):
        part = Path(f"bands_part_{start:02d}.json")
        if not part.exists():
            k = line[start:start + CHUNK]
            calc = GPAW("ground.gpw").fixed_density(kpts=k, symmetry="off",
                                                    txt=f"bands_{start:02d}.txt")
            eps = [calc.get_eigenvalues(kpt=i).tolist() for i in range(len(k))]
            part.write_text(json.dumps(eps))
            del calc
        parts += json.loads(part.read_text())
    # Junta los trozos, mide las energías desde el nivel de Fermi y busca el gap.
    eps = np.array(parts) - fermi
    occupied, empty = eps[eps <= 0].max(), eps[eps > 0].min()
    Path("bands.json").write_text(json.dumps({
        "gap_eV": float(empty - occupied), "vbm_eV": float(occupied), "cbm_eV": float(empty),
        "k_chunk": CHUNK, "bands_eV": eps.tolist()}, indent=1))


# --- Entrada: python gpaw_helix.py ground | bands ----------------------------------------
if __name__ == "__main__":
    {"ground": ground, "bands": bands}[sys.argv[1]]()

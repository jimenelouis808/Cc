"""Estructura electrónica de la hélice 480 dopada: gap, bandas Γ–Z y estados del N cerca de E_F.

Para cada estructura relajada (pristine y el mejor sitio de cada motivo):
  - bandas Γ→Z con las cargas SCC del estado base (helix_study.electronic);
  - peso de cada estado propio de Γ y Z sobre el N (Mulliken), para ver si hay un nivel de
    defecto en el gap y cuánto vive en el N.
Mismo modelo y ajustes que la relajación: xu_chn+SCC, k 2, kT 0.05 eV.

Uso, desde packages/tbkit:  python out/helix480/dopados/electronica.py
"""
import json
from pathlib import Path

import numpy as np
from ase.io import read

from tbkit import scc as scc_module
from tbkit.hamiltonian import System
from tbkit.kpoints import mesh
from tbkit.params import load_parameters
from tbkit.recipes import helix_study as hs

# --- Estructuras a analizar ----------------------------------------------------------------
H = Path("out/helix480")
OUT = H / "dopados" / "electronica"
OUT.mkdir(parents=True, exist_ok=True)
STRUCTURES = {
    "pristine": H / "pristine/relaxed.extxyz",
    "grafitico_g024": H / "screen/graphitic_relax/g024_relaxed.extxyz",
    "amina_a031_h037": H / "screen/amine_relax/a031_h037_relaxed.extxyz",
    "piridinico_p037_038": H / "screen/pyridinic_relax/p037_038_relaxed.extxyz",
    "pentagono_q029_034_030": H / "screen/pentagon_n_relax/q029_034_030_relaxed.extxyz",
}
model = load_parameters("xu_chn")
summary = {}
for name, path in STRUCTURES.items():
    atoms = read(path)
    # --- Bandas y gap (se guarda un JSON por estructura; si existe, se reutiliza) ---------
    el = hs.electronic(name, atoms, OUT / f"{name}_bandas.json")
    # --- Estado base SCC y peso de cada estado sobre los N --------------------------------
    system = System.build(atoms, model)
    kpts, weights = mesh(system, 2)
    res = scc_module.self_consistent(system, kT=0.05, tol=1e-8, kpts=kpts, weights=weights)
    sol = res.solution
    n_atoms = [i for i, s in enumerate(atoms.get_chemical_symbols()) if s == "N"]
    n_orb = [o for a in n_atoms for o in system.basis.of_atom(a)]
    near = []
    for ik in range(len(kpts)):
        eps = sol.energies[0, ik] - sol.fermi
        vec = sol.vectors[0, ik]
        # Peso Mulliken sobre los orbitales del N (con solapamiento S si el modelo lo tiene).
        if sol.overlaps is not None:
            sv = sol.overlaps[ik] @ vec
            w = np.real(np.conj(vec[n_orb]) * sv[n_orb]).sum(axis=0)
        else:
            w = (np.abs(vec[n_orb]) ** 2).sum(axis=0)
        for e, x in zip(eps, w):
            if abs(e) < 1.0:                          # estados a menos de 1 eV de E_F
                near.append({"k": ik, "E_eV": round(float(e), 3), "peso_N": round(float(x), 3)})
    summary[name] = {"gap_eV": el["gap_eV"], "vbm_eV": el["vbm_eV"], "cbm_eV": el["cbm_eV"],
                     "N": n_atoms, "estados_cerca_EF": sorted(near, key=lambda d: d["E_eV"])}
    print(name, "gap", round(el["gap_eV"], 3), flush=True)
(OUT / "resumen.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))

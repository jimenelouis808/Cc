"""Niveles de tbkit cerca de E_F en las geometrías ± de un modo de L5 (estado SCC con kT dado).

Hipótesis para el pentágono 1378 (×20 frente a GPAW): con un número impar de electrones (N
grafítico o en pentágono), un nivel queda semilleno en E_F y, con ensanchamiento, cualquier
otro nivel a menos de unos kT entra en α con un denominador ~kT (término de tipo intrabanda).
Si el modo mueve esos niveles uno respecto de otro, ∂α/∂Q crece al bajar kT (×6 → ×20 de kT
0.05 a 0.01). Aquí se listan los niveles a ±0.15 eV de E_F por k, su ocupación, su peso en el
N y cuánto se mueven entre +s y −s.

Uso, desde packages/tbkit:
    python validation/helix480/scripts/l5_niveles.py DOPANTE MODO KT
Escribe validation/helix480/l5_hilo/niveles/DOPANTE_MODO_ktKT.json.
"""
# --- Módulos ---------------------------------------------------------------------------
import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read

from tbkit.hamiltonian import System
from tbkit.kpoints import mesh
from tbkit.params import load_parameters
from tbkit.scc import self_consistent

# --- Ajustes: los de l5_kt_tbkit.py ----------------------------------------------------------
KZ, VENTANA = 2, 0.15
L5 = Path("validation/legion/helix480_raman")
SALIDA = Path("validation/helix480/l5_hilo/niveles")


# --- Estado SCC de una geometría y sus niveles cerca de E_F ----------------------------------
def niveles(atoms, model, kT):
    system = System.build(atoms, model)
    kpts, weights = mesh(system, KZ)
    sol = self_consistent(system, kT=kT, kpts=kpts, weights=weights).solution
    orb_n = np.array([o.element == "N" for o in system.basis.orbitals])
    filas = []
    for k in range(len(kpts)):
        e = sol.energies[0, k]
        for b in np.nonzero(np.abs(e - sol.fermi) < VENTANA)[0]:
            c = sol.vectors[0, k, :, b]
            filas.append({"k": k, "banda": int(b), "e_menos_EF": float(e[b] - sol.fermi),
                          "ocupacion": float(sol.occupations[0, k, b]),
                          "peso_N": float((np.abs(c[orb_n]) ** 2).sum() / (np.abs(c) ** 2).sum())})
    return {"electrones": float(sol.electrons), "E_F": float(sol.fermi), "niveles": filas}


# --- Programa: + y −, y el desplazamiento de cada nivel -----------------------------------------
if __name__ == "__main__":
    dop, modo, kT = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    SALIDA.mkdir(parents=True, exist_ok=True)
    model = load_parameters("xu_chn")
    res = {"kT_eV": kT, "kz": KZ}
    for g in ("p", "m"):
        res[g] = niveles(read(L5 / dop / f"mode_{modo:04d}_{g}.extxyz"), model, kT)
        print(g, json.dumps(res[g]), flush=True)
    (SALIDA / f"{dop}_{modo:04d}_kt{kT:g}.json").write_text(json.dumps(res, indent=1))

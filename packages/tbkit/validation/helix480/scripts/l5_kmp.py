"""L5 con los puntos k de GPAW (Monkhorst-Pack 1×1×2: kz = ±1/4) en lugar de la malla de tbkit.

`tbkit.kpoints.mesh(system, 2)` está centrada en Γ (kz = 0 y 1/2); GPAW con kpts (1, 1, 2) usa
kz = ±1/4 (un solo k irreducible, [0, 0, 0.25]). En una hélice de gap pequeño con un nivel
semilleno (pentágono, número impar de electrones), los niveles cerca de E_F dependen de qué k se
muestrea. Aquí se repite un modo de L5 con kz = 1/4 y 3/4 (misma malla que GPAW, por inversión
temporal), y se guardan:
  - α en el plano (xx, yy, xy) en ±s y dα/dQ (bordes abiertos, solo cargas, como l5_kt_tbkit.py);
  - los niveles de las bandas 949-973 en kz = 1/4 respecto de E_F, con su ocupación, para
    compararlos con validation/legion/helix480_raman/DOPANTE/autovalores_MODO.json.

Uso, desde packages/tbkit:
    python validation/helix480/scripts/l5_kmp.py DOPANTE MODO KT
Escribe validation/helix480/l5_hilo/kmp/DOPANTE_MODO_ktKT.json (reanudable por geometría).
"""
# --- Módulos ---------------------------------------------------------------------------
import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read

from tbkit.dipoles import polarizability_wire
from tbkit.hamiltonian import System
from tbkit.params import load_parameters
from tbkit.scc import self_consistent

# --- Ajustes: los de l5_kt_tbkit.py salvo la malla k -----------------------------------------
KPTS = np.array([[0.0, 0.0, 0.25], [0.0, 0.0, 0.75]])
PESOS = np.array([0.5, 0.5])
CAMPO = 0.005
BANDAS = range(949, 974)
L5 = Path("validation/legion/helix480_raman")
SALIDA = Path("validation/helix480/l5_hilo/kmp")


# --- Niveles en kz = 1/4 del estado SCC sin campo ---------------------------------------------
def niveles(system, kT):
    sol = self_consistent(system, kT=kT, kpts=KPTS, weights=PESOS).solution
    e, f = sol.energies[0, 0], sol.occupations[0, 0]
    return {"E_F": float(sol.fermi),
            "bandas": [[b, float(e[b] - sol.fermi), float(f[b])] for b in BANDAS]}


# --- Programa: dos geometrías, niveles, α y dα/dQ ---------------------------------------------
if __name__ == "__main__":
    dop, modo, kT = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    SALIDA.mkdir(parents=True, exist_ok=True)
    out = SALIDA / f"{dop}_{modo:04d}_kt{kT:g}.json"
    res = json.loads(out.read_text()) if out.exists() else {"kT_eV": kT, "kz": [0.25, 0.75]}
    model = load_parameters("xu_chn")
    for g in ("p", "m"):
        if g in res:
            continue
        system = System.build(read(L5 / dop / f"mode_{modo:04d}_{g}.extxyz"), model)
        niv = niveles(system, kT)
        print(g, "niveles", json.dumps(niv["bandas"][7:13]), flush=True)
        a = polarizability_wire(system, field=CAMPO, kT=kT, kpts=KPTS, weights=PESOS,
                                onsite_dipoles=False, extra_polarizability=False)
        res[g] = {"xx": float(a[0, 0]), "yy": float(a[1, 1]), "xy": float(a[0, 1]),
                  "niveles": niv}
        out.write_text(json.dumps(res, indent=1))
        print(g, {c: res[g][c] for c in ("xx", "yy", "xy")}, flush=True)
    s = [m for m in json.loads((L5 / dop / "modes.json").read_text())["modes"]
         if m["mode"] == modo][0]["step_Q"]
    res["dalpha_dQ"] = {c: (res["p"][c] - res["m"][c]) / (2 * s) for c in ("xx", "yy", "xy")}
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["dalpha_dQ"]))

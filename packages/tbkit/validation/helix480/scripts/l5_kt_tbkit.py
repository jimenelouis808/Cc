"""L5 con otro ensanchamiento electrónico kT (bordes abiertos, solo cargas).

La amina 1388 pasó de −32/−29 (kT 0.05 eV) a −2.1/−2.1 (kT 0.01 eV, el de GPAW) frente a GPAW
−1.0/−1.3: el ensanchamiento de la hélice (gap de tbkit pequeño) entra en ∂α/∂Q. Aquí se repite
cada modo de L5 con el kT pedido para ver a cuáles afecta.

Uso, desde packages/tbkit:
    python validation/helix480/scripts/l5_kt_tbkit.py DOPANTE MODO KT
Escribe validation/helix480/l5_hilo/kt/DOPANTE_MODO_ktKT.json (reanudable por geometría).
"""
# --- Módulos ---------------------------------------------------------------------------
import json
import sys
from pathlib import Path

from ase.io import read

from tbkit.dipoles import polarizability_wire
from tbkit.hamiltonian import System
from tbkit.kpoints import mesh
from tbkit.params import load_parameters

# --- Ajustes: los de l5_hilo_tbkit.py salvo kT ---------------------------------------------
KZ, CAMPO = 2, 0.005
L5 = Path("validation/legion/helix480_raman")
SALIDA = Path("validation/helix480/l5_hilo/kt")

# --- Programa: dos geometrías y dα/dQ -------------------------------------------------------
if __name__ == "__main__":
    dop, modo, kT = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    SALIDA.mkdir(parents=True, exist_ok=True)
    out = SALIDA / f"{dop}_{modo:04d}_kt{kT:g}.json"
    res = json.loads(out.read_text()) if out.exists() else {"kT_eV": kT, "kz": KZ}
    model = load_parameters("xu_chn")
    for g in ("p", "m"):
        if g in res:
            continue
        system = System.build(read(L5 / dop / f"mode_{modo:04d}_{g}.extxyz"), model)
        kpts, weights = mesh(system, KZ)
        a = polarizability_wire(system, field=CAMPO, kT=kT, kpts=kpts, weights=weights,
                                onsite_dipoles=False, extra_polarizability=False)
        res[g] = {"xx": float(a[0, 0]), "yy": float(a[1, 1]), "xy": float(a[0, 1])}
        out.write_text(json.dumps(res, indent=1))
        print(g, res[g], flush=True)
    s = [m for m in json.loads((L5 / dop / "modes.json").read_text())["modes"]
         if m["mode"] == modo][0]["step_Q"]
    res["dalpha_dQ"] = {c: (res["p"][c] - res["m"][c]) / (2 * s) for c in ("xx", "yy", "xy")}
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["dalpha_dQ"]))

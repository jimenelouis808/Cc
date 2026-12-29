"""α de tbkit a lo largo de un modo de L5 en ±k·s (la misma variante «escala» de gpaw_alpha_f3.py).

GPAW en el pentágono 1378 es muy no lineal en Q: con ±2s, A = 4933 frente a 93 con ±s (F3-1). Aquí
se calcula α de tbkit (bordes abiertos, solo cargas, kT 0.01, k = 2, como l5_kt_tbkit.py) en las
geometrías x0 ± k·u, con x0 = (p + m)/2 y u = (p − m)/2, para comparar la curva α(Q) de los dos
códigos punto a punto, no solo la derivada a un paso.

Uso, desde packages/tbkit:
    python validation/helix480/scripts/l5_escala_tbkit.py DOPANTE MODO K
Escribe validation/helix480/l5_hilo/escala/DOPANTE_MODO_escalaK.json (reanudable por geometría).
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

# --- Ajustes: los de l5_kt_tbkit.py ----------------------------------------------------------
KZ, CAMPO, KT = 2, 0.005, 0.01
L5 = Path("validation/legion/helix480_raman")
SALIDA = Path("validation/helix480/l5_hilo/escala")

# --- Programa: geometrías ±k·u, α en cada una y dα/dQ con paso k·s ----------------------------
if __name__ == "__main__":
    dop, modo, k = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    SALIDA.mkdir(parents=True, exist_ok=True)
    out = SALIDA / f"{dop}_{modo:04d}_escala{k:g}.json"
    res = json.loads(out.read_text()) if out.exists() else {"kT_eV": KT, "kz": KZ, "escala": k}
    model = load_parameters("xu_chn")
    p = read(L5 / dop / f"mode_{modo:04d}_p.extxyz")
    m = read(L5 / dop / f"mode_{modo:04d}_m.extxyz")
    x0, u = 0.5 * (p.positions + m.positions), 0.5 * (p.positions - m.positions)
    for g, signo in (("p", 1.0), ("m", -1.0)):
        if g in res:
            continue
        atoms = p.copy()
        atoms.positions = x0 + signo * k * u
        system = System.build(atoms, model)
        kpts, weights = mesh(system, KZ)
        a = polarizability_wire(system, field=CAMPO, kT=KT, kpts=kpts, weights=weights,
                                onsite_dipoles=False, extra_polarizability=False)
        res[g] = {"xx": float(a[0, 0]), "yy": float(a[1, 1]), "xy": float(a[0, 1])}
        out.write_text(json.dumps(res, indent=1))
        print(g, res[g], flush=True)
    s = [x for x in json.loads((L5 / dop / "modes.json").read_text())["modes"]
         if x["mode"] == modo][0]["step_Q"]
    res["dalpha_dQ"] = {c: (res["p"][c] - res["m"][c]) / (2 * k * s) for c in ("xx", "yy", "xy")}
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["dalpha_dQ"]))

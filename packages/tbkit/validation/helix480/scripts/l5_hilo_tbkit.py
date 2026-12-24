"""L5 con la respuesta nueva de tbkit para hilos (tbkit.dipoles.polarizability_wire).

En las mismas geometrías ±s·L que usó GPAW, α en el plano por campo finito con:
  - «cargas»: solo cargas autoconsistentes, pero con bordes abiertos de verdad (imágenes solo
    a lo largo del eje; sin las hélices vecinas de la caja periódica);
  - «completo»: cargas, dipolos intraatómicos y dipolos extra, todos apantallados entre sí.
Comparado con l5_campo/ (cargas con la caja periódica, sin dipolos apantallados) separa los
dos efectos: la caja y los dipolos.

Uso, desde packages/tbkit:
    python validation/helix480/scripts/l5_hilo_tbkit.py DOPANTE MODO
Escribe validation/helix480/l5_hilo/DOPANTE_MODO.json (cada geometría y variante se guarda al
acabar: reanudable).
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

# --- Ajustes: los de la hélice (helix_study) y el campo de L5 ------------------------------
KZ, KT = 2, 0.05
CAMPO = 0.005                 # V/Å, el de GPAW en L5
COULOMB = 14.3996
L5 = Path("validation/legion/helix480_raman")
SALIDA = Path("validation/helix480/l5_hilo")
VARIANTES = {"cargas": dict(onsite_dipoles=False, extra_polarizability=False),
             "completo": dict(onsite_dipoles=True, extra_polarizability=True)}


def plano(a):
    # Componentes en el plano perpendicular al eje (las que mide GPAW).
    return {"xx": float(a[0, 0]), "yy": float(a[1, 1]), "xy": float(a[0, 1])}


# --- Programa: dos geometrías × dos variantes, y dα/dQ de cada una -------------------------
if __name__ == "__main__":
    dop, modo = sys.argv[1], int(sys.argv[2])
    SALIDA.mkdir(parents=True, exist_ok=True)
    out = SALIDA / f"{dop}_{modo:04d}.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    model = load_parameters("xu_chn")
    for g in ("p", "m"):
        atoms = read(L5 / dop / f"mode_{modo:04d}_{g}.extxyz")
        system = System.build(atoms, model)
        kpts, weights = mesh(system, KZ)
        for v, opciones in VARIANTES.items():
            clave = f"{g}_{v}"
            if clave in res:
                continue
            a = polarizability_wire(system, field=CAMPO, kT=KT, kpts=kpts, weights=weights,
                                    **opciones)
            res[clave] = plano(a)
            out.write_text(json.dumps(res, indent=1))
            print(clave, res[clave], flush=True)
    # dα/dQ con el paso del modo, y GPAW al lado si ya está.
    info = [m for m in json.loads((L5 / dop / "modes.json").read_text())["modes"]
            if m["mode"] == modo][0]
    s = info["step_Q"]
    for v in VARIANTES:
        res[f"dalpha_dQ_{v}"] = {c: (res[f"p_{v}"][c] - res[f"m_{v}"][c]) / (2 * s)
                                 for c in ("xx", "yy", "xy")}
    gp = L5 / dop / f"mode_{modo:04d}.json"
    if gp.exists():
        d = json.loads(gp.read_text())
        al = {}
        for g in ("p", "m"):
            mx = [(d[f"{g}_x"][i] - d[f"{g}_0"][i]) / CAMPO * COULOMB for i in (0, 1)]
            my = [(d[f"{g}_y"][i] - d[f"{g}_0"][i]) / CAMPO * COULOMB for i in (0, 1)]
            al[g] = {"xx": mx[0], "yy": my[1], "xy": 0.5 * (mx[1] + my[0])}
        res["gpaw_alpha_p"] = al["p"]
        res["dalpha_dQ_gpaw"] = {c: (al["p"][c] - al["m"][c]) / (2 * s) for c in al["p"]}
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k.startswith(("dalpha", "gpaw"))},
                     indent=1))

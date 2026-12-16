"""L5: ¿por qué el dα/dQ estático de tbkit no coincide con el de GPAW? Prueba del apantallamiento.

GPAW calcula α por campo finito, con toda la respuesta autoconsistente: la carga inducida por el
campo crea su propio campo (campo local) que se opone al aplicado. Eso pesa mucho en el plano
perpendicular al eje de un hilo, que es justo lo que mide L5 (xx, yy, xy).

El α estático de tbkit de modes.json («tb_static_dalpha_dQ») salió de resonant_raman, que en un
sistema periódico usa la respuesta interbanda de partículas independientes: sin campos locales.
Aquí se calcula, en las mismas geometrías ±s·L que usó GPAW:
  1. α_IP: partículas independientes (lo que ya estaba);
  2. α_SCC: campo finito con cargas autoconsistentes (±E en x e y, campo acoplado como en
     born_by_field: cargas y dipolos intraatómicos), el análogo de lo que hace GPAW.

Uso, desde packages/tbkit:
    python validation/helix480/scripts/l5_campo_tbkit.py DOPANTE MODO
    (p. ej. amina_a031_h037 1259)
Escribe validation/helix480/l5_campo/DOPANTE_MODO.json (cada geometría se guarda al acabar:
reanudable).
"""
# --- Módulos ---------------------------------------------------------------------------
import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read

from tbkit.dipoles import atom_projector, atomic_dipoles, dipole_matrices, has_dipoles
from tbkit.hamiltonian import System
from tbkit.kpoints import mesh
from tbkit.optics import dynamic_polarizability_periodic
from tbkit.params import load_parameters
from tbkit.scc import self_consistent

# --- Ajustes: los de la hélice (helix_study) y el campo de L5 ------------------------------
KZ, KT = 2, 0.05
CAMPO = 0.005                 # V/Å, el de GPAW en L5
COULOMB = 14.3996             # e²/(4πε0) en eV·Å: α (Å³) = Δμ (e·Å) / E (V/Å) · 14.3996
L5 = Path("validation/legion/helix480_raman")
SALIDA = Path("validation/helix480/l5_campo")


# --- Dipolo del sistema en un campo: cargas de Mulliken más dipolos intraatómicos ---------
def dipolo(result, system, d, centro):
    pos = system.atoms.get_positions()[system.basis.atoms] - centro
    mu = -(result.dq @ pos)                    # Δq cuenta electrones (carga −e)
    if d is not None:
        sol = result.solution
        # Densidad real sumada en k (con su peso); de ella, el dipolo de cada átomo.
        dens = np.zeros((system.basis.size,) * 2)
        for ik, w in enumerate(sol.weights):
            c = sol.vectors[0, ik]
            dens += w * np.real((c * sol.occupations[0, ik]) @ c.conj().T)
        # atomic_dipoles da electrones·Å: el dipolo eléctrico lleva el signo de la carga (−e).
        mu = mu - atomic_dipoles(system, dens, d).sum(axis=0)
    return mu


# --- α en el plano de una geometría: partículas independientes y SCC por campo finito ------
def alfas(atoms, model):
    system = System.build(atoms, model)
    kpts, weights = mesh(system, KZ)
    # 1. Partículas independientes, ω = 0 (η pequeño), como en modes.json.
    ip = np.real(dynamic_polarizability_periodic(system, [0.0], eta=0.01, kmesh=KZ, kT=KT)[0])
    # 2. Campo finito con SCC: ±E en x y en y, acoplado a cargas y dipolos intraatómicos.
    d = dipole_matrices(system) if has_dipoles(model) else None
    proj = atom_projector(system)
    centro = atoms.get_positions().mean(axis=0)
    ref = self_consistent(system, kT=KT, tol=1e-10, kpts=kpts, weights=weights)
    scc = np.zeros((3, 3))
    for b in (0, 1):
        mus = []
        for signo in (1.0, -1.0):
            e = np.zeros(3)
            e[b] = signo * CAMPO
            onsite = None if d is None else np.einsum("am,x,xmn->mn", proj, e, d)
            r = self_consistent(system, kT=KT, tol=1e-10, field=e, kpts=kpts, weights=weights,
                                initial_dq=ref.dq, onsite_matrix=onsite)
            if not r.converged:
                raise RuntimeError("SCC en campo sin converger")
            mus.append(dipolo(r, system, d, centro))
        scc[:, b] = (mus[0] - mus[1]) / (2 * CAMPO) * COULOMB
    return {"ip": plano(ip), "scc": plano(scc)}


def plano(a):
    # Componentes en el plano perpendicular al eje (las que mide GPAW).
    return {"xx": float(a[0, 0]), "yy": float(a[1, 1]), "xy": float(0.5 * (a[0, 1] + a[1, 0]))}


# --- Programa: las dos geometrías del modo y dα/dQ con cada método -------------------------
if __name__ == "__main__":
    dop, modo = sys.argv[1], int(sys.argv[2])
    SALIDA.mkdir(parents=True, exist_ok=True)
    out = SALIDA / f"{dop}_{modo:04d}.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    model = load_parameters("xu_chn")
    for g in ("p", "m"):
        if g not in res:
            res[g] = alfas(read(L5 / dop / f"mode_{modo:04d}_{g}.extxyz"), model)
            out.write_text(json.dumps(res, indent=1))
            print(g, res[g], flush=True)
    info = [m for m in json.loads((L5 / dop / "modes.json").read_text())["modes"]
            if m["mode"] == modo][0]
    s = info["step_Q"]
    for k in ("ip", "scc"):
        res[f"dalpha_dQ_{k}"] = {c: (res["p"][k][c] - res["m"][k][c]) / (2 * s)
                                 for c in ("xx", "yy", "xy")}
    res["tb_static_modes_json"] = info.get("tb_static_dalpha_dQ")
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
    print(json.dumps({k: v for k, v in res.items() if k not in ("p", "m")}, indent=1))
    print("alpha p:", res["p"])

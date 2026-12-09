"""Locally refitted charges: tbkit everywhere, DFT ESP refit within 3 A of the group.

PySCF environment, after ``dft_cargas.py`` (it reads the fragment's checkpoint):

    python ajuste_local.py NAME ... [--extra FILE]   -> dft/cargas_locales.json

The ESP fit over a whole H-capped fragment cannot be put back into the periodic wall: the
caps carry several electrons of charge (+3.6 e in GoldbergP_Npir). So the tbkit charges are
kept outside 3 A of the group and only the atoms within are refitted, to the DFT potential
on the shell points within 4 A of the group, with their sum fixed (the wall stays neutral),
a free constant (a neutral molecule feels the field, not an offset) and a weak restraint
towards tbkit. ``carbonforge/cribado_CO2/pared/gcmc_pared.py`` uses them as its ``dft``
charge set.

Every charge set is also scored by the same centred RMS: tbkit, the refit, IAO and the
fragment's own ESP fit (from ``dft_cargas.py``), no charges, and any set in ``--extra``, a
JSON ``{fragment: {set: [charge per atom]}}`` (carbonforge's ``tabla`` comes this way, from
``cribado_CO2/pared/cargas_tabla.py``: a file, not an import).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from ase.io import read
from pyscf import dft, gto
from pyscf.scf import chkfile

from dft_cargas import HARTREE_KJ, NEAR, coulomb_matrix, dft_potential, shell_points

# --- Rutas y ajustes: radio del ajuste local y peso que tira hacia las cargas de tbkit ----
HERE = Path(__file__).resolve().parent
OUT = HERE / "dft" / "cargas_locales.json"
RLOC = 3.0          # A from the group: the atoms refitted
RESTRAINT = 1e-3    # relative weight of the pull towards tbkit


# Error RMS entre el potencial de un juego de cargas y el de DFT, quitando a ambos su media
# (una constante no cambia la fuerza sobre una molécula neutra), en kJ/mol/e.
def centred_rms(model: np.ndarray, v: np.ndarray) -> float:
    return float(np.sqrt(np.mean(((model - model.mean()) - (v - v.mean())) ** 2)) * HARTREE_KJ)


def refit(name: str, extra: dict) -> dict:
    # --- Fragmento y densidad DFT (PBE/def2-SVP) guardada por dft_cargas.py ----------------
    frag = read(HERE / "fragmentos" / f"{name}.extxyz")
    symbols = frag.get_chemical_symbols()
    xyz = frag.get_positions()
    mol = gto.M(atom=list(zip(symbols, xyz)), basis="def2-svp", unit="Angstrom",
                spin=int(frag.info.get("desapareados", 0)), verbose=0)
    chk = str(HERE / "dft" / f"{name}.chk")
    dm = dft.UKS(mol).make_rdm1(chkfile.load(chk, "scf/mo_coeff"),
                                chkfile.load(chk, "scf/mo_occ"))
    dm = dm[0] + dm[1]
    # --- Potencial DFT en los puntos de la capa cercanos al grupo (≤ NEAR Å) ------------
    mod = list(frag.info["modificacion"])
    origin = list(frag.info["origen"])
    points = shell_points(xyz, symbols)
    near = np.linalg.norm(points[:, None] - xyz[mod][None], axis=-1).min(axis=1) <= NEAR
    v = dft_potential(mol, dm, points[near])
    a = coulomb_matrix(points[near], xyz)
    # --- Qué átomos se reajustan: los de la pared a ≤ RLOC Å del grupo; el resto conserva
    # la carga de tbkit y su potencial se resta del objetivo ---------------------------------
    q0 = frag.get_initial_charges()
    dist = np.linalg.norm(xyz[:len(origin), None] - xyz[mod][None], axis=-1).min(axis=1)
    loc = np.flatnonzero(dist <= RLOC)
    rest = np.setdiff1d(np.arange(len(frag)), loc)
    target = v - a[:, rest] @ q0[rest]
    # --- Mínimos cuadrados con: una constante libre, un tirón débil hacia tbkit y la suma
    # de las cargas fija (multiplicador de Lagrange en la última fila) ---------------------
    design = np.hstack([a[:, loc], np.ones((len(v), 1))])
    n = len(loc)
    w = RESTRAINT * (design[:, :n] ** 2).sum() / n
    lhs = np.zeros((n + 2, n + 2))
    lhs[:n + 1, :n + 1] = design.T @ design
    lhs[:n, :n] += w * np.eye(n)
    lhs[:n, n + 1] = lhs[n + 1, :n] = 1.0
    rhs = np.concatenate([design.T @ target + np.r_[w * q0[loc], 0.0], [q0[loc].sum()]])
    fitted = np.linalg.solve(lhs, rhs)[:n]
    q = q0.copy()
    q[loc] = fitted
    # --- Puntuación de cada juego de cargas con el mismo RMS centrado ---------------------
    saved = json.loads((HERE / "dft" / f"{name}.json").read_text())["cargas"]
    sets = {"tbkit": q0, "local": q, "iao": np.array(saved["iao"]),
            "esp": np.array(saved["esp"]), "ceros": np.zeros(len(frag)),
            **{k: np.array(x) for k, x in extra.get(name, {}).items()}}
    rms = {k: centred_rms(a @ x, v) for k, x in sets.items()}
    print(f"{name}: {n} átomos; RMS centrado (kJ/mol/e) tbkit {rms['tbkit']:.1f} "
          f"local {rms['local']:.1f} ceros {rms['ceros']:.1f}"
          + "".join(f" {k} {x:.1f}" for k, x in rms.items()
                    if k not in ("tbkit", "local", "ceros")))
    # Muestra los cambios grandes (heteroátomos o > 0.15 e) y devuelve el resultado.
    for i, qi in zip(loc, fitted):
        if symbols[i] != "C" or abs(qi - q0[i]) > 0.15:
            print(f"   {i:3d} {symbols[i]:2s} {q0[i]:+.3f} -> {qi:+.3f}")
    return {"metodo": f"tbkit fuera de {RLOC} A del grupo; dentro, ajuste al potencial "
                      f"PBE/def2-SVP con suma fija, constante libre y restricción {RESTRAINT}",
            "indices_pared": [int(origin[i]) for i in loc],
            "elementos": [symbols[i] for i in loc],
            "tbkit": [float(q0[i]) for i in loc], "cargas": [float(x) for x in fitted],
            "rms_centrado_kJ_mol_e": rms}


# --- Programa principal: reajusta cada fragmento y acumula en dft/cargas_locales.json -----
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="+")
    parser.add_argument("--extra", type=Path)
    args = parser.parse_args()
    extra = json.loads(args.extra.read_text()) if args.extra else {}
    done = json.loads(OUT.read_text()) if OUT.exists() else {}
    for name in args.names:
        done[name] = refit(name, extra)
    OUT.write_text(json.dumps(done, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

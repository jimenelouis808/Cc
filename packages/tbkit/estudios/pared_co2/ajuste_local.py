"""Locally refitted charges: tbkit everywhere, DFT ESP refit within 3 A of the group.

PySCF environment, after ``dft_cargas.py`` (it reads the fragment's checkpoint):

    python ajuste_local.py NAME ...   -> dft/cargas_locales.json

The ESP fit over a whole H-capped fragment cannot be put back into the periodic wall: the
caps carry several electrons of charge (+3.6 e in GoldbergP_Npir). So the tbkit charges are
kept outside 3 A of the group and only the atoms within are refitted, to the DFT potential
on the shell points within 4 A of the group, with their sum fixed (the wall stays neutral),
a free constant (a neutral molecule feels the field, not an offset) and a weak restraint
towards tbkit. ``carbonforge/cribado_CO2/pared/gcmc_pared.py`` uses them as its ``dft``
charge set.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read
from pyscf import dft, gto
from pyscf.scf import chkfile

from dft_cargas import HARTREE_KJ, NEAR, coulomb_matrix, dft_potential, shell_points

HERE = Path(__file__).resolve().parent
OUT = HERE / "dft" / "cargas_locales.json"
RLOC = 3.0          # A from the group: the atoms refitted
RESTRAINT = 1e-3    # relative weight of the pull towards tbkit


def centred_rms(model: np.ndarray, v: np.ndarray) -> float:
    return float(np.sqrt(np.mean(((model - model.mean()) - (v - v.mean())) ** 2)) * HARTREE_KJ)


def refit(name: str) -> dict:
    frag = read(HERE / "fragmentos" / f"{name}.extxyz")
    symbols = frag.get_chemical_symbols()
    xyz = frag.get_positions()
    mol = gto.M(atom=list(zip(symbols, xyz)), basis="def2-svp", unit="Angstrom",
                spin=int(frag.info.get("desapareados", 0)), verbose=0)
    chk = str(HERE / "dft" / f"{name}.chk")
    dm = dft.UKS(mol).make_rdm1(chkfile.load(chk, "scf/mo_coeff"),
                                chkfile.load(chk, "scf/mo_occ"))
    dm = dm[0] + dm[1]
    mod = list(frag.info["modificacion"])
    origin = list(frag.info["origen"])
    points = shell_points(xyz, symbols)
    near = np.linalg.norm(points[:, None] - xyz[mod][None], axis=-1).min(axis=1) <= NEAR
    v = dft_potential(mol, dm, points[near])
    a = coulomb_matrix(points[near], xyz)
    q0 = frag.get_initial_charges()
    dist = np.linalg.norm(xyz[:len(origin), None] - xyz[mod][None], axis=-1).min(axis=1)
    loc = np.flatnonzero(dist <= RLOC)
    rest = np.setdiff1d(np.arange(len(frag)), loc)
    target = v - a[:, rest] @ q0[rest]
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
    rms = {"tbkit": centred_rms(a @ q0, v), "local": centred_rms(a @ q, v),
           "ceros": centred_rms(np.zeros_like(v), v)}
    print(f"{name}: {n} átomos; RMS centrado (kJ/mol/e) tbkit {rms['tbkit']:.1f} "
          f"local {rms['local']:.1f} ceros {rms['ceros']:.1f}")
    for i, qi in zip(loc, fitted):
        if symbols[i] != "C" or abs(qi - q0[i]) > 0.15:
            print(f"   {i:3d} {symbols[i]:2s} {q0[i]:+.3f} -> {qi:+.3f}")
    return {"metodo": f"tbkit fuera de {RLOC} A del grupo; dentro, ajuste al potencial "
                      f"PBE/def2-SVP con suma fija, constante libre y restricción {RESTRAINT}",
            "indices_pared": [int(origin[i]) for i in loc],
            "elementos": [symbols[i] for i in loc],
            "tbkit": [float(q0[i]) for i in loc], "cargas": [float(x) for x in fitted],
            "rms_centrado_kJ_mol_e": rms}


def main() -> None:
    done = json.loads(OUT.read_text()) if OUT.exists() else {}
    for name in sys.argv[1:]:
        done[name] = refit(name)
    OUT.write_text(json.dumps(done, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""DFT charges and electrostatic potential of the wall fragments, against tbkit's.

Runs in an environment with PySCF, ASE and numpy only (``pip install pyscf ase``); tbkit is not
imported. Reads ``fragmentos/*.extxyz`` (written by ``fragmentos.py``, tbkit's charges in
``initial_charges``) and writes ``dft/<name>.json``.

    python dft_cargas.py [names ...]

Method, as in carbonforge's ``validacion_rendijas/dft_cargas``: spin-unrestricted PBE/def2-SVP
(density fitting), doublet when the electron count is odd. Two charge schemes, because they
disagree and the disagreement is the uncertainty:

* **IAO** (intrinsic atomic orbitals; Knizia, J. Chem. Theory Comput. 9, 4834, 2013), a
  population analysis that is stable in the basis, unlike Mulliken;
* **ESP fit** (CHELPG-like): least-squares charges that reproduce the DFT electrostatic
  potential on shells at 1.4-2.0 van der Waals radii, total charge fixed.

What a GCMC needs from the charges is the potential they make where the gas sits, so that is
the comparison that counts: the DFT potential V(r) on the shell points within 4 A of the
modification (well inside the 5.5 A fragment, away from its H caps), against the potential of
each set of point charges at the same points (tbkit Mulliken, IAO, ESP fit). Reported as RMS
error and as the slope and R^2 of a fit through the origin, in kJ/mol per elementary charge
(1 hartree/e = 2625.5 kJ/mol/e). "ceros" is the RMS of V itself: what no charges at all give.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from ase.io import read
from pyscf import dft, gto, lo, scf
from pyscf.scf import chkfile

# --- Rutas y constantes: radios de van der Waals (Å), Bohr y hartree → kJ/mol -----------
HERE = Path(__file__).resolve().parent
OUT = HERE / "dft"
VDW = {"H": 1.20, "B": 1.92, "C": 1.70, "N": 1.55, "O": 1.52}
BOHR = 0.52917721092
HARTREE_KJ = 2625.4996
#: Shell points this close to the modification (A) are compared: far from the H caps.
NEAR = 4.0


# --- Puntos donde se compara el potencial: capas a 1.4-2.0 radios de vdW de cada átomo,
# 60 direcciones al azar por átomo y capa, sin los que caen dentro de otro átomo ----------
def shell_points(coords, symbols, seed=0):
    rng = np.random.default_rng(seed)
    pts = []
    for scale in (1.4, 1.6, 1.8, 2.0):
        for i, s in enumerate(symbols):
            u = rng.normal(size=(60, 3))
            u /= np.linalg.norm(u, axis=1)[:, None]
            pts.append(coords[i] + scale * VDW[s] * u)
    pts = np.vstack(pts)
    radii = np.array([VDW[s] for s in symbols])
    dist = np.linalg.norm(pts[:, None] - coords[None], axis=-1)
    return pts[np.all(dist >= 1.4 * radii[None] - 1e-9, axis=1)]


# --- Potencial electrostático DFT en esos puntos: núcleos menos electrones -------------
def dft_potential(mol, dm, points):
    bohr = points / BOHR
    nuclear = sum(mol.atom_charge(i) / np.linalg.norm(bohr - mol.atom_coord(i), axis=1)
                  for i in range(mol.natm))
    # In chunks: the integrals are (points, nao, nao) and a whole shell
    # of a 100-atom fragment does not fit in memory at once.
    step = max(1, int(2e8 // dm.size))
    electronic = np.concatenate([
        np.einsum("pij,ij->p", mol.intor("int1e_grids", grids=bohr[k:k + step]), dm)
        for k in range(0, len(bohr), step)])
    return nuclear - electronic                           # hartree / e


# Potencial que crea una carga unidad en cada átomo, en cada punto (1/r en bohr).
def coulomb_matrix(points, coords):
    return 1.0 / np.linalg.norm((points[:, None] - coords[None]) / BOHR, axis=-1)


# --- Cargas ESP: mínimos cuadrados que reproducen el potencial DFT con la carga total fija -
def esp_fit(a, v, total):
    n = a.shape[1]
    lhs = np.zeros((n + 1, n + 1))
    lhs[:n, :n] = a.T @ a
    lhs[:n, n] = lhs[n, :n] = 1.0
    return np.linalg.solve(lhs, np.concatenate([a.T @ v, [total]]))[:n]


# --- Cargas IAO: población sobre orbitales atómicos intrínsecos, para cada espín --------
def iao_charges(mol, mf):
    pmol = mol.copy()
    pmol.basis = "minao"
    pmol.build()
    charges = np.array([mol.atom_charge(i) for i in range(mol.natm)], float)
    for spin in range(2):
        occ = mf.mo_coeff[spin][:, mf.mo_occ[spin] > 0]
        c = lo.iao.iao(mol, occ)
        c = lo.vec_lowdin(c, mf.get_ovlp())
        proj = c.T @ mf.get_ovlp() @ occ
        pop = np.einsum("ik,ik->i", proj, proj)
        for i, (_s, _e, p0, p1) in enumerate(pmol.aoslice_by_atom()):
            charges[i] -= pop[p0:p1].sum()
    return charges


# --- Comparación de potenciales: RMS, pendiente y R² de un ajuste por el origen ----------
def compare(v_ref, v):
    slope = float(v @ v_ref / (v @ v)) if v @ v > 0 else float("nan")
    r2 = 1.0 - float(np.sum((v_ref - v) ** 2) / np.sum((v_ref - v_ref.mean()) ** 2))
    return {"rms_kJ_mol_e": float(np.sqrt(np.mean((v - v_ref) ** 2)) * HARTREE_KJ),
            "pendiente": slope, "R2": r2}


def run(path: Path) -> dict:
    # --- Fragmento, cargas de tbkit y molécula de PySCF (doblete si hay electrón impar) --
    frag = read(path)
    symbols = frag.get_chemical_symbols()
    coords = frag.get_positions()
    q_tb = frag.get_initial_charges()
    spin = int(frag.info.get("desapareados", 0))
    mol = gto.M(atom=list(zip(symbols, coords)), basis="def2-svp", spin=spin,
                unit="Angstrom", verbose=0, max_memory=12000)
    # --- SCF PBE sin restringir el espín, con ajuste de densidad -------------------------
    t0 = time.time()
    mf = dft.UKS(mol).density_fit()
    mf.xc = "pbe"
    mf.conv_tol = 1e-7
    # A checkpoint, so a crash after the SCF does not cost the SCF.
    chk = OUT / f"{path.stem}.chk"
    mf.chkfile = str(chk)
    if chk.exists() and float(chkfile.load(str(chk), "scf/e_tot")) < 0:
        dm0 = mf.from_chk(str(chk))
    else:
        # The atomic density split evenly between the spins. PySCF's own guess for a
        # spin-0 UKS breaks the symmetry and, in GoldbergP_COOH, put 236 electrons in
        # the beta channel instead of 227; the SCF then ran away to +3000 Ha.
        half = scf.hf.init_guess_by_minao(mol) / 2
        dm0 = np.array([half, half])
    # A damped, level-shifted pass first, then the second-order solver from its
    # density: the converged state is the same, only the path is steadier.
    mf.level_shift, mf.damp, mf.diis_start_cycle, mf.max_cycle = 0.3, 0.5, 8, 80
    mf.kernel(dm0)
    mf.level_shift, mf.damp, mf.max_cycle = 0.0, 0.0, 300
    # Always: a level shift can meet the energy criterion early; cheap if already there.
    mf = mf.newton()
    mf.kernel(mf.make_rdm1())
    dm = mf.make_rdm1()
    dm = dm[0] + dm[1]
    # --- Potencial DFT en las capas, cargas ESP e IAO, y solo los puntos cerca del grupo --
    points = shell_points(coords, symbols)
    v_all = dft_potential(mol, dm, points)
    a_all = coulomb_matrix(points, coords)
    q_esp = esp_fit(a_all, v_all, 0.0)
    q_iao = iao_charges(mol, mf)
    mod = list(frag.info["modificacion"])
    near = np.linalg.norm(points[:, None] - coords[mod][None], axis=-1).min(axis=1) <= NEAR
    v = v_all[near]
    a = a_all[near]
    # Átomos del grupo y sus primeros vecinos (≤ 1.9 Å), para listar sus cargas.
    first = sorted({j for i in mod for j in np.flatnonzero(
        np.linalg.norm(coords - coords[i], axis=1) <= 1.9)})
    # --- Resultado: energía, error del potencial de cada juego de cargas y las cargas ------
    result = {
        "nombre": frag.info.get("nombre", path.stem), "marco": frag.info.get("marco"),
        "quimica": frag.info.get("quimica"), "atomos": len(frag), "espin_2S": spin,
        "metodo": "UKS PBE/def2-SVP (density fitting)", "convergido": bool(mf.converged),
        "energia_Ha": float(mf.e_tot), "segundos": round(time.time() - t0),
        "puntos_cerca": int(near.sum()),
        "potencial_DFT_rango_kJ_mol_e": [float(v.min() * HARTREE_KJ),
                                         float(v.max() * HARTREE_KJ)],
        "potencial": {"tbkit": compare(v, a @ q_tb), "iao": compare(v, a @ q_iao),
                      "esp": compare(v, a @ q_esp),
                      "ceros": {"rms_kJ_mol_e": float(np.sqrt(np.mean(v ** 2)) * HARTREE_KJ)}},
        "atomos_cerca": [{"i": int(i), "el": symbols[i], "tbkit": float(q_tb[i]),
                          "iao": float(q_iao[i]), "esp": float(q_esp[i])} for i in first],
        "cargas": {"tbkit": q_tb.tolist(), "iao": q_iao.tolist(), "esp": q_esp.tolist()},
    }
    return result


# --- Programa principal: cada fragmento una vez (se salta si ya tiene su JSON) ------------
def main() -> None:
    OUT.mkdir(exist_ok=True)
    names = sys.argv[1:]
    paths = sorted((HERE / "fragmentos").glob("*.extxyz"))
    if names:
        # In the order given: the decisive fragments first.
        by_name = {p.stem: p for p in paths}
        paths = [by_name[n] for n in names if n in by_name]
    else:
        # Smallest first: a failure shows up early.
        paths.sort(key=lambda p: len(read(p)))
    for p in paths:
        target = OUT / f"{p.stem}.json"
        if target.exists():
            continue
        r = run(p)
        target.write_text(json.dumps(r, indent=1, ensure_ascii=False))
        pot = r["potencial"]
        print(f"{r['nombre']:34s} {r['atomos']:4d} át {r['segundos']:5d} s  RMS V (kJ/mol/e): "
              f"ceros {pot['ceros']['rms_kJ_mol_e']:6.1f} tbkit {pot['tbkit']['rms_kJ_mol_e']:6.1f}"
              f" IAO {pot['iao']['rms_kJ_mol_e']:6.1f} ESP {pot['esp']['rms_kJ_mol_e']:6.1f}",
              flush=True)


if __name__ == "__main__":
    main()

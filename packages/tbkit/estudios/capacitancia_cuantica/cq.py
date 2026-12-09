"""Capacitancia cuántica C_Q de los carbonos 3D del catálogo con el modelo π de tbkit.

    python cq.py grafeno                       # comprobación contra la fórmula cerrada
    python cq.py convergencia NOMBRE           # malla k y ensanchamiento en una estructura
    python cq.py calcular [NOMBRE ...]         # resultados/<nombre>.json (reanudable)
    python cq.py tabla                         # tabla_cq.md y cq.png a partir de resultados/

C_Q(V) = e² ∫ g(E) (−∂f/∂E)(E − μ0 − eV) dE: g es la densidad de estados π (dos espines),
μ0 el nivel de Fermi neutro (un electrón π por carbono) y V el desplazamiento del potencial
químico del electrodo. Se da por gramo (F/g) y por área (µF/cm²) con el área de un átomo de
grafeno por cara, 2.62 Å², que es la normalización con la que se publica C_Q del grafeno. En
una schwarzita cada átomo da a dos laberintos; la cifra por área es por cara.

El modelo π (t = −2.7 eV, Hückel) sirve para tendencias, no para niveles cuantitativos, y
no ve la piramidalización (que mezcla σ y π en paredes muy curvas). Es la elección posible
para celdas de hasta 17 280 átomos; unas pocas estructuras se comprobarán con un modelo sp³
o con DFT. Las estructuras se leen como archivos de catalogo/xyz (tbkit no importa otros
paquetes del espacio de trabajo).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read

from tbkit.hamiltonian import System
from tbkit.params import pi_model
from tbkit.sites import ring_atoms
from tbkit.solver import diagonalise, fermi_level

HERE = Path(__file__).resolve().parent
CATALOGUE = HERE.parents[3] / "catalogo" / "xyz"
OUT = HERE / "resultados"
E_CHARGE = 1.602176634e-19          # C
N_A = 6.02214076e23                 # 1/mol
M_C = 12.011                        # g/mol
AREA_ATOM = 2.62                    # Å² por átomo de grafeno, una cara
KT_300 = 0.025852                   # eV a 300 K


# --- Malla k: puntos por eje hasta cubrir ~L Å, con la simetría k → −k --------------------
def kmesh(atoms: Atoms, length: float) -> tuple[np.ndarray, np.ndarray, tuple]:
    """Γ-centred mesh with about ``length`` Å per axis, halved by time reversal.

    H(−k) = H(k)* in a real model, so E(−k) = E(k) and |c(−k)|² = |c(k)|²: each pair is
    kept once with twice the weight. Returns fractional k, weights and the counts per axis.
    """
    counts = tuple(max(1, math.ceil(length / L)) if p else 1
                   for L, p in zip(atoms.cell.lengths(), atoms.pbc))
    grid = np.array(np.meshgrid(*[np.arange(c) / c for c in counts], indexing="ij")
                    ).reshape(3, -1).T
    keep, weight = [], []
    seen = set()
    for k in grid:
        key = tuple(np.round(k % 1.0, 9))
        partner = tuple(np.round((-k) % 1.0, 9))
        if partner in seen:
            continue
        seen.add(key)
        keep.append(k)
        weight.append(1.0 if key == partner else 2.0)
    weight = np.array(weight)
    return np.array(keep), weight / weight.sum(), counts


# --- Densidad de estados y C_Q a partir de los autovalores --------------------------------
def thermal_kernel(grid: np.ndarray, kT: float) -> np.ndarray:
    """−∂f/∂E on an energy grid centred at zero (integrates to 1)."""
    x = np.clip(grid / (2 * kT), -40, 40)
    return 1.0 / (4 * kT * np.cosh(x) ** 2)


def broadened(levels: np.ndarray, weights: np.ndarray, grid: np.ndarray, sigma: float
              ) -> np.ndarray:
    """Gaussian-broadened histogram of ``levels`` with ``weights`` (states per eV)."""
    out = np.zeros_like(grid)
    step = grid[1] - grid[0]
    order = np.argsort(levels)
    levels, weights = levels[order], weights[order]
    span = 6 * sigma
    lo = np.searchsorted(levels, grid[0] - span)
    hi = np.searchsorted(levels, grid[-1] + span)
    for e, w in zip(levels[lo:hi], weights[lo:hi]):
        i0 = max(0, int((e - span - grid[0]) / step))
        i1 = min(len(grid), int((e + span - grid[0]) / step) + 2)
        x = (grid[i0:i1] - e) / sigma
        out[i0:i1] += w * np.exp(-0.5 * x * x) / (sigma * math.sqrt(2 * math.pi))
    return out


def capacitance(dos_grid: np.ndarray, dos: np.ndarray, volts: np.ndarray, kT: float
                ) -> np.ndarray:
    """C_Q(V) in F per cell: e·∫ g(E) (−∂f/∂E)(E − eV) dE, g in states/eV."""
    step = dos_grid[1] - dos_grid[0]
    return np.array([E_CHARGE * np.sum(dos * thermal_kernel(dos_grid - v, kT)) * step
                     for v in volts])


# --- Una estructura: diagonalizar, nivel de Fermi, DOS y C_Q (y por tipo de anillo) -------
def solve_structure(atoms: Atoms, length: float, sigma: float, kT: float, project: bool,
                    window: float = 1.5) -> dict:
    """π spectrum of ``atoms`` and its C_Q; with ``project`` also C_Q by ring class."""
    system = System.build(atoms, pi_model())
    kpts, weights, counts = kmesh(atoms, length)
    n = len(atoms)
    groups = {}
    if project:
        # Átomos por tamaño de anillo (un átomo puede estar en dos clases: 5 y 7, por ejemplo)
        rings = ring_atoms(atoms, sizes=(5, 6, 7, 8), largest=8)
        groups = {f"anillo_{s}": np.array(v, dtype=int) for s, v in rings.items() if v}
    energies = np.empty((len(kpts), n))
    local = {g: [] for g in groups}
    t0 = time.time()
    for i, k in enumerate(kpts):
        e, c, _ = diagonalise(system, k[None, :], vectors_too=project)
        energies[i] = e[0]
        if project:
            # Peso de cada estado en cada grupo de átomos (modelo ortogonal: |c|²)
            weight = np.abs(c[0]) ** 2
            for g, idx in groups.items():
                local[g].append(weight[idx].sum(axis=0) / len(idx))
    seconds = time.time() - t0
    # Nivel de Fermi neutro: un electrón π por carbono
    mu0 = fermi_level(energies[None], weights, float(n), kT, 2.0)
    grid = np.arange(-window - 8 * sigma, window + 8 * sigma, sigma / 8)
    flat_e = (energies - mu0).ravel()
    flat_w = 2.0 * np.repeat(weights, n)                       # dos espines
    dos = broadened(flat_e, flat_w, grid, sigma)               # estados/eV por celda
    volts = np.round(np.arange(-1.5, 1.5001, 0.05), 3)
    c_cell = capacitance(grid, dos, volts, kT)                 # F por celda
    # Capacitancia integral Q(V)/V: menos sensible que C_Q a dónde caen los bordes de banda
    def occ(mu: float) -> float:
        return 2.0 * np.sum(weights[:, None] / (np.exp(np.clip(
            (energies - mu) / kT, -60, 60)) + 1.0))

    q0 = occ(mu0)
    c_int = np.array([E_CHARGE * (occ(mu0 + v) - q0) / v if v != 0 else np.nan
                      for v in volts])
    # Gap: máximo de la banda n/2 − 1 y mínimo de la banda n/2 sobre la malla (cota superior)
    levels = np.sort(energies, axis=1)
    vbm, cbm = float(levels[:, n // 2 - 1].max() - mu0), float(levels[:, n // 2].min() - mu0)
    mass_g = n * M_C / N_A
    out = {"atomos": n, "malla_k": counts, "puntos_k": len(kpts), "segundos": seconds,
           "mu0_eV": float(mu0), "sigma_eV": sigma, "kT_eV": kT,
           "dos_EF_por_atomo": float(np.interp(0.0, grid, dos) / n),
           "VBM_eV": vbm, "CBM_eV": cbm, "gap_eV": max(0.0, cbm - vbm),
           "V": volts.tolist(),
           "CQ_F_g": (c_cell / mass_g).tolist(),
           "CQ_uF_cm2": (c_cell / (n * AREA_ATOM * 1e-16) * 1e6).tolist(),
           "Cint_F_g": (c_int / mass_g).tolist(),
           "Cint_uF_cm2": (c_int / (n * AREA_ATOM * 1e-16) * 1e6).tolist()}
    if project:
        out["anillos"] = {}
        for g, idx in groups.items():
            w = np.array(local[g])                             # [k, estado]
            dos_g = broadened(flat_e, 2.0 * (weights[:, None] * w).ravel(), grid, sigma)
            c_g = capacitance(grid, dos_g, volts, kT)          # F por átomo del grupo
            out["anillos"][g] = {"atomos": int(len(idx)),
                                 "CQ_uF_cm2": (c_g / (AREA_ATOM * 1e-16) * 1e6).tolist()}
    return out


# --- Comprobación: grafeno contra la fórmula cerrada --------------------------------------
def graphene_check(sigma: float, kT: float) -> None:
    """C_Q of graphene from tbkit against 2e²|eV|/(π ħ²v_F²), ħv_F = 3|t|a/2."""
    a = 2.46
    cell = [[a, 0, 0], [a / 2, a * math.sqrt(3) / 2, 0], [0, 0, 20.0]]
    atoms = Atoms("C2", scaled_positions=[[0, 0, 0], [1 / 3, 1 / 3, 0]], cell=cell,
                  pbc=[True, True, False])
    res = solve_structure(atoms, 250.0, sigma, kT, project=False)
    hvf = 3 * 2.7 * 1.42 / 2                                   # eV·Å
    print(f"grafeno: malla {res['malla_k']}, {res['puntos_k']} puntos k")
    for v, c in zip(res["V"], res["CQ_uF_cm2"]):
        if v in (0.0, 0.2, 0.3, 0.5, 0.8):
            exact = 2 * abs(v) / (math.pi * hvf ** 2) * E_CHARGE * 1e16 * 1e6
            print(f"  V = {v:+.2f}: tbkit {c:6.2f} µF/cm², fórmula (T = 0) {exact:6.2f}")


def structures(names: list[str]) -> list[Path]:
    """Catalogue files that are 3D periodic, optionally filtered by name."""
    files = sorted(CATALOGUE.glob("*.xyz"))
    chosen = []
    for f in files:
        if names and f.stem not in names:
            continue
        if read(f).pbc.all():
            chosen.append(f)
    return chosen


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("accion", choices=["grafeno", "convergencia", "calcular", "tabla"])
    parser.add_argument("nombres", nargs="*")
    parser.add_argument("--longitud", type=float, default=90.0,
                        help="Å de celda repetida por eje que debe cubrir la malla k")
    parser.add_argument("--sigma", type=float, default=0.05,
                        help="ensanchamiento gaussiano de los niveles, eV")
    parser.add_argument("--kT", type=float, default=KT_300, help="eV (300 K por omisión)")
    parser.add_argument("--proyectar-hasta", type=int, default=3000,
                        help="átomos hasta los que se separa C_Q por tipo de anillo")
    args = parser.parse_args(argv)

    if args.accion == "grafeno":
        graphene_check(args.sigma, args.kT)
        return
    if args.accion == "tabla":
        from tabla_cq import main as table
        table()
        return
    if args.accion == "convergencia":
        # Malla k y ensanchamiento en una estructura, con C_Q en V = 0, 0.3 y 0.6
        for path in structures(args.nombres):
            atoms = read(path)
            for length, sigma in [(60, 0.05), (90, 0.05), (130, 0.05), (90, 0.03), (90, 0.08)]:
                r = solve_structure(atoms, length, sigma, args.kT, project=False)
                pick = [r["CQ_uF_cm2"][r["V"].index(v)] for v in (0.5, 1.0, -1.0)]
                cint = [r["Cint_uF_cm2"][r["V"].index(v)] for v in (0.5, 1.0, -1.0)]
                print(f"{path.stem}: L {length} Å (malla {r['malla_k']}), σ {sigma}: gap "
                      f"{r['gap_eV']:.2f} eV; C_Q {pick[0]:.2f}/{pick[1]:.2f}/{pick[2]:.2f}, "
                      f"C_int {cint[0]:.2f}/{cint[1]:.2f}/{cint[2]:.2f} µF/cm² en "
                      "+0.5/+1/−1 V", flush=True)
        return
    # Cálculo: una estructura por archivo, saltando las que ya están
    OUT.mkdir(exist_ok=True)
    for path in sorted(structures(args.nombres), key=lambda p: len(read(p))):
        target = OUT / f"{path.stem}.json"
        if target.exists():
            continue
        atoms = read(path)
        project = len(atoms) <= args.proyectar_hasta
        res = solve_structure(atoms, args.longitud, args.sigma, args.kT, project)
        res["estructura"] = path.stem
        target.write_text(json.dumps(res, indent=1))
        print(f"{path.stem}: {res['atomos']} átomos, malla {res['malla_k']}, "
              f"{res['segundos']:.0f} s, gap {res['gap_eV']:.2f} eV", flush=True)


if __name__ == "__main__":
    main()

"""A metal-carbon pair correction to 3ob, fitted to GPAW forces on the metal (step 4, phase 1).

    uv run python estudios/iones_tb/correccion_mc.py K [--rc 5.0] [--terms 2]

tbkit + 3ob binds K in the curved pocket of P GC(1,0) 0.37 eV more than GPAW and on graphene
0.03 eV more, and ranks K above Na where GPAW ranks Na above K. Third order (DFTB3, with 3ob's
Hubbard derivatives) shifts those by +0.06 to +0.08 eV only, to first order: it does not fix
the ordering. This fits the missing metal-carbon interaction as a pair term

    ΔV(r) = Σ_k c_k (rc - r)^(3+k),  r < rc   (``tbkit.params.CutoffPolynomial``)

added to 3ob's repulsion. Linear in c_k: plain least squares.

Data (``marcos/``, from ``fuerzas_en_marcos_dft.py``): at every frame of the GPAW
relaxations with the metal, GPAW force on the metal minus tbkit's. Only the metal's force is
used: no C-C term moves with it, so 3ob's C-C error does not enter. Energies anchor the
constant the forces cannot see: E_ins(GPAW) - E_ins(tbkit) of each host, at tbkit's relaxed
geometry (``resultados/``), to first order Σ_C ΔV(r).

Validation is by host: each host's insertion energy is left out in turn (fitted with the
forces of every frame and the other hosts' energies) and predicted. The correction is only
adopted if the left-out predictions are within the phase-1 tolerance; then tb_iones.py
relaxes again with it, which is the real test (the first-order estimate ignores the
relaxation the correction causes).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read
from ase.neighborlist import neighbor_list

# --- Rutas: marcos GPAW con fuerzas, resultados tbkit relajados, energías de inserción ------
HERE = Path(__file__).resolve().parent
FRAMES = HERE / "marcos"
TB = HERE / "resultados"

#: E_ins(GPAW) - E_ins(tbkit) en eV por carpeta (comparacion.md, anfitrión de menor energía y
#: el arranque de menor energía de cada método). Lo que la corrección tiene que añadir.
TARGETS = {"K": {"grafeno_4x4_K": +0.03, "P_GC10_K_s1": +0.37}}
#: Relajación tbkit cuya geometría ancla cada energía (la de menor energía de esa carpeta).
TB_GEOMETRY = {"grafeno_4x4_K": "grafeno_4x4_K", "P_GC10_K_s1": "P_GC10_K_s1_dist"}
#: Marcos de cada anfitrión (sus relajaciones GPAW con el metal).
HOST_FRAMES = {"grafeno_4x4_K": ("grafeno_4x4_K",),
               "P_GC10_K_s1": ("P_GC10_K_s1", "P_GC10_K_s1_dist")}


def metal_neighbours(atoms: Atoms, rc: float):
    """Distances and vectors (metal → C) of every carbon within rc, all images."""
    metal = len(atoms) - 1
    ii, jj, dd, vv = neighbor_list("ijdD", atoms, rc)
    keep = (ii == metal) & (np.array(atoms.get_chemical_symbols())[jj] == "C")
    return dd[keep], vv[keep]


def basis(d, rc, terms):
    """φ_k(r) = (rc - r)^(3+k) and dφ_k/dr, one column per k."""
    x = np.clip(rc - d, 0.0, None)[:, None]
    k = np.arange(terms)[None, :]
    return x ** (3 + k), -(3 + k) * x ** (2 + k)


# --- Filas del ajuste: 3 por marco (fuerza sobre el metal) y 1 por energía de inserción -----
def force_rows(names, rc, terms):
    rows, targets = [], []
    for name in names:
        for frame in json.loads((FRAMES / f"{name}.json").read_text())["marcos"]:
            atoms = Atoms(frame["simbolos"], positions=frame["posiciones"], cell=frame["celda"],
                          pbc=True)
            d, v = metal_neighbours(atoms, rc)
            _, dphi = basis(d, rc, terms)
            # F_metal = -∂/∂R_M Σ ΔV(r) = Σ ΔV'(r) D/r  (D del metal al C).
            rows.append(np.einsum("nk,nx->xk", dphi, v / d[:, None]))
            targets.append(np.array(frame["F_metal_dft"]) - np.array(frame["F_metal_tb"]))
    return np.vstack(rows), np.concatenate(targets)


def energy_row(host, rc, terms):
    atoms = read(TB / f"{TB_GEOMETRY[host]}.extxyz")
    d, _ = metal_neighbours(atoms, rc)
    return basis(d, rc, terms)[0].sum(axis=0)


def fit(metal, hosts_for_energy, rc, terms, energy_weight, ridge):
    a, b = force_rows([f for h in HOST_FRAMES for f in HOST_FRAMES[h]], rc, terms)
    for host in hosts_for_energy:
        a = np.vstack([a, energy_weight * energy_row(host, rc, terms)])
        b = np.append(b, energy_weight * TARGETS[metal][host])
    lhs = a.T @ a + ridge * np.eye(terms)
    return np.linalg.solve(lhs, a.T @ b), a, b


# --- Ajuste con todo y validación dejando fuera la energía de cada anfitrión --------------
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("metal", choices=sorted(TARGETS))
    parser.add_argument("--rc", type=float, default=5.0, help="corte de la corrección, Å")
    parser.add_argument("--terms", type=int, default=2, help="potencias (rc - r)^(3+k)")
    parser.add_argument("--energy-weight", type=float, default=10.0,
                        help="peso de cada energía frente a una componente de fuerza (1/Å)")
    parser.add_argument("--ridge", type=float, default=1e-6, help="regularización")
    args = parser.parse_args(argv)
    hosts = list(TARGETS[args.metal])
    coefficients, a, b = fit(args.metal, hosts, args.rc, args.terms, args.energy_weight,
                             args.ridge)
    forces_a, forces_b = force_rows([f for h in HOST_FRAMES for f in HOST_FRAMES[h]],
                                    args.rc, args.terms)
    print(f"{args.metal}-C, rc {args.rc} Å, {args.terms} términos: c = "
          + ", ".join(f"{c:+.5f}" for c in coefficients))
    print(f"fuerzas sobre el metal: RMS de ΔF {np.sqrt(np.mean(forces_b ** 2)):.3f} → "
          f"{np.sqrt(np.mean((forces_b - forces_a @ coefficients) ** 2)):.3f} eV/Å "
          f"({len(forces_b) // 3} marcos)")
    for host in hosts:
        print(f"  {host}: ΔE_ins pedido {TARGETS[args.metal][host]:+.3f}, ajustado "
              f"{energy_row(host, args.rc, args.terms) @ coefficients:+.3f} eV")
    # Validación: la energía de un anfitrión fuera, predicha por el resto.
    for out in hosts:
        kept = [h for h in hosts if h != out]
        c_out, *_ = fit(args.metal, kept, args.rc, args.terms, args.energy_weight, args.ridge)
        predicted = energy_row(out, args.rc, args.terms) @ c_out
        print(f"  fuera {out}: pedido {TARGETS[args.metal][out]:+.3f}, predicho "
              f"{predicted:+.3f} eV (error {predicted - TARGETS[args.metal][out]:+.3f})")
    r = np.linspace(2.4, args.rc, 14)
    values = basis(r, args.rc, args.terms)[0] @ coefficients
    print("ΔV(r): " + "  ".join(f"{x:.2f}:{y:+.3f}" for x, y in zip(r, values, strict=True)))


if __name__ == "__main__":
    main()

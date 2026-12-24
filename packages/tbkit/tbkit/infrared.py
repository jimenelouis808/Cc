"""Infrared intensities from the tight-binding dipole moment.

The dipole of a finite system in the model is the expectation value of the
same position operator the polarizability uses (:mod:`tbkit.optics`,
:mod:`tbkit.dipoles`):

    μ = Σ_A Q_A (R_A - R_c) - Σ_A p_A        (e·Å)

with Q_A the net Mulliken charges (+ = electrons lost; self-consistent when
the model is SCC) and p_A = Σ_{μν∈A} ρ_μν D_μν the intra-atomic s-p dipoles
of the electrons (zero for a model without ``onsite_dipole``). IR and Raman
therefore come from one consistent response.

Born effective charges ``Z*_{a,ij} = ∂μ_j/∂x_{a,i}`` are central differences
of μ; a mode's IR intensity is ``|∂μ/∂Q_k|² = |Σ_ai Z*_{a,i·} L_k[a,i]|²``,
reported in km/mol (42.2561 km/mol per (D/Å)²/amu, as in ``ase.vibrations``).
Two exact checks are tested: the Born charges of a neutral molecule sum to
zero (moving the whole molecule does not change μ), and symmetry-forbidden
modes have zero intensity.

Scope: finite systems (no Berry-phase polarization for crystals). The
charges are Mulliken charges of a minimal-basis model: intensities are
indicative, relative ones more than absolute.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from ase import Atoms

from .hamiltonian import System
from .params import TBModel

#: km/mol per (D/Å)²/amu (ase.vibrations.infrared) and D per e·Å.
KM_PER_MOL = 42.2561
DEBYE_PER_EA = 4.80320


def dipole_moment(system: System, kT: float = 0.01, onsite_dipoles: bool = True,
                  tol: float = 1e-10) -> np.ndarray:
    """μ (e·Å) of a finite system in its ground state (SCC when the model is)."""
    from .analysis import atomic_charges
    from .dipoles import atomic_dipoles, dipole_matrices, has_dipoles
    from .kpoints import gamma
    from .scc import self_consistent
    from .solver import solve

    if system.periodic:
        raise ValueError("Momento dipolar: solo sistemas finitos.")
    if system.model.scc:
        result = self_consistent(system, kT=kT, tol=tol)
        if not result.converged:
            raise RuntimeError("SCC sin converger: " + result.summary())
        solution, charges = result.solution, result.charges
    else:
        solution = solve(system, *gamma(), kT=kT)
        charges = atomic_charges(solution)
    positions = system.atoms.get_positions()
    centre = positions.mean(axis=0)
    mu = sum(q * (positions[a] - centre) for a, q in charges.items())
    if onsite_dipoles and has_dipoles(system.model):
        c = np.real(solution.vectors[0, 0])
        density = (c * solution.occupations[0, 0]) @ c.T
        mu = mu - atomic_dipoles(system, density, dipole_matrices(system)).sum(axis=0)
    return np.asarray(mu, dtype=float)


def born_charges(atoms: Atoms, model: TBModel, delta: float = 0.005, kT: float = 0.01,
                 onsite_dipoles: bool = True) -> np.ndarray:
    """Z*[a, i, j] = ∂μ_j/∂x_{a,i} (e), central differences."""
    base = atoms.get_positions()
    probe = atoms.copy()
    probe.calc = None
    out = np.zeros((len(atoms), 3, 3))
    for a in range(len(atoms)):
        for i in range(3):
            moments = []
            for step in (delta, -delta):
                positions = base.copy()
                positions[a, i] += step
                probe.set_positions(positions)
                moments.append(dipole_moment(System.build(probe, model), kT, onsite_dipoles))
            out[a, i] = (moments[0] - moments[1]) / (2 * delta)
    return out


@dataclass
class IRResult:
    frequencies: np.ndarray            # internal modes, cm⁻¹
    intensities: np.ndarray            # km/mol
    derivatives: np.ndarray            # (n, 3) ∂μ/∂Q, e/√amu
    born: np.ndarray                   # (N, 3, 3) e
    dipole: np.ndarray                 # μ at the structure, e·Å
    warnings: list[str] = field(default_factory=list)

    def groups(self, tolerance: float = 1.0, threshold: float = 1e-3) -> list[dict]:
        """Degenerate sets with non-negligible intensity (summed)."""
        order = np.argsort(self.frequencies)
        sets: list[list[int]] = []
        for index in order:
            if sets and self.frequencies[index] - self.frequencies[sets[-1][-1]] <= tolerance:
                sets[-1].append(int(index))
            else:
                sets.append([int(index)])
        strongest = max(self.intensities.max(), 1e-30)
        out = []
        for members in sets:
            total = float(self.intensities[members].sum())
            if total >= threshold * strongest:
                out.append({"frequency_cm1": float(np.mean(self.frequencies[members])),
                            "degeneracy": len(members), "intensity_km_mol": total})
        return out

    def summary(self) -> str:
        lines = [f"IR (dipolo del modelo); μ = {np.linalg.norm(self.dipole) * DEBYE_PER_EA:.3f} D",
                 f"{'cm⁻¹':>9} {'deg':>4} {'km/mol':>10}"]
        for g in self.groups():
            lines.append(f"{g['frequency_cm1']:9.1f} {g['degeneracy']:4d} "
                         f"{g['intensity_km_mol']:10.3g}")
        lines += [f"AVISO: {w}" for w in self.warnings]
        return "\n".join(lines)


def infrared(atoms: Atoms, model: TBModel, kT: float = 0.01, delta: float = 0.005,
             phonon_delta: float = 0.005, phonons: Optional[tuple] = None,
             onsite_dipoles: bool = True) -> IRResult:
    """IR intensities of a finite, relaxed structure under ``model``.

    ``phonons=(frequencies, L)`` takes modes from elsewhere (QE, GPAW); the
    model then gives only the dipole (and needs no repulsive term).
    """
    from .raman import internal_modes, phonons_for

    if atoms.get_pbc().any():
        raise ValueError("IR: solo sistemas finitos (sin polarización de Berry).")
    warnings: list[str] = []
    atoms = atoms.copy()
    frequencies, modes = phonons_for(atoms, model, 12, kT, phonon_delta, phonons, warnings)
    internal = internal_modes(atoms, frequencies, warnings)
    total_charge = 0.0
    z = born_charges(atoms, model, delta, kT, onsite_dipoles)
    residual = np.abs(z.sum(axis=0) - total_charge * np.eye(3)).max()
    if residual > 1e-3:
        warnings.append(f"Regla de la suma de las cargas de Born incumplida en {residual:.1e} e "
                        "(convergencia SCC o paso de diferencias).")
    derivatives = np.einsum("aij,mai->mj", z, modes[internal])
    intensities = np.sum(derivatives ** 2, axis=1) * DEBYE_PER_EA ** 2 * KM_PER_MOL
    mu = dipole_moment(System.build(atoms, model), kT, onsite_dipoles)
    return IRResult(frequencies[internal], intensities, derivatives, z, mu, warnings)


def ir_spectrum(result: IRResult, grid: Optional[np.ndarray] = None, fwhm: float = 10.0
                ) -> tuple[np.ndarray, np.ndarray]:
    """Lorentzian-broadened absorption (km/mol per cm⁻¹)."""
    grid = np.arange(0.0, max(result.frequencies.max(), 100.0) + 200, 1.0) if grid is None \
        else np.asarray(grid, float)
    half = fwhm / 2
    shape = half / np.pi / ((grid[:, None] - result.frequencies[None, :]) ** 2 + half ** 2)
    return grid, shape @ result.intensities


# --------------------------------------------------------------------------
# Wires and slabs: the dipole along the open (non-periodic) directions
# --------------------------------------------------------------------------

def axial_dipole(system: System, dq=None, nk: int = 12, U=None) -> float:
    """Dipole per cell along a wire's periodic axis (e·Å), by the Berry phase of the
    occupied bands (King-Smith and Vanderbilt), defined modulo ``2|L|`` (spin pairs).

    The same position operator as everywhere else in tbkit: point orbitals on their atoms in
    the Mulliken form, ``⟨μ|e^{-ibz}|ν⟩ ≈ ½ S_μν (e^{-ibz_μ} + e^{-ibz_ν})``, so the link
    between neighbouring k of the string is ``C(k)† ½[D S(k+b) + S(k) D] C(k+b)`` with
    ``D = diag(e^{-2πi s_μ/nk})`` (``s_μ`` the orbital's fractional coordinate along the axis,
    as the atoms are placed), plus the intra-atomic s-p dipoles of the k-summed density when
    the model has them, plus the valence charges ``Σ n0_A s_A`` of the ions. A molecule alone
    in a long cell gives exactly its Mulliken dipole (tested).

    ``dq``: the converged SCC Δq (electrons per model atom; :class:`tbkit.scc.SCCResult`), whose
    shifts ``γ Δq`` enter H; None for a model without SCC. Occupations by filling at T = 0: the
    lowest ``N/2`` bands at every k. A half-filled band (an odd electron count) is taken alone,
    with weight ½, and must be separated from its neighbours along the whole string; anything
    else partly filled refuses. Derivatives (Born charges) need differences, not values:
    compare with :func:`axial_dipole_difference`."""
    from scipy.linalg import eigh

    from .dipoles import atomic_dipoles, dipole_matrices, has_dipoles
    from .hubbard import _neutral
    from .scc import gamma_matrix

    pbc = np.asarray(system.atoms.get_pbc(), dtype=bool)
    if pbc.sum() != 1:
        raise ValueError("axial_dipole: hace falta exactamente un eje periódico (un hilo).")
    axis = int(np.flatnonzero(pbc)[0])
    cell = np.asarray(system.atoms.cell)
    length = float(np.linalg.norm(cell[axis]))
    reciprocal = np.linalg.inv(cell).T                    # filas: a*_i con a_i·a*_j = δ_ij
    atoms_idx = system.basis.atoms
    owner = np.array([atoms_idx.index(o.atom) for o in system.basis.orbitals])
    s_atom = system.atoms.get_positions()[atoms_idx] @ reciprocal[axis]
    s_orb = s_atom[owner]
    shift = np.zeros(system.basis.size)
    if dq is not None:
        shift = (gamma_matrix(system, U) @ np.asarray(dq, dtype=float))[owner]
    electrons = system.electrons
    pairs, odd = divmod(round(electrons), 2)
    if abs(electrons - round(electrons)) > 1e-9:
        raise ValueError("axial_dipole: número de electrones fraccionario.")
    # Cadena de k a lo largo del eje: H(k) y S(k) con los desplazamientos del SCC.
    ks = [np.eye(3)[axis] * j / nk for j in range(nk)]
    states, overlaps, density = [], [], np.zeros((system.basis.size,) * 2)
    for k in ks:
        h, s = system.hamiltonian(k, extra_onsite=shift)
        s = np.eye(len(h)) if s is None else s
        e, c = eigh(h, s)
        if odd and (e[pairs] - e[pairs - 1] < 1e-4 or e[pairs + 1] - e[pairs] < 1e-4):
            raise ValueError("axial_dipole: la banda semillena no está separada de sus vecinas.")
        states.append(c)
        overlaps.append(s)
        occ = c[:, :pairs]
        density = density + 2.0 * np.real(occ @ occ.conj().T) / nk
        if odd:
            density = density + np.real(np.outer(c[:, pairs], c[:, pairs].conj())) / nk
    d = np.exp(-2j * np.pi * s_orb / nk)

    def link(j, bands):
        a, b = states[j][:, bands], states[(j + 1) % nk][:, bands]
        s_next = overlaps[(j + 1) % nk]
        # El último enlace cierra la cadena: k_nk = k_0 + G, con la misma matriz (convención I).
        m = 0.5 * (d[:, None] * s_next + overlaps[j] * d[None, :])
        return a.conj().T @ m @ b

    phase_full = -np.angle(np.prod([np.linalg.det(link(j, slice(0, pairs)))
                                    for j in range(nk)]))
    phase = 2.0 * phase_full
    if odd:
        phase += -np.angle(np.prod([link(j, slice(pairs, pairs + 1))[0, 0]
                                    for j in range(nk)]))
    # Dipolo fraccionario: iones (valencia neutra) menos electrones (fase / 2π por espín).
    n0 = _neutral(system)
    ions = sum(n0[system.basis.of_atom(a).start:system.basis.of_atom(a).stop].sum() * s
               for a, s in zip(atoms_idx, s_atom, strict=True))
    mu = length * (ions - phase / (2 * np.pi))
    if has_dipoles(system.model):
        unit = cell[axis] / length
        mu -= float(atomic_dipoles(system, density, dipole_matrices(system)).sum(axis=0) @ unit)
    return float(mu)


def axial_dipole_difference(a: float, b: float, length: float) -> float:
    """``a - b`` for two :func:`axial_dipole` values, folded into ``(-|L|, |L|]`` (the Berry
    phase fixes the dipole only modulo ``2|L|``): for the small differences of a derivative."""
    diff = a - b
    return float(diff - 2 * length * np.round(diff / (2 * length)))


def open_dipole(atoms: Atoms, calc) -> np.ndarray:
    """μ (e·Å) along the non-periodic axes of a wire or slab, NaN along periodic ones.

    ``calc`` is a :class:`tbkit.calculator.TBCalculator` that has just computed
    ``atoms``: its Mulliken charges (self-consistent with an SCC model) and, if the
    model has them, the intra-atomic s-p dipoles from the density summed over k.
    Along an open axis the position is single-valued (no atom is wrapped there), so
    ``Σ Q_A x_A`` is the dipole of the cell; along a periodic axis it is not (it
    would need the Berry phase), and is left out. In a gapless model the axial
    response is metallic anyway; the transverse one stays finite."""
    from .dipoles import atomic_dipoles, has_dipoles

    pbc = np.asarray(atoms.get_pbc(), bool)
    charges = calc.results["charges"]
    positions = atoms.get_positions()
    mu = (charges[:, None] * (positions - positions.mean(axis=0))).sum(axis=0)
    solution = calc.last_solution
    if has_dipoles(calc.model):
        density = np.zeros(solution.vectors.shape[2:3] * 2)
        for s in range(solution.nspin):
            for k, w in enumerate(solution.weights):
                c = solution.vectors[s, k]
                density = density + w * np.real((c * solution.occupations[s, k]) @ c.conj().T)
        mu = mu - atomic_dipoles(solution.system, density).sum(axis=0)
    return np.where(pbc, np.nan, mu)


def born_rows(atoms: Atoms, make_calc, folder, indices=None, delta: float = 0.005,
              part: tuple = (0, 1), axial_nk: Optional[int] = None) -> np.ndarray | None:
    """Born charges ``Z*[a, i, j] = ∂μ_j/∂x_{a,i}`` (e) of ``indices`` for a periodic
    or finite structure, j along the open axes (NaN along periodic ones), with the
    dipole of each ±δ displacement cached in ``folder`` (``z_A_C_S.npy``): resumable,
    and ``part=(r, n)`` shares the work as :func:`tbkit.modes.hessian_rows` does.
    Returns (len(indices), 3, 3), or None from a part that stops early.

    ``axial_nk``: for a wire, also j along its axis, from the Berry-phase dipole of
    :func:`axial_dipole` on a string of that many k (the IR of light polarised along the
    wire); cached as ``zb_A_C_S.npy``, never mixed with the transverse-only files."""
    from pathlib import Path

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    indices = list(range(len(atoms))) if indices is None else [int(i) for i in indices]
    base = atoms.get_positions()
    calc = None                      # one per process: the SCC starts from the last charges
    pbc = np.asarray(atoms.get_pbc(), dtype=bool)
    axial = axial_nk is not None and pbc.sum() == 1
    stem = "zb" if axial else "z"
    axis = int(np.flatnonzero(pbc)[0]) if axial else None
    length = float(np.linalg.norm(atoms.cell[axis])) if axial else None
    jobs = [(a, c, s) for a in indices for c in range(3) for s in (1, -1)]
    for k, (a, c, sign) in enumerate(jobs):
        if k % part[1] != part[0]:
            continue
        path = folder / f"{stem}_{a:04d}_{c}_{'p' if sign > 0 else 'm'}.npy"
        if path.exists():
            continue
        probe = atoms.copy()
        positions = base.copy()
        positions[a, c] += sign * delta
        probe.set_positions(positions)
        calc = calc or make_calc()
        probe.calc = calc
        probe.get_potential_energy()
        mu = open_dipole(probe, calc)
        if axial:
            # Dipolo a lo largo del eje por la fase de Berry de las bandas ocupadas.
            mu[axis] = axial_dipole(calc.last_solution.system, calc._dq, nk=axial_nk)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, np.concatenate([mu, calc.results["charges"]]))
        tmp.replace(path)
    out = np.zeros((len(indices), 3, 3))
    for r, a in enumerate(indices):
        for c in range(3):
            pair = [folder / f"{stem}_{a:04d}_{c}_{t}.npy" for t in ("p", "m")]
            if not all(x.exists() for x in pair):
                return None
            plus, minus = np.load(pair[0])[:3], np.load(pair[1])[:3]
            out[r, c] = (plus - minus) / (2 * delta)
            if axial:
                out[r, c, axis] = axial_dipole_difference(plus[axis], minus[axis],
                                                          length) / (2 * delta)
    return out


def born_field_prefix(atoms: Atoms, model: TBModel, wire: Optional[bool] = None) -> str:
    """Name stem of :func:`born_by_field`'s cached ±E force files for these atoms:
    ``"force_wire"`` when the SCC sums γ with open sides (a wire, by default), else
    ``"force"``. A cache made with the other boundary is never reused."""
    from .scc import boundary

    open_sides = boundary(System.build(atoms, model)) == "wire" if wire is None else bool(wire)
    return "force_wire" if open_sides else "force"


def born_by_field(atoms: Atoms, model: TBModel, kmesh: int = 4, kT: float = 0.05,
                  field: float = 0.002, folder=None, U=None,
                  tol: float = 1e-10, wire: Optional[bool] = None, images: int = 300) -> np.ndarray:
    """Born charges ``Z*[a, i, j] = ∂F_{a,i}/∂E_j`` from ±E along each open axis j: the
    same tensor as :func:`born_rows` (``∂μ_j/∂x_{a,i}``, by the Maxwell relation of the
    energy in a field) at the cost of 2 SCC solutions per open axis instead of 6 per atom.

    The field couples to the position operator ``μ`` is built from (charges, and the
    intra-atomic dipoles when the model has them): ``e E·(R_A - R_c)`` on the atom's
    orbitals and ``e E·⟨μ|r - R_A|ν⟩`` within it, with the SCC of the ground state as the
    only screening -- exactly the functional whose displaced dipoles :func:`born_rows`
    differentiates. The forces at fixed density then take the field's explicit term
    ``Q_A E`` (``D`` is atom-fixed and carries none). An SCC model and a neutral structure
    are required; j along a periodic axis is NaN, as in :func:`born_rows`.

    ``kmesh``: points per periodic axis (``tbkit.kpoints.mesh`` of the System, as the
    calculator uses). ``folder``: each ±E force set is saved there
    (``force_<axis>_<p|m>.npy``) and reused.

    ``wire``: how γ is summed for a structure with one periodic axis. ``None`` (default)
    follows the SCC (:func:`tbkit.scc.boundary`: open sides, unless the atoms ask for the
    supercell); ``True`` forces the open-sided γ of :func:`tbkit.dipoles.wire_gamma`
    (``images`` each way); ``False`` the Ewald supercell, whose image wires beside the wire
    make Z* depend on the vacuum (11 % in a pyridine stack between 3 and 12 Å). With the open
    sides the files are ``force_wire_<axis>_<p|m>.npy``.
    """
    from pathlib import Path

    from .dipoles import atom_projector, dipole_matrices, has_dipoles
    from .kpoints import mesh
    from .scc import energy_and_forces, self_consistent

    if not model.scc:
        raise ValueError("born_by_field necesita un modelo SCC (cargas autoconsistentes).")
    system = System.build(atoms, model)
    if abs(system.electrons - round(system.electrons)) > 1e-9:
        raise ValueError("born_by_field: estructura con carga fraccionaria.")
    pbc = np.asarray(atoms.get_pbc(), dtype=bool)
    kpts, weights = mesh(system, kmesh) if system.periodic else (None, None)
    d = dipole_matrices(system) if has_dipoles(model) else None
    projector = atom_projector(system)
    model_atoms = system.basis.atoms
    cell = np.asarray(atoms.cell)
    folder = Path(folder) if folder is not None else None
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
    from .scc import boundary

    gamma = gamma_gradient = None
    open_sides = boundary(system) == "wire" if wire is None else bool(wire)
    if open_sides and wire is not None:
        from .dipoles import wire_gamma

        gamma, gamma_gradient = wire_gamma(system, U, images)
    elif not open_sides and boundary(system) == "wire":
        from .ewald import periodic_gamma
        from .scc import _u_atom

        gamma, gamma_gradient = periodic_gamma(system.atoms.get_positions()[system.basis.atoms],
                                               np.asarray(atoms.cell), _u_atom(system, U))
    prefix = "force_wire" if open_sides else "force"
    born = np.full((len(atoms), 3, 3), np.nan)
    dq_start = None
    for axis in range(3):
        if pbc[axis]:
            continue
        direction = np.zeros(3)
        direction[axis] = 1.0
        if system.periodic and any(abs(float(direction @ cell[a])) > 1e-9
                                   for a in range(3) if pbc[a]):
            raise ValueError(f"El eje abierto {'xyz'[axis]} no es perpendicular a los "
                             "periódicos: alinea el eje periódico con un eje cartesiano.")
        forces = []
        for sign, tag in ((1.0, "p"), (-1.0, "m")):
            path = folder / f"{prefix}_{axis}_{tag}.npy" if folder is not None else None
            if path is not None and path.exists():
                forces.append(np.load(path))
                continue
            e_field = sign * field * direction
            onsite = None if d is None else \
                np.einsum("am,x,xmn->mn", projector, e_field, d)
            result = self_consistent(system, U=U, kT=kT, tol=tol, field=e_field,
                                     kpts=kpts, weights=weights, initial_dq=dq_start,
                                     onsite_matrix=onsite, gamma=gamma)
            if not result.converged:
                raise RuntimeError(f"SCC sin converger con E {'xyz'[axis]} {tag}.")
            dq_start = result.dq
            _, f, _ = energy_and_forces(result, gamma_gradient=gamma_gradient)
            f = np.array(f)
            charges = -result.dq                       # net charge, + = electrons lost
            for index, atom in enumerate(model_atoms):
                f[atom] += charges[index] * e_field    # the field's own pull, Q_A E
            if path is not None:
                tmp = path.with_suffix(".tmp.npy")
                np.save(tmp, f)
                tmp.replace(path)
            forces.append(f)
        born[:, :, axis] = (forces[0] - forces[1]) / (2.0 * field)
    return born


def mode_intensities(born: np.ndarray, modes: np.ndarray, sum_rule: bool = True
                     ) -> tuple[np.ndarray, dict]:
    """IR intensities (km/mol) of ``modes`` (n, N, 3; L as in ``Vibrations.modes``)
    from Born charges (N, 3, 3), summed over the axes where Z* is finite. With
    ``sum_rule`` the residual ``Σ_a Z*_a`` (zero for a neutral cell: a rigid
    translation does not change μ) is removed evenly from every atom first; its
    size is returned as a check of the finite differences (or of an embedding)."""
    axes = [j for j in range(3) if np.isfinite(born[:, :, j]).all()]
    z = born[:, :, axes]
    residual = z.sum(axis=0)
    if sum_rule:
        z = z - residual[None] / len(z)
    derivatives = np.einsum("aij,mai->mj", z, modes)
    intensities = np.sum(derivatives ** 2, axis=1) * DEBYE_PER_EA ** 2 * KM_PER_MOL
    return intensities, {"axes": axes, "sum_rule_residual_e": float(np.abs(residual).max())}

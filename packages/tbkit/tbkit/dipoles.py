"""Intra-atomic dipoles: the part of the optical response point charges miss.

With orbitals as points, the position operator is ``R_μν = ½(R_μ + R_ν) S_μν``
and the screened response moves only atomic charges. An atom then cannot
polarise perpendicular to a chain or out of the plane of a flat molecule:
α⊥ is exactly zero in HCN, α_zz in benzene. What is missing is the dipole
between the s and p orbitals of the same atom,

    ⟨s|r_α|p_β⟩ = d δ_αβ,    d = (1/√3) ∫ R_s(r) R_p(r) r³ dr,

one number per element, computed from the free atom's valence radial
functions (GPAW's all-electron atom, PBE; :func:`tbkit.references.gpaw_onsite_dipole`)
and stored as ``onsite_dipole`` in the parameter file, as a magnitude.

**Its sign** depends on the phase convention of the model's p orbitals
relative to its s orbitals, which a parameter set fixes only implicitly
(through the signs of ssσ and spσ). It is therefore taken from the model
itself: in the lowest σ orbital of a two-atom probe, the electrons of each
atom shift towards the bond; ``sign(d) = sign(c_s c_pz)`` on the atom whose
partner lies along +z. The same model with its p orbitals flipped (every
spσ negated) gives the same polarizability.

**Screening.** The induced density is represented by atomic charges δq_A and
atomic dipoles δp_A (electrons; δp_A = Σ_{μν∈A} δρ_μν D_μν). Their
interaction extends the Klopman-Ohno γ of :mod:`tbkit.scc`: with
``v(R) = C/√(|R|² + a²)`` between the smeared distributions of A and B,

* charge-charge ``v``, charge(A)-dipole(B) ``-∇v(R_A - R_B)``,
* dipole(A)-charge(B) ``+∇v``, dipole-dipole ``-∇∇v``,
* on the same atom, dipole-dipole ``C/a³`` (the self-energy of a dipole) and
  no charge-dipole term.

No parameter is added: ``a`` is the one γ already uses (from U). The ground
state is left as the model was fitted (monopole SCC); the dipole terms act
on the changes δM the field induces. :func:`tbkit.scc.self_consistent` with
``dipoles=True`` solves the same functional by finite field, the check of
the linear response.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from ase import Atoms

from .hamiltonian import System
from .params import TBModel

COULOMB = 14.399645
_AXIS = {"px": 0, "py": 1, "pz": 2}


def _probe_sign(model: TBModel, element: str) -> float:
    """sign(c_s c_pz) of ``element`` in the lowest σ orbital of a two-atom probe."""
    from .solver import solve

    partner = "H" if "H" in model.orbitals else element
    distance = 1.1 if partner == "H" else 1.4
    probe = Atoms([element, partner], positions=[[0, 0, 0], [0, 0, distance]])
    solution = solve(System.build(probe, model))
    basis = System.build(probe, model).basis
    first = basis.of_atom(0)
    names = model.orbitals[element]
    s_index = first.start + names.index("s")
    z_index = first.start + names.index("pz")
    c = np.real(solution.vectors[0, 0])
    for n in range(c.shape[1]):             # lowest orbital with s and pz on the atom
        if abs(c[s_index, n]) > 1e-3 and abs(c[z_index, n]) > 1e-3:
            return float(np.sign(c[s_index, n] * c[z_index, n]))
    raise ValueError(f"{element}: no hay orbital σ con s y p_z para fijar el signo de d.")


_SIGNED: dict[int, tuple[TBModel, dict[str, float]]] = {}


def signed_dipoles(model: TBModel) -> dict[str, float]:
    """``onsite_dipole`` with the sign the model's orbital convention requires (Å).

    Cached per model object (the probe costs two small diagonalisations).
    """
    cached = _SIGNED.get(id(model))
    if cached is not None and cached[0] is model:
        return cached[1]
    out = {}
    for element, magnitude in model.onsite_dipole.items():
        orbitals = model.orbitals.get(element, ())
        if magnitude and "s" in orbitals and "pz" in orbitals:
            out[element] = abs(float(magnitude)) * _probe_sign(model, element)
    if len(_SIGNED) > 64:
        _SIGNED.clear()
    _SIGNED[id(model)] = (model, out)
    return out


def has_dipoles(model: TBModel) -> bool:
    return any(model.onsite_dipole.get(el) for el in model.orbitals
               if {"s", "pz"} <= set(model.orbitals[el]))


def dipole_matrices(system: System) -> np.ndarray:
    """``D[α]_μν = ⟨μ|r_α - R_A|ν⟩`` for μ, ν on the same atom A: shape (3, n, n), Å."""
    n = system.basis.size
    out = np.zeros((3, n, n))
    signed = signed_dipoles(system.model)
    symbols = system.atoms.get_chemical_symbols()
    for atom in system.basis.atoms:
        d = signed.get(symbols[atom])
        if not d:
            continue
        block = system.basis.of_atom(atom)
        names = system.model.orbitals[symbols[atom]]
        s = block.start + names.index("s")
        for name, axis in _AXIS.items():
            if name in names:
                p = block.start + names.index(name)
                out[axis, s, p] = out[axis, p, s] = d
    return out


def atom_projector(system: System) -> np.ndarray:
    """(n_atoms, n_orbitals): 1 where the orbital belongs to the atom."""
    atoms = system.basis.atoms
    owner = np.array([atoms.index(o.atom) for o in system.basis.orbitals])
    projector = np.zeros((len(atoms), system.basis.size))
    projector[owner, np.arange(system.basis.size)] = 1.0
    return projector


def atomic_dipoles(system: System, density: np.ndarray, d_matrices: Optional[np.ndarray] = None
                   ) -> np.ndarray:
    """``p_A = Σ_{μν∈A} ρ_μν D_μν`` (electrons·Å), shape (n_atoms, 3)."""
    d_matrices = dipole_matrices(system) if d_matrices is None else d_matrices
    projector = atom_projector(system)
    return np.einsum("am,xmn,mn->ax", projector, d_matrices, np.real(density))


def _geometry_blocks(system: System, U=None):
    """γ (N, N), ∇v (N, N, 3) and ∇∇v (N, N, 3, 3) of the Klopman-Ohno kernel."""
    from .scc import gamma_matrix

    gamma = gamma_matrix(system, U)
    atoms = system.basis.atoms
    positions = system.atoms.get_positions()[atoms]
    diagonal = np.diag(gamma)                              # γ_AA = U_A = C/a_A
    ubar = 0.5 * (diagonal[:, None] + diagonal[None, :])
    a2 = (COULOMB / ubar) ** 2
    vectors = positions[:, None, :] - positions[None, :, :]          # R_A - R_B
    base = np.sum(vectors ** 2, axis=-1) + a2
    grad = -COULOMB * vectors * base[..., None] ** -1.5               # ∇v(R_A - R_B)
    hessian = COULOMB * (3 * vectors[..., :, None] * vectors[..., None, :]
                         * base[..., None, None] ** -2.5
                         - np.eye(3) * base[..., None, None] ** -1.5)
    return gamma, grad, hessian


def _dipole_blocks(grad, hessian, onsite: bool):
    """Charge-dipole (N, 3N), dipole-charge (3N, N), dipole-dipole (3N, 3N) blocks."""
    n = len(grad)
    q_p = np.zeros((n, 3 * n))
    p_q = np.zeros((3 * n, n))
    p_p = np.zeros((3 * n, 3 * n))
    for x in range(3):
        q_p[:, x::3] = -grad[..., x]                       # q_A with p_B
        p_q[x::3, :] = grad[..., x]                        # p_A with q_B
        for y in range(3):
            p_p[x::3, y::3] = -hessian[..., x, y]
    if not onsite:
        for atom in range(n):
            p_p[3 * atom:3 * atom + 3, 3 * atom:3 * atom + 3] = 0.0
    return q_p, p_q, p_p


def multipole_kernel(system: System, U=None) -> np.ndarray:
    """Interaction between atomic charges and dipoles, (4N, 4N), eV per e² (Å)."""
    gamma, grad, hessian = _geometry_blocks(system, U)
    q_p, p_q, p_p = _dipole_blocks(grad, hessian, onsite=True)
    return np.block([[gamma, q_p], [p_q, p_p]])


def has_extra(model: TBModel) -> bool:
    return any(model.extra_polarizability.get(el) for el in model.orbitals)


def extra_alphas(system: System) -> np.ndarray:
    """Extra atomic polarizability of each model atom (Å³)."""
    symbols = system.atoms.get_chemical_symbols()
    return np.array([float(system.model.extra_polarizability.get(symbols[a], 0.0))
                     for a in system.basis.atoms])


def response_kernel(system: System, U=None, dipoles: bool = True, extra: bool = True
                    ) -> np.ndarray:
    """Kernel over the active channels: charges, [intra-atomic dipoles], [extra dipoles].

    The extra dipoles (``model.extra_polarizability``) interact like the
    intra-atomic ones with every other atom's charges and dipoles, and not at
    all on their own atom: their self-energy is already inside the atomic
    polarizability they represent.
    """
    gamma, grad, hessian = _geometry_blocks(system, U)
    q_p, p_q, p_p = _dipole_blocks(grad, hessian, onsite=True)
    _, _, x_x = _dipole_blocks(grad, hessian, onsite=False)
    rows = [[gamma]]
    if dipoles:
        rows = [[gamma, q_p], [p_q, p_p]]
    if extra:
        # q-p' and p'-q have no on-site part (∇v(0) = 0) anyway.
        if dipoles:
            rows = [[gamma, q_p, q_p], [p_q, p_p, x_x], [p_q, x_x, x_x]]
        else:
            rows = [[gamma, q_p], [p_q, x_x]]
    return np.block(rows)


def transition_multipoles(system: System, c: np.ndarray, sc: np.ndarray, active: np.ndarray,
                          passive: np.ndarray, d_matrices: np.ndarray) -> np.ndarray:
    """(4N, n_active, n_passive): Mulliken charges then dipoles of each transition n→m."""
    projector = atom_projector(system)
    q = 0.5 * np.einsum("am,mn,mk->ank", projector, c[:, active], sc[:, passive]) \
        + 0.5 * np.einsum("am,mn,mk->ank", projector, sc[:, active], c[:, passive])
    # p_A^{nm} = Σ_{μν∈A} c_μn D_μν c_νm (D is block-diagonal by atom)
    dc = np.einsum("xmv,vk->xmk", d_matrices, c[:, passive])
    p = np.einsum("am,mn,xmk->axnk", projector, c[:, active], dc)
    n_atoms = projector.shape[0]
    return np.concatenate([q, p.reshape(n_atoms * 3, len(active), len(passive))], axis=0)


# --------------------------------------------------------------------------
# Finite field: the check of the linear response
# --------------------------------------------------------------------------

def _solve(system: System, shift: np.ndarray, extra: np.ndarray, charge: float, kT: float):
    """Γ solution with orbital shifts (Mulliken form) and an extra on-site matrix."""
    from scipy.linalg import eigh

    from .scc import _package

    h, s = system.hamiltonian((0, 0, 0))
    if s is None:
        h = h + np.diag(shift) + extra
        e, c = eigh(h)
    else:
        h = h + 0.5 * s * (shift[:, None] + shift[None, :]) + extra
        e, c = eigh(h, s)
    return _package(system, e, c, s, charge, kT)


def _multipoles(solution, system: System, neutral_atom: np.ndarray, d_matrices: np.ndarray):
    from .analysis import populations

    pops = populations(solution).sum(axis=0)
    projector = atom_projector(system)
    dq = projector @ pops - neutral_atom
    c = np.real(solution.vectors[0, 0])
    density = (c * solution.occupations[0, 0]) @ c.T
    return dq, atomic_dipoles(system, density, d_matrices)


def polarizability_finite_field(system: System, field: float = 0.002, kT: float = 0.01,
                                U=None, ground_scc: Optional[bool] = None, tol: float = 1e-10,
                                mixing: float = 0.3, max_iter: int = 500,
                                onsite_dipoles: bool = True,
                                extra_polarizability: bool = True) -> np.ndarray:
    """α (Å³) by ±E with self-consistent charges, intra-atomic and extra dipoles.

    The functional is the ground state's (monopole SCC when ``ground_scc``,
    the model's ``scc`` flag by default; bare otherwise) plus the multipole
    interaction of the changes δM = M - M_ground, charge-charge excluded
    when the ground state already counts it; each extra dipole responds as
    ``p' = -(α/C) w'`` to its local field. The second derivative of this
    functional is what :func:`tbkit.optics.polarizability_linear_response`
    computes in one step.
    """
    from .hubbard import _neutral
    from .scc import anderson, gamma_matrix, self_consistent
    from .solver import solve

    if system.periodic:
        raise ValueError("Campo finito con dipolos: solo sistemas finitos.")
    ground_scc = system.model.scc if ground_scc is None else ground_scc
    dipoles = onsite_dipoles and has_dipoles(system.model)
    extra = extra_polarizability and has_extra(system.model)
    d_matrices = dipole_matrices(system) if dipoles else np.zeros((3,) + (system.basis.size,) * 2)
    kernel = response_kernel(system, U, dipoles, extra)
    atoms = system.basis.atoms
    n = len(atoms)
    gamma = gamma_matrix(system, U)
    projector = atom_projector(system)
    owner = np.argmax(projector, axis=0)
    neutral_atom = projector @ _neutral(system)
    if ground_scc:
        ground = self_consistent(system, U=U, kT=kT, tol=tol).solution
        kernel = kernel.copy()
        kernel[:n, :n] = 0.0                     # counted by the ground functional
    else:
        ground = solve(system, kT=kT)
    dq0, p0 = _multipoles(ground, system, neutral_atom, d_matrices)
    blocks0 = [dq0] + ([p0.ravel()] if dipoles else []) + ([np.zeros(3 * n)] if extra else [])
    m0 = np.concatenate(blocks0)
    alphas = np.repeat(extra_alphas(system), 3) if extra else None
    positions = system.atoms.get_positions()[atoms]
    centred = positions - positions.mean(axis=0)
    alpha = np.zeros((3, 3))
    for axis in range(3):
        moments = []
        for sign in (1.0, -1.0):
            e_field = np.zeros(3)
            e_field[axis] = sign * field
            m_in = m0.copy()
            inputs, residuals = [], []
            for _ in range(max_iter):
                potential = kernel @ (m_in - m0)
                shift_atom = potential[:n] + centred @ e_field
                if ground_scc:
                    shift_atom = shift_atom + gamma @ m_in[:n]
                offset = n
                extra_matrix = np.zeros((system.basis.size,) * 2)
                if dipoles:
                    w = potential[offset:offset + 3 * n].reshape(n, 3) + e_field
                    extra_matrix = np.einsum("am,ax,xmn->mn", projector, w, d_matrices)
                    offset += 3 * n
                solution = _solve(system, shift_atom[owner], extra_matrix, 0.0, kT)
                dq, p = _multipoles(solution, system, neutral_atom, d_matrices)
                out = [dq] + ([p.ravel()] if dipoles else [])
                if extra:
                    local = potential[offset:] + np.tile(e_field, n)
                    out.append(-alphas / COULOMB * local)
                m_out = np.concatenate(out)
                residual = m_out - m_in
                if np.abs(residual).max() < tol:
                    break
                inputs = (inputs + [m_in])[-6:]
                residuals = (residuals + [residual])[-6:]
                m_in = anderson(inputs, residuals, mixing)
            else:
                raise RuntimeError("Campo finito con dipolos: sin converger.")
            moment = dq @ centred
            if dipoles:
                moment = moment + p.sum(axis=0)
            if extra:
                moment = moment + m_out[offset:].reshape(n, 3).sum(axis=0)
            moments.append(-moment)
        alpha[:, axis] = (moments[0] - moments[1]) / (2 * field)
    return 0.5 * (alpha + alpha.T) * COULOMB


# --------------------------------------------------------------------------
# Wires: one periodic axis, the other two truly open
# --------------------------------------------------------------------------

def _wire_axis(system: System) -> tuple[int, np.ndarray]:
    """The single lattice axis of a wire (:func:`tbkit.scc._wire_axis_index`: vacuum axes
    declared periodic do not count) and its lattice vector."""
    from .scc import _wire_axis_index

    axis = _wire_axis_index(system)
    if axis is None:
        raise ValueError("Hilo: hace falta exactamente un eje periódico.")
    return axis, np.asarray(system.atoms.cell[axis], dtype=float)


def _wire_sums(system: System, U, images: int, hessian: bool):
    """γ of a wire (n = 0 plus the images along the axis, line-charge tail subtracted), the
    n = 0 gradient and Hessian of v and the image parts of both (Hessians None without
    ``hessian``). ``grad[A, B] = ∂γ_AB/∂R_A``."""
    axis, lattice = _wire_axis(system)
    gamma0, grad0, hess0 = _geometry_blocks(_finite_copy(system), U)
    atoms = system.basis.atoms
    positions = system.atoms.get_positions()[atoms]
    diagonal = np.diag(gamma0)
    ubar = 0.5 * (diagonal[:, None] + diagonal[None, :])
    a2 = (COULOMB / ubar) ** 2
    vectors = positions[:, None, :] - positions[None, :, :]
    length = float(np.linalg.norm(lattice))
    gamma = gamma0.copy()
    grad_img = np.zeros_like(grad0)
    hess_img = np.zeros_like(hess0) if hessian else None
    eye = np.eye(3)
    for n in range(1, images + 1):
        for sign in (1.0, -1.0):
            # Imagen n del eje: vector entre átomos desplazado n celdas
            r = vectors - sign * n * lattice
            base = np.sum(r ** 2, axis=-1) + a2
            gamma += COULOMB * base ** -0.5
            grad_img += -COULOMB * r * base[..., None] ** -1.5
            if hessian:
                hess_img += COULOMB * (3 * r[..., :, None] * r[..., None, :]
                                       * base[..., None, None] ** -2.5
                                       - eye * base[..., None, None] ** -1.5)
        # Cola de línea de carga: igual para todo par, se cancela con Σ δq = 0
        gamma -= 2 * COULOMB / (n * length)
    return gamma, grad0, (hess0 if hessian else None), grad_img, hess_img


def wire_gamma(system: System, U=None, images: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """The charge-charge γ of a wire with truly open sides and its gradient
    ``∂γ_AB/∂R_A`` (N, N, 3): :func:`tbkit.ewald.wire_gamma` on the model atoms (the q-q block
    of :func:`wire_kernel`). The SCC of a wire uses it by default (:func:`tbkit.scc.boundary`)."""
    from .ewald import wire_gamma as sums
    from .scc import _u_atom

    axis, lattice = _wire_axis(system)
    positions = system.atoms.get_positions()[system.basis.atoms]
    return sums(positions, lattice, _u_atom(system, U), images)


def wire_kernel(system: System, U=None, dipoles: bool = True, extra: bool = True,
                images: int = 300) -> np.ndarray:
    """:func:`response_kernel` of a wire: one periodic axis, the other two open.

    The periodic SCC (:mod:`tbkit.ewald`) treats the open directions as a supercell, so in
    a field across a wire every induced charge also sees the induced dipoles of the image
    wires beside it (a 2D array of polarised wires, tinfoil boundary): for a wide wire in a
    box of a few nm that is not small (α per length over the box area). Here each
    interaction is summed over the images along the axis only, ``R_A - R_B - nL`` with
    ``|n| ≤ images``:

    * charge-charge ``v(R) + Σ_{n≥1} [v(R+nL) + v(R-nL) - 2C/(n|L|)]``: the subtracted
      line-charge tail is the same for every pair, so it drops out of any neutral change
      (Σ δq = 0) and what is left falls as n⁻³;
    * charge-dipole ``∓∇v`` and dipole-dipole ``-∇∇v`` summed as they are (n⁻², odd, and
      n⁻³), including an atom with its own images; on-site terms (n = 0) as in
      :func:`response_kernel` (a dipole's self-energy, none for the extra dipoles).

    Same Klopman-Ohno ``v(R) = C/√(|R|² + a²)``, same ``a`` as γ (from U): no parameter.
    """
    gamma, grad0, hess0, grad_img, hess_img = _wire_sums(system, U, images, hessian=True)
    q_p, p_q, p_p = _dipole_blocks(grad0, hess0, onsite=True)
    _, _, x_x = _dipole_blocks(grad0, hess0, onsite=False)
    iq_p, ip_q, ip_p = _dipole_blocks(grad_img, hess_img, onsite=True)
    q_p, p_q, p_p, x_x = q_p + iq_p, p_q + ip_q, p_p + ip_p, x_x + ip_p
    rows = [[gamma]]
    if dipoles:
        rows = [[gamma, q_p], [p_q, p_p]]
    if extra:
        if dipoles:
            rows = [[gamma, q_p, q_p], [p_q, p_p, x_x], [p_q, x_x, x_x]]
        else:
            rows = [[gamma, q_p], [p_q, x_x]]
    kernel = np.block(rows)
    return 0.5 * (kernel + kernel.T)


def _finite_copy(system: System) -> System:
    """The same atoms and model as a finite system (for the n = 0 blocks only)."""
    atoms = system.atoms.copy()
    atoms.pbc = False
    return System.build(atoms, system.model)


def polarizability_wire(system: System, field: float = 0.002, kT: float = 0.05,
                        kpts=None, weights=None, U=None, onsite_dipoles: bool = True,
                        extra_polarizability: bool = True, tol: float = 1e-8,
                        mixing: float = 0.3, max_iter: int = 400, images: int = 300
                        ) -> np.ndarray:
    """Static α (Å³ per cell) of a wire across its open axes, by finite field, with every
    response channel screened: atomic charges, intra-atomic dipoles and extra dipoles
    interacting through :func:`wire_kernel` (open boundaries, images along the axis only).

    The ground state is the model's own periodic SCC; the field ``±E`` along each open axis
    that is perpendicular to the wire adds ``e E·R_A`` to atom A and ``e E·D`` within it, and
    the changes δM of charges and dipoles are iterated to self-consistency (Anderson) on the
    k points of the ground state, as :func:`polarizability_finite_field` does for a finite
    system (the check: a molecule in a long cell gives its finite α, tested). The axis of
    the wire needs a Berry phase and is not computed: its row and column are NaN.
    """
    from .hubbard import _neutral
    from .kpoints import mesh
    from .scc import _solve_shifted, anderson, self_consistent

    if not system.model.scc:
        raise ValueError("polarizability_wire necesita un modelo SCC.")
    axis, lattice = _wire_axis(system)
    if kpts is None:
        kpts, weights = mesh(system, 4)
    weights = np.full(len(kpts), 1.0 / len(kpts)) if weights is None else np.asarray(weights)
    open_axes = [b for b in range(3) if b != axis and abs(lattice[b]) < 1e-9]
    if len(open_axes) != 2:
        raise ValueError("El eje del hilo debe ir a lo largo de un eje cartesiano.")
    dipoles = onsite_dipoles and has_dipoles(system.model)
    extra = extra_polarizability and has_extra(system.model)
    d_matrices = dipole_matrices(system) if dipoles else None
    kernel = wire_kernel(system, U, dipoles, extra, images)
    atoms = system.basis.atoms
    n = len(atoms)
    projector = atom_projector(system)
    owner = np.argmax(projector, axis=0)
    neutral_atom = projector @ _neutral(system)
    ground = self_consistent(system, U=U, kT=kT, tol=1e-10, kpts=kpts, weights=weights)
    if not ground.converged:
        raise RuntimeError("SCC del estado base sin converger: " + ground.summary())
    shift0 = ground.shift

    def multipoles(solution):
        from .analysis import populations

        dq = projector @ populations(solution).sum(axis=0) - neutral_atom
        if not dipoles:
            return dq, None
        density = np.zeros((system.basis.size,) * 2)
        for k, w in enumerate(solution.weights):
            c = solution.vectors[0, k]
            density += w * np.real((c * solution.occupations[0, k]) @ c.conj().T)
        return dq, atomic_dipoles(system, density, d_matrices)

    dq0, p0 = multipoles(ground.solution)
    m0 = np.concatenate([dq0] + ([p0.ravel()] if dipoles else [])
                        + ([np.zeros(3 * n)] if extra else []))
    alphas = np.repeat(extra_alphas(system), 3) if extra else None
    positions = system.atoms.get_positions()[atoms]
    centred = positions - positions.mean(axis=0)
    alpha = np.full((3, 3), np.nan)
    for b in open_axes:
        moments = []
        for sign in (1.0, -1.0):
            e_field = np.zeros(3)
            e_field[b] = sign * field
            m_in = m0.copy()
            inputs, residuals = [], []
            for _ in range(max_iter):
                potential = kernel @ (m_in - m0)
                shift = shift0 + (potential[:n] + centred @ e_field)[owner]
                offset = n
                onsite = None
                if dipoles:
                    w = potential[offset:offset + 3 * n].reshape(n, 3) + e_field
                    onsite = np.einsum("am,ax,xmn->mn", projector, w, d_matrices)
                    offset += 3 * n
                solution = _solve_shifted(system, shift, 0.0, kT, kpts, weights, onsite)
                dq, p = multipoles(solution)
                out = [dq] + ([p.ravel()] if dipoles else [])
                if extra:
                    local = potential[offset:] + np.tile(e_field, n)
                    out.append(-alphas / COULOMB * local)
                m_out = np.concatenate(out)
                residual = m_out - m_in
                if np.abs(residual).max() < tol:
                    break
                inputs = (inputs + [m_in])[-6:]
                residuals = (residuals + [residual])[-6:]
                m_in = anderson(inputs, residuals, mixing)
            else:
                raise RuntimeError("Hilo en campo: sin converger.")
            moment = dq @ centred
            if dipoles:
                moment = moment + p.sum(axis=0)
            if extra:
                moment = moment + m_out[offset:].reshape(n, 3).sum(axis=0)
            moments.append(-moment)
        column = (moments[0] - moments[1]) / (2 * field) * COULOMB
        for a in open_axes:
            alpha[a, b] = column[a]
    block = np.ix_(open_axes, open_axes)
    alpha[block] = 0.5 * (alpha[block] + alpha[block].T)
    return alpha

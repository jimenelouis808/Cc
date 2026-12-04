"""Screw symmetry of a wire periodic along z, and what it saves.

A helix of ``n`` identical knees per period is mapped onto itself by a screw: a rotation
by 2π/n about the wire axis (parallel to z, through the centre of the cell's atoms in x,
y) together with a translation of L/n along it. Its powers form a cyclic group of order
``n``; atoms fall in orbits of ``n``.

What it is used for:

* :func:`find` measures how far a structure is from the screw (the largest distance
  between an atom moved by the operation and the atom it lands on), and gives the atom
  permutation of every power.
* :func:`symmetrize` averages every orbit, so the structure is exactly symmetric, and
  :class:`FixScrew` (an ASE constraint) keeps it so during a relaxation by symmetrising
  positions and forces at each step.
* :func:`expand_rows` builds the whole Hessian from the rows of one atom per orbit:
  Φ(g·i, g·j) = R Φ(i, j) Rᵀ. With ``n`` = 10 that is a tenth of the displacements.

The centre in x, y is the mean of the atoms: for a symmetric structure the rotations of
an orbit sum to zero about the axis, so the mean lies on it. ``find`` checks it rather
than assuming it (``deviation``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase import Atoms


def rotation_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@dataclass
class Screw:
    """An ``order``-fold screw: power k rotates by k·angle about the axis through
    ``centre`` and moves k·shift along z (Å). ``perms[k][i]`` is the atom that atom ``i``
    lands on under power k; ``deviation`` the largest mismatch over every power (Å)."""

    order: int
    angle: float
    shift: float
    centre: np.ndarray
    perms: np.ndarray
    deviation: float

    def rotation(self, k: int) -> np.ndarray:
        return rotation_z(k * self.angle)

    def apply(self, positions: np.ndarray, k: int) -> np.ndarray:
        p = np.asarray(positions, float) - [*self.centre, 0.0]
        out = p @ self.rotation(k).T
        out[:, 2] += k * self.shift
        return out + [*self.centre, 0.0]

    def orbits(self) -> list[list[int]]:
        seen, out = set(), []
        for i in range(self.perms.shape[1]):
            if i in seen:
                continue
            orbit = sorted({int(self.perms[k][i]) for k in range(self.order)})
            seen.update(orbit)
            out.append(orbit)
        return out

    def representatives(self) -> list[int]:
        return [orbit[0] for orbit in self.orbits()]


def _match(target: np.ndarray, positions: np.ndarray, length: float):
    """For each target point, the atom nearest to it modulo the period, and the distance."""
    from scipy.spatial import cKDTree

    extended = np.vstack([positions + [0.0, 0.0, s * length] for s in (-1, 0, 1)])
    wrapped = target.copy()
    wrapped[:, 2] = np.mod(wrapped[:, 2] - positions[:, 2].min(), length) + positions[:, 2].min()
    distance, index = cKDTree(extended).query(wrapped)
    return index % len(positions), distance


def find(atoms: Atoms, order: int, turns: int = 1) -> Screw:
    """The screw of ``order`` knees per period (rotation 2π·turns/order) that best maps
    ``atoms`` onto itself. ``order`` powers must give back the cell, so the translation is
    j·L/order; j is the one that matches best. Refuses a structure that is not periodic
    along z alone, or one that no power maps onto a permutation of its atoms."""
    if tuple(atoms.pbc) != (False, False, True):
        raise ValueError("La simetría de tornillo es para un hilo periódico solo en z "
                         f"(pbc F F T); este tiene {tuple(atoms.pbc)}.")
    length = float(atoms.cell[2, 2])
    positions = atoms.get_positions()
    centre = positions[:, :2].mean(axis=0)
    angle = 2.0 * np.pi * turns / order
    best = (np.inf, 0.0)
    for j in range(order):
        shift = j * length / order
        trial = Screw(order, angle, shift, centre, np.zeros((1, 0), int), 0.0)
        _, distance = _match(trial.apply(positions, 1), positions, length)
        if distance.max() < best[0]:
            best = (float(distance.max()), shift)
    shift = best[1]
    screw = Screw(order, angle, shift, centre, np.zeros((order, len(atoms)), int), 0.0)
    deviation = 0.0
    for k in range(order):
        index, distance = _match(screw.apply(positions, k), positions, length)
        if len(set(index.tolist())) != len(atoms):
            raise ValueError(f"La potencia {k} del tornillo de orden {order} no es una "
                             "permutación de los átomos: la estructura no tiene esa simetría.")
        screw.perms[k] = index
        deviation = max(deviation, float(distance.max()))
    screw.deviation = deviation
    return screw


def _unwrap_z(points: np.ndarray, reference: np.ndarray, length: float) -> np.ndarray:
    out = points.copy()
    out[:, 2] -= length * np.round((out[:, 2] - reference[:, 2]) / length)
    return out


def symmetrize_positions(screw: Screw, positions: np.ndarray, length: float) -> np.ndarray:
    """Each atom replaced by the mean of its orbit carried back onto it."""
    positions = np.asarray(positions, float)
    total = np.zeros_like(positions)
    for k in range(screw.order):
        back = screw.apply(positions[screw.perms[k]], -k)     # g⁻ᵏ x_{g^k(i)} ≈ x_i
        total += _unwrap_z(back, positions, length)
    return total / screw.order


def symmetrize_vectors(screw: Screw, vectors: np.ndarray) -> np.ndarray:
    """Per-atom vectors (forces, displacements) averaged over the group."""
    vectors = np.asarray(vectors, float)
    total = np.zeros_like(vectors)
    for k in range(screw.order):
        total += vectors[screw.perms[k]] @ screw.rotation(-k).T
    return total / screw.order


def symmetrize(atoms: Atoms, order: int, turns: int = 1) -> tuple[Atoms, Screw]:
    """A copy of ``atoms`` made exactly symmetric under the screw, and the screw. The
    permutations are those of the input; ``deviation`` of the returned screw is the input's
    (how far it was moved), and the output maps onto itself to rounding."""
    screw = find(atoms, order, turns)
    out = atoms.copy()
    out.set_positions(symmetrize_positions(screw, atoms.get_positions(), float(atoms.cell[2, 2])))
    return out, screw


class FixScrew:
    """ASE constraint: positions and forces kept symmetric under ``screw`` (a relaxation
    started from a symmetric structure stays on the symmetric subspace)."""

    def __init__(self, screw: Screw, length: float):
        self.screw = screw
        self.length = float(length)

    def adjust_positions(self, atoms, new):
        new[:] = symmetrize_positions(self.screw, new, self.length)

    def adjust_forces(self, atoms, forces):
        forces[:] = symmetrize_vectors(self.screw, forces)

    def get_removed_dof(self, atoms):
        return 0

    def todict(self):
        return {"name": "FixScrew", "kwargs": {}}


def expand_rows(screw: Screw, representatives: list[int], rows: np.ndarray) -> np.ndarray:
    """Full (3N, 3N) Hessian from the rows of one atom per orbit.

    ``rows`` is (3·len(representatives), 3N), as :func:`tbkit.modes.hessian_rows` returns
    for ``indices=representatives``. Uses Φ(g^k r, g^k j) = R_k Φ(r, j) R_kᵀ and then
    symmetrises the result (Φ = Φᵀ)."""
    n = screw.perms.shape[1]
    hessian = np.zeros((3 * n, 3 * n))
    filled = np.zeros(n, bool)
    for slot, r in enumerate(representatives):
        block = rows[3 * slot:3 * slot + 3].reshape(3, n, 3)          # Φ(r, j)[a, j, b]
        for k in range(screw.order):
            i = int(screw.perms[k][r])
            if filled[i]:
                continue
            rot = screw.rotation(k)
            moved = np.einsum("ab,bjc,dc->ajd", rot, block, rot)       # R Φ(r, j) Rᵀ
            target = screw.perms[k]                                    # j -> g^k j
            out = np.zeros((3, n, 3))
            out[:, target, :] = moved
            hessian[3 * i:3 * i + 3] = out.reshape(3, 3 * n)
            filled[i] = True
    if not filled.all():
        raise ValueError(f"Faltan filas de {int((~filled).sum())} átomos: los representantes "
                         "no cubren todas las órbitas.")
    return 0.5 * (hessian + hessian.T)


def mode_m(screw: Screw, modes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quasi-angular momentum |m| (0 … order/2) of each mode and how purely it has it.

    ``modes`` is (M, N, 3). The weight of m is ‖P_m e‖² / ‖e‖² with
    P_m = (1/n) Σ_k e^{-2πi m k / n} G_k and (G_k e)_{g^k i} = R_k e_i; ±m are summed
    (a real mode of a degenerate pair mixes them). Returns (|m| with the largest weight,
    that weight). On an exactly symmetric Hessian every weight is 1.

    Selection rules: the polarizability carries |m| = 0, 1, 2 (zz and xx+yy; xz, yz;
    xx−yy, xy), the dipole |m| = 0 (along the axis) and 1 (across it). Other modes are
    Raman and IR silent by symmetry."""
    modes = np.asarray(modes, float)
    n = screw.order
    images = np.zeros((n,) + modes.shape)
    for k in range(n):
        moved = modes @ screw.rotation(k).T                       # R_k e_i
        images[k][:, screw.perms[k], :] = moved
    norms = (modes ** 2).sum(axis=(1, 2))
    weights = np.zeros((n // 2 + 1, len(modes)))
    for m in range(-(n // 2) + (1 - n % 2), n // 2 + 1):
        phase = np.exp(-2j * np.pi * m * np.arange(n) / n)
        projected = np.tensordot(phase, images, axes=(0, 0)) / n
        weights[abs(m)] += (np.abs(projected) ** 2).sum(axis=(1, 2)) / norms
    best = weights.argmax(axis=0)
    return best, weights[best, np.arange(len(modes))]

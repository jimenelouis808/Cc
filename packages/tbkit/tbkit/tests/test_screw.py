"""Screw symmetry: found where it exists, refused where it does not, and the Hessian from
one atom per orbit equal to the full finite-difference one (Lennard-Jones helix)."""

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.lj import LennardJones

from tbkit import screw as S


def helix(order=6, strands=2, radius=2.2, length=9.0, jitter=0.0, seed=0):
    """``strands`` atoms per knee, ``order`` knees per period: an exact screw."""
    rows = []
    for k in range(order):
        for s in range(strands):
            phi = 2 * np.pi * k / order + 0.35 * s
            r = radius + 0.6 * s
            rows.append([r * np.cos(phi), r * np.sin(phi), length * k / order + 0.4 * s])
    positions = np.array(rows) + [10.0, 10.0, 0.3]
    if jitter:
        positions += np.random.default_rng(seed).normal(0, jitter, positions.shape)
    return Atoms(f"Ar{len(rows)}", positions=positions, cell=[20.0, 20.0, length],
                 pbc=(False, False, True))


def test_finds_the_screw_and_its_orbits():
    atoms = helix()
    screw = S.find(atoms, 6)
    assert screw.deviation < 1e-6
    assert abs(screw.shift - 9.0 / 6) < 1e-6
    assert len(screw.orbits()) == 2 and all(len(o) == 6 for o in screw.orbits())


def test_refuses_a_structure_without_it():
    atoms = helix(order=6)
    with pytest.raises(ValueError):
        S.find(atoms[:-1], 6)           # one atom short: no permutation exists


def test_symmetrize_removes_a_perturbation():
    atoms = helix(jitter=0.05)
    assert S.find(atoms, 6).deviation > 0.02
    sym, _ = S.symmetrize(atoms, 6)
    assert S.find(sym, 6).deviation < 1e-6
    assert np.abs(sym.positions - atoms.positions).max() < 0.2


def _calc():
    return LennardJones(sigma=1.0, epsilon=0.1, rc=4.0, smooth=True)


def _rows(atoms, indices, delta=1e-4):
    n = len(atoms)
    rows = np.zeros((3 * len(indices), 3 * n))
    for slot, a in enumerate(indices):
        for c in range(3):
            forces = []
            for sign in (1, -1):
                probe = atoms.copy()
                probe.calc = _calc()
                probe.positions[a, c] += sign * delta
                forces.append(probe.get_forces().ravel())
            rows[3 * slot + c] = -(forces[0] - forces[1]) / (2 * delta)
    return rows


def test_hessian_from_one_atom_per_orbit_equals_the_full_one():
    atoms = helix(radius=1.0, length=6.0)
    screw = S.find(atoms, 6)
    full = _rows(atoms, list(range(len(atoms))))
    full = 0.5 * (full + full.T)
    reps = screw.representatives()
    expanded = S.expand_rows(screw, reps, _rows(atoms, reps))
    assert np.abs(full).max() > 0.1                       # the pairs do interact
    assert np.abs(expanded - full).max() < 1e-5 * np.abs(full).max() + 1e-6


def test_fix_screw_keeps_forces_symmetric():
    atoms = helix(radius=1.0, length=6.0)
    screw = S.find(atoms, 6)
    atoms.calc = _calc()
    forces = atoms.get_forces()
    sym = S.symmetrize_vectors(screw, forces)
    assert np.abs(sym - forces).max() < 1e-8              # a symmetric structure already is
    probe = helix(radius=1.0, length=6.0, jitter=0.03)
    probe.calc = _calc()
    raw = probe.get_forces()
    constraint = S.FixScrew(screw, 6.0)
    adjusted = raw.copy()
    constraint.adjust_forces(probe, adjusted)
    for k in range(6):                                     # F(g^k i) = R_k F(i)
        assert np.allclose(adjusted[screw.perms[k]], adjusted @ screw.rotation(k).T, atol=1e-10)


def test_modes_of_the_symmetric_hessian_have_pure_m():
    from tbkit.modes import Vibrations

    atoms = helix(radius=1.0, length=6.0)
    screw = S.find(atoms, 6)
    reps = screw.representatives()
    vib = Vibrations.from_hessian(atoms, S.expand_rows(screw, reps, _rows(atoms, reps)))
    m, purity = S.mode_m(screw, vib.modes)
    assert purity.min() > 0.999
    counts = np.bincount(m, minlength=4)          # |m| = 0, 1, 2, 3 of a 6-fold screw
    per_m = 3 * len(reps)                         # one block per m, 3 dof per orbit
    assert counts.tolist() == [per_m, 2 * per_m, 2 * per_m, per_m]

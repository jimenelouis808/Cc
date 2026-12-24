"""Static α of wires with every channel screened and truly open boundaries
(tbkit.dipoles.wire_kernel, polarizability_wire).

What must hold: a molecule alone in a long cell is the isolated molecule (its finite-field
α, with and without the extra dipoles); the image sum along the axis is converged; and the
result does not depend on the vacuum the cell gives the open directions (the supercell γ of
the periodic SCC does: that is what the wire kernel removes).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from ase.build import molecule

from tbkit.dipoles import (
    polarizability_finite_field,
    polarizability_wire,
    wire_gamma,
    wire_kernel,
)
from tbkit.hamiltonian import System
from tbkit.infrared import born_by_field
from tbkit.params import load_parameters
from tbkit.scc import boundary, energy_and_forces, self_consistent

GAMMA_ONLY = dict(kpts=np.zeros((1, 3)), weights=np.ones(1))


def _model(extra: bool):
    model = load_parameters("xu_chn")
    return model if extra else dataclasses.replace(model, extra_polarizability={})


def _in_cell(atoms, vacuum: float, length: float, wire: bool):
    atoms = atoms.copy()
    atoms.center(vacuum=vacuum)
    atoms.cell[2, 2] = length
    atoms.center(axis=2)
    atoms.pbc = (False, False, True) if wire else False
    return atoms


class TestMoleculeInALongCell:
    @pytest.mark.parametrize("extra", [False, True])
    def test_equals_the_isolated_molecule(self, extra):
        model = _model(extra)
        pyridine = molecule("C5H5N")
        finite = polarizability_finite_field(
            System.build(_in_cell(pyridine, 8.0, 30.0, wire=False), model), field=0.002)
        wire = polarizability_wire(System.build(_in_cell(pyridine, 8.0, 30.0, wire=True), model),
                                   field=0.002, kT=0.01, **GAMMA_ONLY)
        # Images 30 Å apart along z: a dipole-dipole correction of a few 10⁻⁴.
        assert wire[:2, :2] == pytest.approx(finite[:2, :2], rel=3e-3, abs=1e-3)
        assert np.isnan(wire[2]).all() and np.isnan(wire[:, 2]).all()


@pytest.fixture(scope="module")
def stack():
    """Pyridines stacked 4 Å apart along z (rings in the xy plane): a molecular wire with real
    image coupling."""
    pyridine = molecule("C5H5N")
    pyridine.rotate(90, "y")
    return _in_cell(pyridine, 8.0, 4.0, wire=True)


class TestWireKernel:
    def test_symmetric_and_converged_in_the_images(self, stack):
        system = System.build(stack, _model(True))
        k1, k2 = wire_kernel(system, images=150), wire_kernel(system, images=300)
        assert np.allclose(k2, k2.T)
        n = len(system.basis.atoms)
        rng = np.random.default_rng(0)
        for _ in range(3):
            x = rng.normal(size=len(k2))
            x[:n] -= x[:n].mean()                         # a neutral change of charge
            assert x @ k1 @ x == pytest.approx(x @ k2 @ x, rel=1e-4)

    def test_independent_of_the_vacuum(self, stack):
        model = _model(True)
        narrow = polarizability_wire(System.build(stack, model), field=0.002, kT=0.01,
                                     **GAMMA_ONLY)
        wide = polarizability_wire(System.build(_in_cell(stack, 14.0, 4.0, wire=True), model),
                                   field=0.002, kT=0.01, **GAMMA_ONLY)
        assert wide[:2, :2] == pytest.approx(narrow[:2, :2], rel=1e-3, abs=1e-3)


class TestBornChargesOfAWire:
    """born_by_field(wire=True): the SCC with the open-sided γ (dipoles.wire_gamma)."""

    def test_independent_of_the_vacuum(self):
        model = load_parameters("xu_chn")
        pyridine = molecule("C5H5N")
        pyridine.rotate(90, "y")
        tight, loose = (born_by_field(_in_cell(pyridine, vacuum, 4.0, wire=True), model,
                                      kmesh=2, wire=True, images=100)
                        for vacuum in (3.0, 8.0))
        assert loose[:, :, :2] == pytest.approx(tight[:, :, :2], abs=1e-6)
        # The Ewald γ of the same 3 Å box does depend on it (the image wires' dipoles).
        box = born_by_field(_in_cell(pyridine, 3.0, 4.0, wire=True), model, kmesh=2, wire=False)
        default = born_by_field(_in_cell(pyridine, 3.0, 4.0, wire=True), model, kmesh=2)
        # Open by default (300 images against 100: a few 10⁻⁶).
        assert default[:, :, :2] == pytest.approx(tight[:, :, :2], abs=2e-5)
        assert np.abs(box[:, :, :2] - tight[:, :, :2]).max() > 1e-2
        assert np.abs(tight[:, :, :2].sum(axis=0)).max() < 1e-8          # Σ Z* = 0

    def test_long_cell_equals_the_molecule(self):
        model = load_parameters("xu_chn")
        pyridine = molecule("C5H5N")
        finite = born_by_field(_in_cell(pyridine, 8.0, 30.0, wire=False), model)
        wire = born_by_field(_in_cell(pyridine, 8.0, 30.0, wire=True), model, kmesh=1,
                             kT=0.01, wire=True)
        assert wire[:, :, :2] == pytest.approx(finite[:, :, :2], abs=2e-3)
        assert np.isnan(wire[:, :, 2]).all()

    def test_forces_are_the_energy_gradient(self, stack):
        model = load_parameters("xu_chn")
        kpts, weights = np.array([[0, 0, 0], [0, 0, 0.5]]), np.array([0.5, 0.5])

        def solve(atoms):
            # The SCC's own default for a wire (scc.boundary: open sides, ewald.wire_gamma).
            system = System.build(atoms, model)
            assert boundary(system) == "wire"
            result = self_consistent(system, kT=0.05, tol=1e-11, kpts=kpts, weights=weights)
            assert np.array_equal(result.gamma, wire_gamma(system)[0])
            return energy_and_forces(result)

        _, forces, _ = solve(stack)
        h = 1e-4
        for atom, axis in ((0, 0), (3, 1), (7, 2)):
            energies = []
            for sign in (1, -1):
                moved = stack.copy()
                moved.positions[atom, axis] += sign * h
                energies.append(solve(moved)[0])
            assert forces[atom, axis] == pytest.approx(-(energies[0] - energies[1]) / (2 * h),
                                                       abs=2e-4)

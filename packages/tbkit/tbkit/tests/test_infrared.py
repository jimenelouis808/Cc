"""IR intensities from the TB dipole (tbkit.infrared): exact relations and symmetry."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import molecule
from ase.optimize import BFGS

from tbkit.calculator import TBCalculator
from tbkit.hamiltonian import System
from tbkit.infrared import DEBYE_PER_EA, dipole_moment, infrared
from tbkit.params import load_parameters


@pytest.fixture(scope="module")
def chn():
    return load_parameters("xu_chn")


def _relaxed(name, model):
    atoms = molecule(name)
    atoms.calc = TBCalculator(model)
    BFGS(atoms, logfile=None).run(fmax=0.002, steps=400)
    return atoms.copy()


@pytest.fixture(scope="module")
def ammonia(chn):
    atoms = _relaxed("NH3", chn)
    return atoms, infrared(atoms, chn)


def test_born_charges_sum_to_zero(ammonia):
    _, result = ammonia
    assert np.abs(result.born.sum(axis=0)).max() < 1e-4
    assert not result.warnings or all("Born" not in w for w in result.warnings)


def test_rotation_leaves_intensities_unchanged(chn, ammonia):
    atoms, result = ammonia
    turned = atoms.copy()
    turned.rotate(37, (1, 2, 3), center="COM")
    again = infrared(turned, chn)
    assert again.frequencies == pytest.approx(result.frequencies, abs=0.5)
    assert again.intensities == pytest.approx(result.intensities, rel=1e-3, abs=1e-3)


def test_benzene_selection_rules(chn):
    """D6h: only A2u (one) and E1u (three pairs) absorb."""
    result = infrared(_relaxed("C6H6", chn), chn)
    assert np.linalg.norm(result.dipole) < 1e-6
    active = result.groups(tolerance=0.5, threshold=1e-3)
    degeneracies = sorted(g["degeneracy"] for g in active)
    assert degeneracies == [1, 2, 2, 2]


def test_ammonia_dipole_from_charges(chn):
    """Mulliken charges alone give NH3's dipole: 1.10 D at the TB geometry
    (1.31 D at GPAW's), 1.47 D measured."""
    mu = dipole_moment(System.build(_relaxed("NH3", chn), chn), onsite_dipoles=False)
    assert np.linalg.norm(mu) * DEBYE_PER_EA == pytest.approx(1.47, rel=0.3)


def test_imported_modes_give_the_same_result(chn, ammonia):
    from tbkit.raman import _model_phonons

    atoms, result = ammonia
    frequencies, modes = _model_phonons(atoms.copy(), chn, 12, 0.01, 0.005, [])
    again = infrared(atoms, chn, phonons=(frequencies, modes))
    assert again.intensities == pytest.approx(result.intensities, rel=1e-6, abs=1e-6)


def test_refuses_crystals(chn):
    from ase.build import bulk

    with pytest.raises(ValueError, match="finitos"):
        infrared(bulk("C", "diamond", a=3.56), chn)


def test_benzene_against_gpaw_on_gpaw_modes(chn):
    """TB Born charges on GPAW's own modes (so only the dipole model is tested):
    the IR-active benzene modes within a factor of 2 of GPAW."""
    import json

    from tbkit.infrared import KM_PER_MOL, born_charges
    from tbkit.params import PARAMETER_DIR
    from tbkit.references import load_references

    data = json.loads((PARAMETER_DIR / "references" / "gpaw_chn_ir.json")
                      .read_text(encoding="utf-8"))["infrared"]
    entry = next(e for e in data if e["group"] == "C6H6")
    refs, _ = load_references(PARAMETER_DIR / "references" / "gpaw_chn.json")
    atoms = next(r for r in refs if r.label == "C6H6/eq").atoms
    modes = np.array(entry["eigenvectors"]) / np.sqrt(atoms.get_masses())[None, :, None]
    gpaw = np.array(entry["intensities_km_mol"])
    z = born_charges(atoms, chn)
    tb = np.sum(np.einsum("aij,mai->mj", z, modes) ** 2, axis=1) * DEBYE_PER_EA ** 2 * KM_PER_MOL
    strong = gpaw > 0.1 * gpaw.max()
    assert np.all(np.abs(np.log10(tb[strong] / gpaw[strong])) < np.log10(2.0))


def test_wire_born_charges_match_the_molecule(tmp_path):
    """A molecule in a cell periodic along z: the transverse Born charges of
    ``born_rows`` are those of the finite molecule (to the weak coupling with its
    images 24 Å away), the axial ones are left out, and they obey the sum rule."""
    from tbkit.infrared import born_charges, born_rows, mode_intensities

    model = load_parameters("xu_chn")
    wire = molecule("CH3CN")
    wire.center(vacuum=12.0)
    wire.pbc = (False, False, True)
    finite = wire.copy()
    finite.pbc = False
    z_wire = born_rows(wire, lambda: TBCalculator(model, kpts=(1, 1, 2), kT=0.05), tmp_path)
    z_finite = born_charges(finite, model, delta=0.005, kT=0.05)
    assert np.isnan(z_wire[:, :, 2]).all()
    assert np.abs(z_wire[:, :, :2] - z_finite[:, :, :2]).max() < 1e-3
    assert np.abs(z_wire[:, :, :2].sum(axis=0)).max() < 1e-4
    rng = np.random.default_rng(0)
    modes = rng.normal(size=(3, len(wire), 3))
    intensities, info = mode_intensities(z_wire, modes)
    assert info["axes"] == [0, 1] and intensities.shape == (3,)
    assert born_rows(wire, None, tmp_path) is not None        # all cached: no calculator


def load_model(name):
    from tbkit.gui.actions import load_model as load

    return load(name)


def _n_ribbon():
    from ase.build import graphene_nanoribbon

    ribbon = graphene_nanoribbon(2, 1, type="armchair", saturated=True, vacuum=6.0)
    carbons = [a.index for a in ribbon if a.symbol == "C"]
    ribbon[carbons[2]].symbol = "N"
    return ribbon


def test_born_by_field_is_born_by_displacement(tmp_path):
    """∂F/∂E (2 SCC solutions per open axis) against ∂μ/∂x (6 per atom), same functional:
    the difference is the displacement's own O(δ²) error, a molecule and a periodic wire."""
    from tbkit.calculator import TBCalculator
    from tbkit.infrared import born_by_field, born_rows

    model = load_model("xu_chn")
    for atoms, k in ((molecule("C5H5N"), None), (_n_ribbon(), 4)):
        by_field = born_by_field(atoms, model, kmesh=k or 4, kT=0.05, field=0.002,
                                 folder=tmp_path / f"f{len(atoms)}")
        by_move = born_rows(atoms, lambda: TBCalculator(model, kpts=k, kT=0.05),
                            tmp_path / f"d{len(atoms)}", delta=0.0025)
        open_axes = [j for j in range(3) if not atoms.pbc[j]]
        assert np.abs(by_field[:, :, open_axes] - by_move[:, :, open_axes]).max() < 3e-4
        assert np.abs(by_field[:, :, open_axes].sum(axis=0)).max() < 1e-8   # sum rule
        if any(atoms.pbc):
            assert np.isnan(by_field[:, :, 2]).all()          # along the wire: Berry phase
        # Reused from the folder, not recomputed.
        again = born_by_field(atoms, model, kmesh=k or 4, kT=0.05, field=0.002,
                              folder=tmp_path / f"f{len(atoms)}")
        assert np.array_equal(again[:, :, open_axes], by_field[:, :, open_axes])


def test_born_by_field_refusals():
    from tbkit.infrared import born_by_field
    from tbkit.scc import self_consistent

    with pytest.raises(ValueError, match="SCC"):
        born_by_field(molecule("C6H6"), load_model("sp3"))
    from tbkit.hamiltonian import System

    with pytest.raises(ValueError, match="ejes abiertos"):
        self_consistent(System.build(_n_ribbon(), load_model("xu_chn")),
                        field=np.array([0.0, 0.0, 0.01]))


def test_axial_born_charges_by_berry_phase(tmp_path):
    """Born charges along a wire's axis (axial_dipole, Berry phase with the Mulliken position
    operator): a molecule alone in a long cell has its finite Z*_iz, they obey the sum rule,
    and wrapping an atom by a lattice vector (the dipole jumps by a quantum) changes nothing."""
    from tbkit.infrared import axial_dipole, born_charges, born_rows, dipole_moment
    from tbkit.scc import self_consistent

    model = load_parameters("xu_chn")
    wire = molecule("CH3CN")
    wire.center(vacuum=8.0)
    wire.cell[2, 2] = 30.0
    wire.center(axis=2)
    wire.pbc = (False, False, True)
    finite = wire.copy()
    finite.pbc = False
    # The dipole itself, modulo 2L.
    system = System.build(wire, model)
    result = self_consistent(system, kT=0.01, tol=1e-11, kpts=np.zeros((1, 3)),
                             weights=np.ones(1))
    mu = axial_dipole(system, result.dq, nk=6)
    mu_finite = dipole_moment(System.build(finite, model), kT=0.01)[2]
    assert (mu - mu_finite + 30.0) % 60.0 - 30.0 == pytest.approx(0.0, abs=2e-3)
    # Born charges along the axis.
    z_wire = born_rows(wire, lambda: TBCalculator(model, kpts=(1, 1, 1), kT=0.01), tmp_path / "a",
                       axial_nk=6)
    z_finite = born_charges(finite, model, delta=0.005, kT=0.01)
    assert np.abs(z_wire - z_finite).max() < 2e-3
    assert np.abs(z_wire[:, :, 2].sum(axis=0)).max() < 1e-4
    wrapped = wire.copy()
    wrapped.positions[0, 2] += 30.0
    z_wrapped = born_rows(wrapped, lambda: TBCalculator(model, kpts=(1, 1, 1), kT=0.01),
                          tmp_path / "b", indices=[0, 1], axial_nk=6)
    assert np.abs(z_wrapped - z_wire[:2]).max() < 1e-6

"""Wall-energy grids: interpolation against the direct sum, and Henry by both."""
from __future__ import annotations

import numpy as np
import pytest
from ase.build import graphene

from carbonforge.adsorption.co2 import (CO2System, henry_co2, jiang_sandler,
                                        wall_grids_for)
from carbonforge.adsorption.grid import build_wall_grid, check_grid, lj_tail


def _slit():
    """One cell of graphene sheets 7 A apart: orthorhombic 9.84 x 8.52 x 14 A."""
    sheet = graphene(a=2.46, vacuum=0.0)
    sheet.cell[2, 2] = 7.0
    sheet = sheet.repeat((1, 1, 2))
    from ase.build import make_supercell
    ortho = make_supercell(sheet, [[1, 0, 0], [1, 2, 0], [0, 0, 1]])
    cell = np.diag(ortho.cell.cellpar()[:3])
    ortho.set_cell(cell, scale_atoms=False)
    ortho.wrap()
    return ortho.repeat((4, 2, 1))


def test_the_cubic_grid_matches_the_direct_sum_where_it_matters():
    framework = _slit()
    grid = build_wall_grid(framework, 3.3, 40.0, 10.0, spacing=0.15)
    report = check_grid(grid, framework, samples=1500, seed=1)
    assert report["points"] > 50
    assert report["mean_abs_k"] < 5.0
    assert report["lowest_inside_wall_k"] > 0.0


def test_the_tail_is_the_uniform_density_integral():
    # Negative and falling as rc^-3 once rc >> sigma.
    a, b = lj_tail(0.1, 3.4, 30.0, 10.0), lj_tail(0.1, 3.4, 30.0, 20.0)
    assert a < 0 and b < 0
    assert a / b == pytest.approx(8.0, rel=0.01)


def test_henry_by_grid_equals_henry_by_neighbour_sum():
    unit = _slit()
    box = unit.repeat((3, 3, 2))             # every edge over twice the cutoff
    n2 = jiang_sandler("N2", "steele")
    grids = wall_grids_for(unit, (n2,), 10.0, spacing=0.15)
    direct = henry_co2(box, 300.0, samples=20_000, seed=2, cutoff=10.0,
                       species=n2)
    grid = henry_co2(box, 300.0, samples=20_000, seed=2, cutoff=10.0,
                     species=n2, wall_grids=grids)
    tail = sum(g.tail_k for g in grids.values())     # K, both N sites
    # Same samples: the grid differs only by interpolation and its tail,
    # which lowers U by |tail| and so raises q_st by it.
    assert grid[1] == pytest.approx(direct[1] - tail * 8.314462618e-3, abs=0.1)
    assert grid[0] == pytest.approx(direct[0] * np.exp(-tail / 300.0), rel=0.05)


def test_a_typed_wall_refuses_a_grid():
    box = _slit().repeat((3, 3, 2))
    with pytest.raises(ValueError, match="neutral, untyped"):
        CO2System(box, np.diag(box.cell), 10.0, wall={"sigma": []},
                  wall_grids={})


class TestTypedAndChargedWalls:
    """Per-atom LJ grids and the wall's Ewald potential on a grid."""

    def test_per_atom_parameters_equal_to_a_scalar_give_the_same_grid(self):
        unit = _slit()
        a = build_wall_grid(unit, 3.3, 40.0, 10.0, spacing=0.3)
        b = build_wall_grid(unit, np.full(len(unit), 3.3), np.full(len(unit), 40.0),
                            10.0, spacing=0.3)
        assert np.allclose(a.values, b.values)
        assert a.tail_k == pytest.approx(b.tail_k)

    def test_a_typed_bare_carbon_wall_is_the_untyped_one(self):
        """Carbons keep the species' carbon cross parameters whatever their type."""
        from carbonforge.adsorption.co2 import wall_parameters
        unit = _slit()
        co2 = jiang_sandler("CO2", "steele")
        plain = wall_grids_for(unit, (co2,), 10.0, spacing=0.3)
        typed = wall_grids_for(unit, (co2,), 10.0, spacing=0.3,
                               wall=wall_parameters(unit))
        assert "phi" not in typed
        for key in plain:
            assert np.allclose(plain[key].values, typed[key].values)

    def test_the_potential_grid_is_the_ewald_wall_molecule_energy(self):
        """q phi(r) summed over a CO2's sites equals what the GCMC's own Ewald
        gives for the same charged wall: insertion energy with the charges
        minus without them (real space plus the reciprocal cross term).
        Measured over 300 insertions, energies -940 to +610 K: 0.005 K mean,
        0.02 K worst."""
        from carbonforge.adsorption.co2 import CO2, CO2System, place, random_rotation
        from carbonforge.adsorption.grid import build_potential_grid
        unit = _slit()
        rng = np.random.default_rng(3)
        q_unit = np.zeros(len(unit))
        picked = rng.choice(len(unit), 8, replace=False)
        q_unit[picked] = [0.3, -0.3, 0.2, -0.2, 0.25, -0.25, 0.1, -0.1]
        phi = build_potential_grid(unit, q_unit, spacing=0.15)
        reps = (3, 3, 2)
        box = unit.repeat(reps)
        edges = np.diag(box.cell[:])
        q_box = np.tile(q_unit, int(np.prod(reps)))
        zeros = np.zeros(len(box))
        charged = CO2System(box, edges, 12.0, {"sigma": zeros, "epsilon": zeros,
                                               "charge": q_box})
        neutral = CO2System(box, edges, 12.0, {"sigma": zeros, "epsilon": zeros,
                                               "charge": zeros})
        q_sites = np.asarray(CO2.charge)
        tested = 0
        while tested < 40:
            sites = place(CO2, rng.random(3) * edges, random_rotation(rng))
            d = np.linalg.norm(((box.positions[None] - sites[:, None]) + edges / 2)
                               % edges - edges / 2, axis=-1)
            if d.min() < 2.8:
                continue
            ewald = charged.insertion(sites)[0] - neutral.insertion(sites)[0]
            grid = float(q_sites @ phi.energy(sites))
            assert grid == pytest.approx(ewald, abs=max(1.0, 0.01 * abs(ewald)))
            tested += 1

    def test_a_charged_framework_must_be_neutral(self):
        from carbonforge.adsorption.grid import build_potential_grid
        unit = _slit()
        q = np.zeros(len(unit))
        q[0] = 0.1
        with pytest.raises(ValueError, match="neutralise"):
            build_potential_grid(unit, q)

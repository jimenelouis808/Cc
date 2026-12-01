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

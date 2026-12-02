"""CO2/N2 mixture GCMC: the reservoir, the moves, the bookkeeping."""

import numpy as np
import pytest

from carbonforge.adsorption import co2
from carbonforge.adsorption.mixture import (peng_robinson_mixture,
                                            run_mixture_gcmc)


class TestTheReservoir:
    def test_a_pure_component_is_the_pure_equation_of_state(self):
        z, phi = peng_robinson_mixture(300.0, 2.0, (co2.CO2, co2.N2),
                                       (1.0, 0.0))
        z_pure, phi_pure = co2.peng_robinson(300.0, 2.0)
        assert z == pytest.approx(z_pure, rel=1e-6)
        assert phi[0] == pytest.approx(phi_pure, rel=1e-6)

    def test_flue_gas_at_one_bar_is_nearly_ideal(self):
        z, phi = peng_robinson_mixture(298.0, 0.1, (co2.CO2, co2.N2),
                                       (0.15, 0.85))
        assert abs(z - 1) < 2e-3
        assert np.all(np.abs(phi - 1) < 5e-3)

    def test_fractions_must_sum_to_one(self):
        with pytest.raises(ValueError):
            peng_robinson_mixture(298.0, 0.1, (co2.CO2, co2.N2), (0.2, 0.7))


class TestTheSimulation:
    def test_the_dilute_empty_box_is_the_ideal_gas_mixture(self):
        """No wall, low pressure: each species at its partial density,
        so the selectivity is 1 and the composition is the gas's."""
        box = np.array([30.0, 30.0, 30.0])
        r = run_mixture_gcmc(None, 300.0, 0.5, (0.3, 0.7), edges=box,
                             equilibration=4000, production=40000, seed=1)
        ideal = 0.5e6 * np.prod(box) * 1e-30 / (co2.BOLTZMANN * 300.0)
        assert sum(r.mean_counts) == pytest.approx(ideal, rel=0.12)
        assert r.adsorbed_fractions[0] == pytest.approx(0.3, abs=0.06)
        assert r.energy_drift_k < 1e-6

    def test_swaps_keep_the_energy_bookkeeping(self):
        box = np.array([25.0, 25.0, 25.0])
        r = run_mixture_gcmc(None, 250.0, 3.0, (0.5, 0.5), edges=box,
                             equilibration=1000, production=3000, seed=2)
        assert r.acceptance["swap"] > 0.0
        assert r.energy_drift_k < 1e-6

    def test_n2_is_a_neutral_quadrupole(self):
        assert sum(co2.N2.charge) == pytest.approx(0.0)
        # Its quadrupole is about a third of CO2's (same sign).
        def theta(sp):
            return 2 * sp.charge[0] * sp.half ** 2
        assert 0.25 < theta(co2.N2) / theta(co2.CO2) < 0.4


class TestRigidMolecules:
    def test_a_linear_frame_is_the_old_molecule(self):
        rot = co2.random_rotation(np.random.default_rng(0))
        centre = np.array([3.0, 4.0, 5.0])
        sites = co2.place(co2.CO2, centre, rot)
        assert np.allclose(sites, co2.molecule(centre, sites[2] - sites[1]))

    def test_water_is_spce(self):
        f = co2.WATER.frame()
        oh = np.linalg.norm(f[[0, 2]] - f[1], axis=1)
        assert np.allclose(oh, 1.0)
        cos = f[0] @ f[2] / (oh[0] * oh[1])
        assert np.degrees(np.arccos(cos)) == pytest.approx(109.47, abs=1e-6)
        assert sum(co2.WATER.charge) == pytest.approx(0.0)

    def test_rotations_are_proper(self):
        rng = np.random.default_rng(1)
        for _ in range(5):
            r = co2.random_rotation(rng)
            assert np.allclose(r @ r.T, np.eye(3))
            assert np.linalg.det(r) == pytest.approx(1.0)

    def test_a_ternary_with_water_keeps_its_bookkeeping(self):
        box = np.array([25.0, 25.0, 25.0])
        r = run_mixture_gcmc(None, 298.0, 0.1, (0.15, 0.82, 0.03),
                             species=(co2.CO2, co2.N2, co2.WATER), edges=box,
                             equilibration=500, production=2000, seed=4)
        assert r.energy_drift_k < 1e-6
        assert len(r.mean_counts) == 3


def test_one_species_is_a_pure_gas_point():
    """With a single species the same runner gives a pure isotherm point:
    no swaps are accepted and there is no selectivity to report."""
    import math

    import numpy as np

    from carbonforge.adsorption.co2 import N2
    from carbonforge.adsorption.mixture import run_mixture_gcmc

    result = run_mixture_gcmc(None, 300.0, 1.0, fractions=(1.0,), species=(N2,),
                              equilibration=300, production=300, seed=3,
                              edges=np.array([30.0, 30.0, 30.0]))
    assert result.mean_counts[0] > 0
    assert result.acceptance["swap"] == 0.0
    assert math.isnan(result.selectivity)


def test_a_run_continues_from_an_earlier_configuration():
    """`initial` loads the molecules of an earlier result: the run starts with
    them, and the incremental energy (checked against a full sum at the end)
    starts from theirs, so no drift is reported."""
    import numpy as np

    from carbonforge.adsorption.co2 import CO2, N2
    from carbonforge.adsorption.mixture import run_mixture_gcmc

    edges = np.array([30.0, 30.0, 30.0])
    first = run_mixture_gcmc(None, 300.0, 2.0, fractions=(0.5, 0.5),
                             species=(CO2, N2), equilibration=400, production=200,
                             seed=1, edges=edges, keep_configuration=True)
    assert first.configuration
    second = run_mixture_gcmc(None, 300.0, 2.0, fractions=(0.5, 0.5),
                              species=(CO2, N2), equilibration=0, production=1,
                              seed=2, edges=edges, initial=first.configuration)
    assert sum(second.mean_counts) == pytest.approx(len(first.configuration), abs=1)
    assert second.energy_drift_k < 1e-3
    with pytest.raises(ValueError, match="not among"):
        run_mixture_gcmc(None, 300.0, 2.0, fractions=(1.0,), species=(N2,),
                         equilibration=0, production=1, edges=edges,
                         initial=[{"species": "CO2", "sites": np.zeros((3, 3))}])


class TestTheIsostericHeat:
    def test_an_ideal_gas_has_rt(self):
        """No wall and a dilute gas: U barely changes with N, so q_st = RT.
        (At 0.5 MPa the molecules' mutual attraction already adds 0.15.)"""
        r = run_mixture_gcmc(None, 300.0, 0.05, (0.3, 0.7),
                             edges=np.array([30.0, 30.0, 30.0]),
                             equilibration=4000, production=40000, seed=1)
        rt = 8.314462618e-3 * 300.0
        assert r.isosteric_heat == pytest.approx([rt, rt], abs=0.03)

    def test_the_formula_on_a_known_linear_energy(self):
        """U = -a N1 - c N2 exactly: the slopes come back, whatever the
        counts' correlation."""
        from carbonforge.adsorption.mixture import isosteric_heat
        rng = np.random.default_rng(0)
        n1 = rng.poisson(5, 4000)
        n2 = rng.poisson(3, 4000) + n1 // 2
        u = -1500.0 * n1 - 800.0 * n2
        q = isosteric_heat(np.c_[n1, n2], u, 298.0)
        r = 8.314462618e-3
        assert q == pytest.approx([(298 + 1500) * r, (298 + 800) * r], rel=1e-9)
        assert np.all(np.isnan(isosteric_heat(np.c_[n1, 0 * n1], u, 298.0)))

    def test_low_loading_meets_widom(self):
        """N2 in a graphite slit at low pressure: the fluctuation q_st is the
        zero-coverage Widom value."""
        from carbonforge.tests.test_adsorption_grid import _slit
        unit = _slit()
        box = unit.repeat((3, 3, 2))
        n2 = co2.jiang_sandler("N2", "steele")
        grids = co2.wall_grids_for(unit, (n2,), 10.0, spacing=0.15)
        _k, widom = co2.henry_co2(box, 300.0, samples=20_000, seed=2,
                                  cutoff=10.0, species=n2, wall_grids=grids)
        r = run_mixture_gcmc(box, 300.0, 0.05, (1.0,), species=(n2,),
                             equilibration=5000, production=60000, seed=4,
                             cutoff=10.0, wall_grids=grids)
        assert r.isosteric_heat[0] == pytest.approx(widom, abs=1.0)

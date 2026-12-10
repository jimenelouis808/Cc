"""The 3-6.5 Å reference pores of ``examples/ex14_small_pores``: closed-form checks."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial import cKDTree

from nanocarbon_lab.examples.ex14_small_pores import (
    GRAPHITIC_GAP,
    nanotube_rope,
    slit_pore,
)


def _neighbours(positions, cell, cutoff=1.6):
    tree = cKDTree(np.mod(positions, cell), boxsize=cell)
    return np.array([len(n) - 1 for n in
                     tree.query_ball_point(np.mod(positions, cell), cutoff)])


class TestSlit:
    @pytest.mark.parametrize("width", [3.0, 6.5])
    def test_every_carbon_is_threefold_and_the_slit_is_as_asked(self, width):
        positions, cell, info = slit_pore(width)
        assert np.all(_neighbours(positions, cell) == 3)
        layers = np.unique(np.round(positions[:, 2], 6))
        assert len(layers) == 2
        assert np.isclose(np.diff(layers)[0] - GRAPHITIC_GAP, width)
        assert np.isclose(cell[2], 2.0 * (width + GRAPHITIC_GAP))

    def test_stacking_is_bernal(self):
        # AB: half of layer B sits over layer A, the other half over hexagon centres.
        positions, cell, _ = slit_pore(4.0)
        half = len(positions) // 2
        tree = cKDTree(positions[:half, :2], boxsize=cell[:2])
        over = tree.query(np.mod(positions[half:, :2], cell[:2]))[0] < 0.05
        assert over.sum() == half // 2


class TestRope:
    @pytest.mark.parametrize("n, m", [(5, 5), (10, 0)])
    def test_every_carbon_is_threefold_and_tubes_keep_the_gap(self, n, m):
        positions, cell, info = nanotube_rope(n, m)
        assert np.all(_neighbours(positions, cell) == 3)
        # The two tubes of the cell, and their images, are D + 3.4 Å apart.
        assert np.isclose(cell[0], info["tube_diameter"] + GRAPHITIC_GAP)
        assert np.isclose(info["interior"], info["tube_diameter"] - GRAPHITIC_GAP)

    def test_interior_grows_with_the_tube(self):
        sizes = [nanotube_rope(n, n)[2]["interior"] for n in (5, 6, 7)]
        assert sizes == sorted(sizes)

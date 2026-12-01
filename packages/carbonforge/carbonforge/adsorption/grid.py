"""Framework Lennard-Jones energy on a grid, for rigid neutral walls.

A rigid framework's interaction with one adsorbate site depends only on
where the site is, so it can be tabulated once over the framework's own
periodic cell and interpolated afterwards. Two things follow, and both
are the reason this exists:

* **Cost.** Summing a site against the wall by neighbour search was 43 %
  of a CO2/N2 mixture move in C168 (2x2x2 box, 12 A cut). An
  interpolation is a few array reads, whatever the cutoff.
* **The cutoff stops mattering.** The table is built once, so it can
  use the long cutoff a paper used (Jiang and Sandler: 21.8 A, half
  their box) plus the analytic tail beyond it for a uniform framework
  density, which no per-move sum can afford.

Only for a NEUTRAL wall: charges on the framework need the Ewald sum,
which a grid of one site's energy cannot hold. Trilinear interpolation
is the wrong one here and cubic is right: on C168 at 0.15 A, against the
direct sum where the energy is attractive, linear errs by 20 K on average
(106 K at worst) and cubic by 2 K (8 K) -- 0.007 kT at 300 K.
:func:`check_grid` reports that error for any grid, and the energies are
capped at :data:`CAP_K` so that the inside of an atom does not wreck the
interpolation next to it (a Boltzmann factor there is zero either way).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase import Atoms
from scipy.ndimage import map_coordinates, spline_filter
from scipy.spatial import cKDTree

#: Energies above this (K) are stored as this: deep inside the wall,
#: where exp(-U/kT) is zero at any temperature that matters.
CAP_K: float = 2.0e4
#: Grid step, A. Measured on C168 against the direct sum (see the test).
SPACING: float = 0.15


def lj_tail(density: float, sigma: float, epsilon: float, cutoff: float) -> float:
    """Energy (K) of a site against a uniform framework beyond ``cutoff``:
    ``8/3 pi rho eps sigma^3 [ (sigma/rc)^9 / 3 - (sigma/rc)^3 ]``."""
    x = sigma / cutoff
    return 8.0 / 3.0 * np.pi * density * epsilon * sigma ** 3 * (x ** 9 / 3.0 - x ** 3)


@dataclass
class WallGrid:
    """One site's wall energy (K) over the framework cell."""

    values: np.ndarray            # (nx, ny, nz), periodic, capped
    cell: np.ndarray              # orthorhombic edges of the framework cell, A
    sigma: float
    epsilon: float
    cutoff: float
    tail_k: float
    coefficients: np.ndarray | None = None   # cubic B-spline, periodic

    def energy(self, points: np.ndarray) -> np.ndarray:
        """Interpolated energy (K) at ``points`` (n, 3), any image."""
        if self.coefficients is None:
            self.coefficients = spline_filter(self.values, order=3,
                                              mode="grid-wrap")
        points = np.atleast_2d(points)
        shape = np.array(self.values.shape)
        index = (np.mod(points, self.cell) / self.cell * shape).T
        return map_coordinates(self.coefficients, index, order=3,
                               mode="grid-wrap", prefilter=False)


def _images(framework: Atoms, cutoff: float) -> tuple[np.ndarray, np.ndarray]:
    """The framework cell's edges and its atoms with every image within ``cutoff``."""
    cell = np.diag(np.asarray(framework.cell, dtype=float)).copy()
    if not np.allclose(np.asarray(framework.cell) - np.diag(cell), 0.0):
        raise ValueError("the framework cell must be orthorhombic.")
    reps = np.ceil(cutoff / cell).astype(int)
    base = np.asarray(framework.get_positions(), float) % cell
    shifts = np.array([[i, j, k] for i in range(-reps[0], reps[0] + 1)
                       for j in range(-reps[1], reps[1] + 1)
                       for k in range(-reps[2], reps[2] + 1)]) * cell
    return cell, (base[None, :, :] + shifts[:, None, :]).reshape(-1, 3)


def _shell_sum(points: np.ndarray, tree: cKDTree, inner: float, outer: float,
               sigma: float, epsilon: float, chunk: int) -> np.ndarray:
    """Sum of LJ over atoms with ``inner <= r < outer`` of each point, in C."""
    out = np.zeros(len(points))
    s6 = sigma ** 6
    for start in range(0, len(points), chunk):
        part = cKDTree(points[start:start + chunk])
        pairs = part.sparse_distance_matrix(tree, outer, output_type="coo_matrix")
        r = pairs.data
        keep = r >= inner
        r = np.maximum(r[keep], 0.5)
        inv6 = s6 / r ** 6
        out[start:start + chunk] = np.bincount(
            pairs.row[keep], weights=4.0 * epsilon * (inv6 * inv6 - inv6),
            minlength=min(chunk, len(points) - start))
    return out


def build_wall_grid(framework: Atoms, sigma: float, epsilon: float,
                    cutoff: float, spacing: float = SPACING,
                    tail: bool = True, split: float = 8.0,
                    coarse: float = 0.75, chunk: int = 20_000) -> WallGrid:
    """Tabulate one LJ site against every framework atom within ``cutoff``.

    ``framework`` is ONE periodic cell (orthorhombic); a box made of
    several copies uses the same grid. Images out to the cutoff are
    included, so the cutoff may exceed half the cell. Atoms nearer than
    ``split`` are summed exactly at every fine point; the shell from
    ``split`` to ``cutoff`` varies slowly and is summed on a ``coarse``
    grid and interpolated (cubic, periodic) -- measured by
    :func:`check_grid`, not assumed.
    """
    cell, images = _images(framework, cutoff)
    tree = cKDTree(images)
    shape = np.maximum(np.round(cell / spacing).astype(int), 4)
    axes = [np.arange(n) * c / n for n, c in zip(shape, cell)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    near = _shell_sum(grid, tree, 0.0, min(split, cutoff), sigma, epsilon, chunk)
    if cutoff > split:
        cshape = np.maximum(np.round(cell / coarse).astype(int), 4)
        caxes = [np.arange(n) * c / n for n, c in zip(cshape, cell)]
        cgrid = np.stack(np.meshgrid(*caxes, indexing="ij"), axis=-1).reshape(-1, 3)
        far = _shell_sum(cgrid, tree, split, cutoff, sigma, epsilon, 2000
                         ).reshape(cshape)
        index = (grid / cell * cshape).T
        near = near + map_coordinates(far, index, order=3, mode="grid-wrap")
    density = len(framework) / float(np.prod(cell))
    tail_k = lj_tail(density, sigma, epsilon, cutoff) if tail else 0.0
    values = np.minimum(near + tail_k, CAP_K).reshape(shape)
    return WallGrid(values, cell, float(sigma), float(epsilon), float(cutoff),
                    float(tail_k))


def check_grid(grid: WallGrid, framework: Atoms, samples: int = 2000,
               seed: int = 0, below_k: float = 0.0) -> dict:
    """Interpolated against direct energies at random points where the
    direct energy is below ``below_k`` (the region that carries weight).
    Returns the mean and largest absolute error in K, the count, and the
    lowest interpolated energy where the direct one exceeds 1000 K, which
    must stay positive."""
    rng = np.random.default_rng(seed)
    cell, images = _images(framework, grid.cutoff)
    tree = cKDTree(images)
    points = rng.random((samples, 3)) * cell
    direct = np.empty(samples)
    for i, near in enumerate(tree.query_ball_point(points, grid.cutoff)):
        d2 = np.maximum(np.sum((images[near] - points[i]) ** 2, axis=1), 0.25)
        inv6 = grid.sigma ** 6 / d2 ** 3
        direct[i] = 4.0 * grid.epsilon * np.sum(inv6 * inv6 - inv6) + grid.tail_k
    keep = direct < below_k
    interpolated = grid.energy(points)
    error = np.abs(interpolated[keep] - direct[keep])
    # The cap must not leave a spline dip inside an atom: wherever the
    # direct energy is repulsive, the interpolation must stay above zero.
    wall = direct > 1000.0
    return {"mean_abs_k": float(error.mean()) if keep.any() else 0.0,
            "max_abs_k": float(error.max()) if keep.any() else 0.0,
            "points": int(keep.sum()),
            "lowest_inside_wall_k": float(interpolated[wall].min()) if wall.any() else None}

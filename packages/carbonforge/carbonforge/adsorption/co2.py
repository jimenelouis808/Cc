"""CO2 in a rigid carbon framework: a three-site molecule with charges.

A single Lennard-Jones sphere describes H2 well and CO2 badly: CO2 is
linear, 3.5 A long, and carries a quadrupole that is a large part of
how two molecules attract and of how it packs in a pore. This module
is therefore separate from :mod:`carbonforge.adsorption.gcmc` rather
than a new entry in its table of adsorbates.

The model
---------
* **CO2 is TraPPE** (Potoff & Siepmann, *AIChE J.* **47** (2001) 1676):
  rigid and linear, C=O 1.16 A; C sigma 2.80 A, epsilon/k 27.0 K,
  charge +0.70 e; O sigma 3.05 A, epsilon/k 79.0 K, charge -0.35 e. It
  was fitted to the vapour-liquid coexistence curve, which is why the
  empty-box test below can hold it to the real gas.
* **The wall is Steele's graphite carbon**, sigma 3.40 A, epsilon/k
  28.0 K, combined with Lorentz-Berthelot, unless it is TYPED: then
  :func:`wall_parameters` gives every atom its own sigma, epsilon and
  charge from :mod:`carbonforge.forcefields` (``assign_types`` and
  ``ELECTRODE_PARAMS``), and the wall's charges enter the Ewald sum:
  a real-space term against the charged atoms, and the wall's share of
  the structure factor from the start. Those charges on doped and
  functionalised carbon are REPRESENTATIVE, not established -- the
  parameter table says so of each one -- and every result built on them
  inherits that.
* **Electrostatics by Ewald summation**, with the structure factor kept
  and updated incrementally, so a move costs one evaluation over the
  k-vectors rather than a full sum. Intramolecular pairs are excluded,
  which is what makes a molecule's self-energy a constant to add on
  insertion and remove on deletion.
* **Classical, no Feynman-Hibbs**: CO2 at 273-298 K is far from the
  quantum regime that makes the correction necessary for H2 at 77 K.
* **No tail corrections** on the Lennard-Jones terms beyond the cutoff.
  At 12 A they are a fraction of a per cent of a pore's adsorption
  energy; the empty-box test is where their absence would show.

The reservoir is Peng-Robinson CO2. Its fugacity is what a GCMC needs,
and below about 5 MPa at room temperature it is within a few per cent
of the reference equation of state -- the same order as TraPPE's own
error, which is why a better reservoir would not buy a better result.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from ase import Atoms
from scipy.special import erf, erfc
from scipy.spatial import cKDTree

#: e^2 / (4 pi eps0 k_B), in K A. 1/(4 pi eps0) e^2/A is 14.399645 eV,
#: and k_B is 8.617333e-5 eV/K.
COULOMB_K_A: float = 14.399645 / 8.617333262e-5

AVOGADRO: float = 6.02214076e23
BOLTZMANN: float = 1.380649e-23        # J/K
MOLAR_MASS_CO2: float = 44.0095        # g/mol
MASS_C: float = 12.011

#: TraPPE CO2. Site order is O, C, O.
BOND_CO: float = 1.16
SITE_SIGMA = np.array([3.05, 2.80, 3.05])
SITE_EPSILON = np.array([79.0, 27.0, 79.0])
SITE_CHARGE = np.array([-0.35, 0.70, -0.35])



@dataclass(frozen=True)
class Species:
    """A rigid three-site molecule; site 1 is its centre.

    Linear by default: sites end, centre, end, with ``half`` the
    centre-to-end distance in A. A bent molecule gives ``body``, the
    three site positions in its own frame with site 1 at the origin
    (water: H, O, H). A site with sigma 0 carries charge only (N2's
    centre of mass, water's hydrogens). Critical constants are for the
    Peng-Robinson reservoir.

    ``wall_sigma`` and ``wall_epsilon``, per site, are the cross
    parameters with the framework's carbon when they were fitted as
    such rather than combined (Jiang and Sandler's ab initio C168
    potential, Steele's graphite one): they replace Lorentz-Berthelot
    against an untyped wall. A typed wall still combines per atom type.
    """

    name: str
    half: float
    sigma: tuple[float, float, float]
    epsilon: tuple[float, float, float]
    charge: tuple[float, float, float]
    molar_mass: float
    tc: float
    pc_mpa: float
    omega: float
    body: tuple | None = None
    wall_sigma: tuple | None = None
    wall_epsilon: tuple | None = None

    def frame(self) -> np.ndarray:
        """Site positions in the molecule's frame, (3, 3), centre at 0."""
        if self.body is not None:
            return np.asarray(self.body, dtype=float)
        return np.array([[0.0, 0.0, -self.half], [0.0, 0.0, 0.0],
                         [0.0, 0.0, self.half]])

    def extent(self) -> float:
        """Largest distance of a site from the centre, A."""
        return float(np.linalg.norm(self.frame(), axis=1).max())


#: TraPPE CO2 (Potoff & Siepmann 2001).
CO2 = Species("CO2", BOND_CO, (3.05, 2.80, 3.05), (79.0, 27.0, 79.0),
              (-0.35, 0.70, -0.35), 44.0095, 304.13, 7.3773, 0.22394)
#: TraPPE N2 (Potoff & Siepmann 2001): N-N 1.10 A, a massless charge at
#: the centre of mass keeps the molecule neutral and gives its quadrupole.
N2 = Species("N2", 0.55, (3.31, 0.0, 3.31), (36.0, 0.0, 36.0),
             (-0.482, 0.964, -0.482), 28.0134, 126.19, 3.3958, 0.0372)

#: Peng-Robinson binary interaction parameters. CO2-N2 from fits to
#: vapour-liquid equilibrium (around -0.02); at 0.1 MPa and 298 K the
#: reservoir is within 0.1 % of ideal whatever its value.
#: SPC/E water (Berendsen et al. 1987): O-H 1.0 A, H-O-H 109.47 deg,
#: LJ on O only. Site order H, O, H. Rigid and non-polarisable, and its
#: own vapour pressure is not water's: a humidity quoted against the
#: real saturation pressure is not the same humidity for the model.
_HOH = np.deg2rad(109.47) / 2
WATER = Species("H2O", 1.0, (0.0, 3.166, 0.0), (0.0, 78.20, 0.0),
                (0.4238, -0.8476, 0.4238), 18.0153, 647.10, 22.064, 0.3443,
                body=((-np.sin(_HOH), 0.0, np.cos(_HOH)), (0.0, 0.0, 0.0),
                      (np.sin(_HOH), 0.0, np.cos(_HOH))))

PR_KIJ: dict[frozenset, float] = {frozenset(("CO2", "N2")): -0.017}

#: Jiang and Sandler, J. Am. Chem. Soc. 127 (2005) 11989, Table 1: the
#: molecules and their two framework potentials for C168. CO2 is Harris
#: and Yung's EPM2 (C 2.785 A / 28.999 K / +0.6645 e, O 3.064 A /
#: 82.997 K, C=O 1.161 A); theirs bends (k_theta/k_B 153 355.79 K/rad^2),
#: this one is RIGID, which removes a degree of freedom their q_st
#: subtracts back out. N2 is Murthy's (3.32 A / 36.4 K, N-N 1.10 A, -0.482
#: e on each N and +0.964 e at the centre). Cross parameters with the
#: framework carbon, per site, O-C-O and N-centre-N:
#: "ab_initio" is their MP2-based fit to C30 cuts of C168, "steele" the
#: graphite potential they compare it with.
JIANG_SANDLER_CROSS = {
    ("CO2", "ab_initio"): ((3.132, 3.443, 3.132), (55.180, 35.921, 55.180)),
    ("CO2", "steele"): ((3.16, 3.11, 3.16), (45.6, 27.0, 45.6)),
    ("N2", "ab_initio"): ((3.542, 0.0, 3.542), (36.902, 0.0, 36.902)),
    ("N2", "steele"): ((3.36, 0.0, 3.36), (33.4, 0.0, 33.4)),
}
CO2_EPM2 = Species("CO2", 1.161, (3.064, 2.785, 3.064), (82.997, 28.999, 82.997),
                   (-0.33225, 0.6645, -0.33225), 44.0095, 304.13, 7.3773, 0.22394)
N2_MURTHY = Species("N2", 0.55, (3.32, 0.0, 3.32), (36.4, 0.0, 36.4),
                    (-0.482, 0.964, -0.482), 28.0134, 126.19, 3.3958, 0.0372)


def jiang_sandler(name: str, potential: str) -> Species:
    """Jiang and Sandler's CO2 or N2 with the "ab_initio" or "steele"
    framework potential of their Table 1 (see :data:`JIANG_SANDLER_CROSS`)."""
    from dataclasses import replace
    base = {"CO2": CO2_EPM2, "N2": N2_MURTHY}[name]
    sigma, epsilon = JIANG_SANDLER_CROSS[name, potential]
    return replace(base, wall_sigma=sigma, wall_epsilon=epsilon)

#: Steele graphite carbon.
WALL_SIGMA: float = 3.40
WALL_EPSILON: float = 28.0

CUTOFF: float = 12.0

#: CO2 critical constants and acentric factor, for Peng-Robinson.
CO2_TC: float = 304.13
CO2_PC_MPA: float = 7.3773
CO2_OMEGA: float = 0.22394


# --------------------------------------------------------------------------
# The reservoir
# --------------------------------------------------------------------------

def peng_robinson(temperature: float, pressure_mpa: float) -> tuple[float, float]:
    """``(Z, phi)`` of CO2 gas: compressibility and fugacity coefficient.

    The vapour root (the largest real Z). Refused in the two-phase or
    liquid region, where the gas root is not the stable one and a
    reservoir there would be a different fluid.
    """
    if temperature < CO2_TC:
        # Saturation pressure from the Wagner-type correlation would be
        # better; PR's own vapour pressure is within a few per cent and
        # is the consistent bound for PR's own roots.
        psat = _pr_saturation_pressure(temperature)
        if pressure_mpa >= psat:
            raise ValueError(
                f"{pressure_mpa} MPa is at or above CO2's saturation "
                f"pressure at {temperature} K ({psat:.2f} MPa by "
                "Peng-Robinson): the reservoir would be liquid.")
    r = 8.314462618
    tc, pc = CO2_TC, CO2_PC_MPA * 1e6
    kappa = 0.37464 + 1.54226 * CO2_OMEGA - 0.26992 * CO2_OMEGA ** 2
    alpha = (1.0 + kappa * (1.0 - np.sqrt(temperature / tc))) ** 2
    a = 0.45724 * r ** 2 * tc ** 2 / pc * alpha
    b = 0.07780 * r * tc / pc
    p = pressure_mpa * 1e6
    big_a = a * p / (r * temperature) ** 2
    big_b = b * p / (r * temperature)
    roots = np.roots([1.0, -(1.0 - big_b), big_a - 3 * big_b ** 2 - 2 * big_b,
                      -(big_a * big_b - big_b ** 2 - big_b ** 3)])
    real = roots[np.abs(roots.imag) < 1e-10].real
    z = float(real.max())
    s2 = np.sqrt(2.0)
    ln_phi = (z - 1.0 - np.log(z - big_b)
              - big_a / (2 * s2 * big_b)
              * np.log((z + (1 + s2) * big_b) / (z + (1 - s2) * big_b)))
    return z, float(np.exp(ln_phi))


def _pr_saturation_pressure(temperature: float) -> float:
    """PR vapour pressure in MPa, by equal fugacities on both roots."""
    low, high = 1e-3, CO2_PC_MPA
    for _ in range(80):
        p = 0.5 * (low + high)
        r = 8.314462618
        tc, pc = CO2_TC, CO2_PC_MPA * 1e6
        kappa = 0.37464 + 1.54226 * CO2_OMEGA - 0.26992 * CO2_OMEGA ** 2
        alpha = (1.0 + kappa * (1.0 - np.sqrt(temperature / tc))) ** 2
        big_a = 0.45724 * r ** 2 * tc ** 2 / pc * alpha * p * 1e6 \
            / (r * temperature) ** 2
        big_b = 0.07780 * r * tc / pc * p * 1e6 / (r * temperature)
        roots = np.roots([1.0, -(1.0 - big_b),
                          big_a - 3 * big_b ** 2 - 2 * big_b,
                          -(big_a * big_b - big_b ** 2 - big_b ** 3)])
        real = np.sort(roots[np.abs(roots.imag) < 1e-10].real)
        real = real[real > big_b]
        if len(real) < 2:
            # One root: above saturation if it is liquid-like, else below.
            if real[0] < 0.3:
                high = p
            else:
                low = p
            continue
        s2 = np.sqrt(2.0)

        def ln_phi(z: float) -> float:
            return (z - 1.0 - np.log(z - big_b) - big_a / (2 * s2 * big_b)
                    * np.log((z + (1 + s2) * big_b) / (z + (1 - s2) * big_b)))

        if ln_phi(real[0]) < ln_phi(real[-1]):
            high = p
        else:
            low = p
    return 0.5 * (low + high)


def gas_density(temperature: float, pressure_mpa: float) -> float:
    """Bulk CO2 number density in molecules per A^3 (Peng-Robinson)."""
    z, _phi = peng_robinson(temperature, pressure_mpa)
    return pressure_mpa * 1e6 / (z * BOLTZMANN * temperature) * 1e-30


def activity(temperature: float, pressure_mpa: float) -> float:
    """beta f in molecules per A^3: what the insertion criterion needs."""
    _z, phi = peng_robinson(temperature, pressure_mpa)
    return phi * pressure_mpa * 1e6 / (BOLTZMANN * temperature) * 1e-30


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------

def molecule(centre: np.ndarray, axis: np.ndarray,
             half: float = BOND_CO) -> np.ndarray:
    """Sites of a linear three-site molecule centred at `centre`.

    Default is CO2 (O, C, O); pass ``half=species.half`` for another.
    """
    axis = axis / np.linalg.norm(axis)
    return np.array([centre - half * axis, centre, centre + half * axis])


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    """A rotation matrix uniform over SO(3), from a random unit quaternion."""
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def place(species: Species, centre: np.ndarray,
          rotation: np.ndarray) -> np.ndarray:
    """Sites of ``species`` with its centre at ``centre``, rotated."""
    return centre + species.frame() @ rotation.T


def random_axis(rng: np.random.Generator) -> np.ndarray:
    """A direction uniform on the sphere."""
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def _wrap(delta: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return delta - edges * np.round(delta / edges)


def _lj(r: np.ndarray, sigma: np.ndarray, epsilon: np.ndarray) -> np.ndarray:
    s6 = (sigma / r) ** 6
    return 4.0 * epsilon * (s6 * s6 - s6)


# --------------------------------------------------------------------------
# Ewald
# --------------------------------------------------------------------------

@dataclass
class Ewald:
    """Ewald summation in an orthorhombic box, with an updatable S(k).

    Only the half-space of k-vectors is stored; the sum over it is
    doubled. Energies are in kelvin.
    """

    edges: np.ndarray
    cutoff: float = CUTOFF
    precision: float = 1e-5
    alpha: float = field(init=False)
    kvecs: np.ndarray = field(init=False)
    weights: np.ndarray = field(init=False)
    structure: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        tail = np.sqrt(-np.log(self.precision))
        self.alpha = tail / self.cutoff
        k_max = 2.0 * self.alpha * tail
        n_max = np.ceil(k_max * self.edges / (2 * np.pi)).astype(int)
        grid = np.array(np.meshgrid(*[np.arange(-n, n + 1) for n in n_max],
                                    indexing="ij")).reshape(3, -1).T
        # Half-space: first nonzero component positive.
        keep = ((grid[:, 0] > 0)
                | ((grid[:, 0] == 0) & (grid[:, 1] > 0))
                | ((grid[:, 0] == 0) & (grid[:, 1] == 0) & (grid[:, 2] > 0)))
        k = 2 * np.pi * grid[keep] / self.edges
        k2 = np.sum(k * k, axis=1)
        inside = k2 <= k_max ** 2
        self.kvecs = k[inside]
        k2 = k2[inside]
        volume = float(np.prod(self.edges))
        # Doubled for the half space.
        self.weights = (COULOMB_K_A * 4.0 * np.pi / volume
                        * np.exp(-k2 / (4 * self.alpha ** 2)) / k2)
        self.structure = np.zeros(len(self.kvecs), dtype=complex)

    def terms(self, sites: np.ndarray, charges: np.ndarray) -> np.ndarray:
        """This set of charges' contribution to S(k)."""
        return np.exp(1j * (sites @ self.kvecs.T)).T @ charges

    def change(self, delta: np.ndarray) -> float:
        """Reciprocal energy change if S(k) became S(k) + delta."""
        new = self.structure + delta
        return float(np.sum(self.weights * (np.abs(new) ** 2
                                            - np.abs(self.structure) ** 2)))

    def reciprocal(self) -> float:
        return float(np.sum(self.weights * np.abs(self.structure) ** 2))

    def molecule_constant(self, species: Species = CO2) -> float:
        """Self and intramolecular corrections for ONE molecule, in K.

        The same for every molecule of a species (rigid, identical), so
        an insertion adds it and a deletion removes it.
        """
        sites = species.frame()
        q = np.asarray(species.charge)
        self_term = -COULOMB_K_A * self.alpha / np.sqrt(np.pi) * np.sum(q * q)
        intra = 0.0
        for i in range(3):
            for j in range(i + 1, 3):
                r = np.linalg.norm(sites[i] - sites[j])
                intra -= COULOMB_K_A * q[i] * q[j] * erf(self.alpha * r) / r
        return float(self_term + intra)


# --------------------------------------------------------------------------
# The system
# --------------------------------------------------------------------------

#: kcal/mol to K.
KCAL_TO_K: float = 503.2195


def wall_parameters(framework: Atoms, neutralise: bool = True,
                    forcefield: str = "adsorption") -> dict[str, object]:
    """Per-atom LJ sigma (A), epsilon (K) and charge (e) of a typed wall.

    ``forcefield="adsorption"`` (the default) types with
    :func:`carbonforge.forcefields.adsorption.assign_adsorption_types`
    and charges from ``ADSORPTION_PARAMS``, where carboxyl, hydroxyl and
    amine groups carry published, (nearly) neutral charges.
    ``"electrode"`` is the EDLC table, ``ELECTRODE_PARAMS``, whose
    carboxyl is charged like a carboxylate (-0.53 e per group) and
    inflates a CO2 Henry constant almost fourfold. An atom whose
    environment matched no type is refused rather than given a default:
    a wrong type is a wrong charge.

    The charges are per type and need not sum to zero over a group (an
    amine leaves -0.11 e, and in the electrode table a hydroxyl -0.03 e
    and a carboxyl -0.53 e). A charged
    framework in an Ewald sum is a different system (it sits in a
    neutralising background), so with ``neutralise`` the net charge is
    spread evenly over the ``C_sp2`` atoms -- the delocalised sheet,
    which is where a real compensating charge would go -- and the shift
    per atom is returned as ``shift``. Returns ``sigma``, ``epsilon``,
    ``charge``, the ``types``, the ``net_charge`` before neutralising
    and ``shift``.
    """
    if forcefield == "adsorption":
        from carbonforge.forcefields.adsorption import (
            ADSORPTION_PARAMS as table, assign_adsorption_types as typer)
    elif forcefield == "electrode":
        from carbonforge.forcefields.parameters import ELECTRODE_PARAMS as table
        from carbonforge.forcefields.typing import assign_types as typer
    else:
        raise ValueError(f"unknown force field {forcefield!r}: "
                         "'adsorption' or 'electrode'")

    typed = typer(framework)
    if typed.unresolved:
        raise ValueError(f"untyped atoms: {typed.unresolved[:5]}")
    missing = sorted(set(typed.types) - set(table))
    if missing:
        raise ValueError(f"no parameters for types {missing}")
    rows = [table[t] for t in typed.types]
    charge = np.array([r.charge for r in rows])
    net = float(charge.sum())
    shift = 0.0
    if neutralise and abs(net) > 1e-12:
        sheet = np.array([t == "C_sp2" for t in typed.types])
        if not sheet.any():
            raise ValueError("no C_sp2 atoms to neutralise over")
        shift = -net / int(sheet.sum())
        charge = charge + shift * sheet
    return {"sigma": np.array([r.sigma for r in rows]),
            "epsilon": np.array([r.epsilon for r in rows]) * KCAL_TO_K,
            "charge": charge, "types": typed.types,
            "net_charge": net, "shift": shift, "forcefield": forcefield}


class CO2System:
    """Molecules in a rigid carbon framework, with Ewald.

    ``wall`` is the output of :func:`wall_parameters` for a typed,
    possibly charged wall; ``None`` makes every framework atom Steele
    carbon without charge, which is the neutral case.
    """

    def __init__(self, framework: Atoms | None, edges: np.ndarray,
                 cutoff: float = CUTOFF, wall: dict | None = None,
                 species: tuple[Species, ...] = (CO2,),
                 wall_grids: dict | None = None):
        edges = np.asarray(edges, dtype=float)
        # Tabulated wall energies, {(species index, site): WallGrid}, from
        # :func:`wall_grids_for`. They replace the neighbour sum against
        # the wall; only for a neutral, untyped one.
        if wall_grids is not None and wall is not None:
            raise ValueError("wall grids are for a neutral, untyped wall: "
                             "a typed wall carries charges a grid cannot hold.")
        self.wall_grids = wall_grids
        if edges.min() < 2.0 * cutoff:
            raise ValueError(
                f"the shortest cell edge is {edges.min():.2f} A: the minimum "
                f"image needs at least twice the cutoff ({2 * cutoff:.2f} A).")
        self.edges = edges
        self.volume = float(np.prod(edges))
        self.cutoff = cutoff
        self.ewald = Ewald(edges, cutoff)
        self.species = tuple(species)
        self.site_q = [np.asarray(sp.charge, float) for sp in self.species]
        self.constants = [self.ewald.molecule_constant(sp)
                          for sp in self.species]
        self.constant = self.constants[0]
        self.wall_charge = None
        self.wall_frame_structure = None
        if framework is not None and len(framework):
            positions = np.asarray(framework.get_positions(), float) % edges
            self.wall = positions
            self.wall_tree = cKDTree(positions, boxsize=edges)
            # Mass of the whole framework, whatever its elements: the
            # loading is per kg of adsorbent.
            self.carbon_mass_g = float(np.sum(framework.get_masses())
                                       ) / AVOGADRO
            n = len(positions)
            if wall is None:
                sigma = np.full(n, WALL_SIGMA)
                epsilon = np.full(n, WALL_EPSILON)
            else:
                sigma = np.asarray(wall["sigma"], float)
                epsilon = np.asarray(wall["epsilon"], float)
                charge = np.asarray(wall["charge"], float)
                if np.any(charge != 0.0):
                    self.wall_charge = charge
                    charged = np.flatnonzero(charge != 0.0)
                    self.charged = positions[charged]
                    self.charged_q = charge[charged]
                    self.charged_tree = cKDTree(self.charged, boxsize=edges)
                    self.wall_frame_structure = self.ewald.terms(
                        self.charged, self.charged_q)
                    self.ewald.structure = self.wall_frame_structure.copy()
            # Lorentz-Berthelot per (wall atom, CO2 site); an atom with no
            # LJ (sigma 0, e.g. a hydroxyl H) contributes none.
            self.wall_sig, self.wall_eps = [], []
            for sp in self.species:
                if wall is None and sp.wall_sigma is not None:
                    # Fitted cross parameters against framework carbon.
                    ws = np.tile(np.asarray(sp.wall_sigma, float), (n, 1))
                    we = np.tile(np.asarray(sp.wall_epsilon, float), (n, 1))
                    self.wall_sig.append(ws)
                    self.wall_eps.append(we)
                    continue
                ss = np.asarray(sp.sigma)
                se = np.asarray(sp.epsilon)
                ws = 0.5 * (sigma[:, None] + ss[None, :])
                we = np.sqrt(epsilon[:, None] * se[None, :])
                we[sigma == 0.0] = 0.0
                self.wall_sig.append(ws)
                self.wall_eps.append(we)
        else:
            self.wall = None
            self.wall_tree = None
            self.carbon_mass_g = 0.0
        # Per species pair (a, b): 3x3 sigma, epsilon, q_i q_j.
        self.pairs = {}
        for a, sa in enumerate(self.species):
            for b, sb in enumerate(self.species):
                sig = 0.5 * (np.asarray(sa.sigma)[:, None]
                             + np.asarray(sb.sigma)[None, :])
                eps = np.sqrt(np.asarray(sa.epsilon)[:, None]
                              * np.asarray(sb.epsilon)[None, :])
                qq = self.site_q[a][:, None] * self.site_q[b][None, :]
                self.pairs[a, b] = (sig, eps, qq)
        self.reach = 2 * max(sp.extent() for sp in self.species) + 0.5
        self.molecules: list[np.ndarray] = []      # each (3, 3)
        self.kinds: list[int] = []                 # species index of each

    # -- energies ---------------------------------------------------------

    def wall_energy(self, sites: np.ndarray, kind: int = 0) -> float:
        if self.wall_tree is None:
            return 0.0
        if self.wall_grids is not None:
            total = float(sum(self.wall_grids[kind, s].energy(sites[s])[0]
                              for s in range(3) if (kind, s) in self.wall_grids))
            phi = self.wall_grids.get("phi")
            if phi is not None:
                q = self.site_q[kind]
                charged = q != 0.0
                if np.any(charged):
                    total += float(q[charged] @ phi.energy(sites[charged]))
            return total
        total = 0.0
        for s in range(3):
            near = self.wall_tree.query_ball_point(sites[s] % self.edges,
                                                   self.cutoff)
            if near:
                r = np.linalg.norm(_wrap(self.wall[near] - sites[s],
                                         self.edges), axis=1)
                total += float(np.sum(_lj(np.maximum(r, 0.5),
                                          self.wall_sig[kind][near, s],
                                          self.wall_eps[kind][near, s])))
            if self.wall_charge is not None:
                near = self.charged_tree.query_ball_point(
                    sites[s] % self.edges, self.cutoff)
                if near:
                    r = np.maximum(np.linalg.norm(_wrap(
                        self.charged[near] - sites[s], self.edges), axis=1),
                        0.5)
                    total += float(COULOMB_K_A * self.site_q[kind][s]
                                   * np.sum(self.charged_q[near]
                                            * erfc(self.ewald.alpha * r) / r))
        return total

    def fluid_energy(self, sites: np.ndarray, skip: int | None = None,
                     kind: int = 0) -> float:
        """LJ + real-space Coulomb of one molecule with all the others."""
        if not self.molecules:
            return 0.0
        others = np.asarray(self.molecules)
        kinds = np.asarray(self._all_kinds(), dtype=int)
        if skip is not None:
            others = np.delete(others, skip, axis=0)
            kinds = np.delete(kinds, skip)
            if not len(others):
                return 0.0
        # Molecule cutoff on centres, generous by the molecule's length.
        centre = sites[1]
        dc = np.linalg.norm(_wrap(others[:, 1] - centre, self.edges), axis=1)
        near = dc < self.cutoff + self.reach
        others, kinds = others[near], kinds[near]
        total = 0.0
        for b in np.unique(kinds):
            theirs = others[kinds == b]
            sig, eps, qq = self.pairs[kind, int(b)]
            delta = _wrap(theirs[:, None, :, :] - sites[None, :, None, :],
                          self.edges)           # (m, 3 mine, 3 theirs, 3)
            r = np.maximum(np.linalg.norm(delta, axis=-1), 0.5)
            inside = r < self.cutoff
            lj = _lj(r, sig[None], eps[None])
            coulomb = COULOMB_K_A * qq[None] * erfc(self.ewald.alpha * r) / r
            total += float(np.sum((lj + coulomb) * inside))
        return total

    def total_energy(self) -> float:
        """Every term from scratch. For checking the incremental moves."""
        total = 0.0
        saved, saved_kinds = self.molecules, self._all_kinds()
        for i, sites in enumerate(saved):
            k = saved_kinds[i]
            total += self.wall_energy(sites, k)
            self.molecules, self.kinds = saved[:i], saved_kinds[:i]
            total += self.fluid_energy(sites, kind=k)
        self.molecules, self.kinds = saved, saved_kinds
        frame = (self.wall_frame_structure if self.wall_frame_structure
                 is not None else np.zeros_like(self.ewald.structure))
        structure = frame.copy()
        for sites, k in zip(saved, saved_kinds):
            structure += self.ewald.terms(sites, self.site_q[k])
        # The wall-wall reciprocal energy is a constant of the rigid
        # framework and is not part of any move: subtract it.
        total += float(np.sum(self.ewald.weights * (np.abs(structure) ** 2
                                                    - np.abs(frame) ** 2)))
        total += sum(self.constants[k] for k in saved_kinds)
        return total

    # -- moves ------------------------------------------------------------

    def insertion(self, sites: np.ndarray,
                  kind: int = 0) -> tuple[float, np.ndarray]:
        delta = self.ewald.terms(sites, self.site_q[kind])
        energy = (self.wall_energy(sites, kind)
                  + self.fluid_energy(sites, kind=kind)
                  + self.ewald.change(delta) + self.constants[kind])
        return energy, delta

    def deletion(self, index: int) -> tuple[float, np.ndarray]:
        sites, kind = self.molecules[index], self.kind_of(index)
        delta = -self.ewald.terms(sites, self.site_q[kind])
        energy = -(self.wall_energy(sites, kind)
                   + self.fluid_energy(sites, index, kind)
                   + self.constants[kind]) + self.ewald.change(delta)
        return energy, delta

    def displacement(self, index: int, trial: np.ndarray) -> tuple[float, np.ndarray]:
        old, kind = self.molecules[index], self.kind_of(index)
        q = self.site_q[kind]
        delta = self.ewald.terms(trial, q) - self.ewald.terms(old, q)
        energy = (self.wall_energy(trial, kind)
                  + self.fluid_energy(trial, index, kind)
                  - self.wall_energy(old, kind)
                  - self.fluid_energy(old, index, kind)
                  + self.ewald.change(delta))
        return energy, delta

    def kind_of(self, index: int) -> int:
        """Species index of a molecule; 0 (the first species) for one
        placed in ``molecules`` directly, without :meth:`add`."""
        return self.kinds[index] if index < len(self.kinds) else 0

    def _all_kinds(self) -> list[int]:
        return [self.kind_of(i) for i in range(len(self.molecules))]

    def add(self, sites: np.ndarray, kind: int, delta: np.ndarray) -> None:
        self.molecules.append(sites)
        self.kinds.append(kind)
        self.ewald.structure += delta

    def remove(self, index: int, delta: np.ndarray) -> None:
        self.kinds = self._all_kinds()
        self.molecules.pop(index)
        self.kinds.pop(index)
        self.ewald.structure += delta


# --------------------------------------------------------------------------
# The simulation
# --------------------------------------------------------------------------

@dataclass
class CO2Result:
    """One state point."""

    temperature: float
    pressure_mpa: float
    mean_count: float
    count_error: float
    mol_per_kg: float            # absolute, per kg of framework carbon
    excess_mol_per_kg: float     # beyond bulk gas in the accessible volume
    bulk_count: float            # bulk gas molecules the same volume holds
    acceptance: dict[str, float]
    energy_drift_k: float        # incremental vs recomputed, at the end
    warnings: list[str] = field(default_factory=list)
    #: Final configuration, only with ``keep_configuration``: one entry
    #: per molecule, ``{"species": name, "sites": (3, 3) list}``.
    configuration: list[dict] | None = None


def run_co2_gcmc(
    framework: Atoms | None,
    temperature: float,
    pressure_mpa: float,
    equilibration: int = 100_000,
    production: int = 200_000,
    seed: int = 0,
    edges: np.ndarray | None = None,
    void_fraction: float | None = None,
    blocks: int = 10,
    cutoff: float = CUTOFF,
    wall: dict | None = None,
    keep_configuration: bool = False,
) -> CO2Result:
    """Grand-canonical CO2 in a rigid carbon framework.

    Moves, each a quarter: insertion (random centre and orientation),
    deletion, translation (up to 1 A), rotation (a fresh random axis
    about the same centre). The incremental energy is checked against a
    full recomputation at the end and the difference is reported, since
    an Ewald update that drifts would bias every average silently.

    Parameters
    ----------
    framework
        Orthorhombic periodic carbon, or ``None`` for the empty box
        (with ``edges``).
    wall
        :func:`wall_parameters` of the framework, for a typed and
        charged wall. ``None`` treats every atom as neutral Steele
        carbon.
    temperature, pressure_mpa
        State point. The reservoir is Peng-Robinson CO2 and is refused
        at or above saturation.
    equilibration, production
        Move counts; only production is averaged.
    seed
        For reproducibility.
    edges
        Box edges in A when there is no framework.
    void_fraction
        Accessible fraction for the excess. ``None`` uses the whole
        cell and overstates the bulk correction, as for H2.

    Returns
    -------
    CO2Result
    """
    rng = np.random.default_rng(seed)
    if framework is not None:
        cell = np.asarray(framework.cell, dtype=float)
        box = np.diag(cell).copy()
        if not np.allclose(cell - np.diag(box), 0.0):
            raise ValueError("the framework cell must be orthorhombic.")
    else:
        if edges is None:
            raise ValueError("an empty box needs `edges`.")
        box = np.asarray(edges, dtype=float)
    system = CO2System(framework, box, cutoff, wall)
    beta = 1.0 / temperature
    zeta = activity(temperature, pressure_mpa)
    volume = system.volume
    tried = dict.fromkeys(("insert", "delete", "move", "rotate"), 0)
    accepted = dict.fromkeys(tried, 0)
    running = 0.0
    counts: list[int] = []
    for step in range(equilibration + production):
        choice = rng.random()
        n = len(system.molecules)
        if choice < 0.25:
            tried["insert"] += 1
            sites = molecule(rng.random(3) * box, random_axis(rng))
            energy, delta = system.insertion(sites)
            if rng.random() < zeta * volume / (n + 1) * np.exp(
                    -beta * min(energy, 1e6)):
                system.add(sites, 0, delta)
                running += energy
                accepted["insert"] += 1
        elif choice < 0.5:
            tried["delete"] += 1
            if n:
                index = int(rng.integers(n))
                energy, delta = system.deletion(index)
                if rng.random() < n / (zeta * volume) * np.exp(
                        -beta * energy):
                    system.remove(index, delta)
                    running += energy
                    accepted["delete"] += 1
        else:
            kind = "move" if choice < 0.75 else "rotate"
            tried[kind] += 1
            if n:
                index = int(rng.integers(n))
                old = system.molecules[index]
                centre = old[1]
                if kind == "move":
                    centre = (centre + (rng.random(3) - 0.5) * 2.0) % box
                    axis = old[2] - old[1]
                else:
                    axis = random_axis(rng)
                trial = molecule(centre, axis)
                energy, delta = system.displacement(index, trial)
                if energy < 0 or rng.random() < np.exp(-beta * energy):
                    system.molecules[index] = trial
                    system.ewald.structure += delta
                    running += energy
                    accepted[kind] += 1
        if step >= equilibration:
            counts.append(len(system.molecules))

    drift = abs(running - system.total_energy())
    sampled = np.asarray(counts, dtype=float)
    means = np.array([b.mean() for b in np.array_split(sampled, blocks)])
    mean = float(sampled.mean())
    error = float(means.std(ddof=1) / np.sqrt(blocks))
    accessible = 1.0 if void_fraction is None else float(void_fraction)
    bulk = gas_density(temperature, pressure_mpa) * volume * accessible
    warnings: list[str] = []
    if void_fraction is None and framework is not None:
        warnings.append("no void fraction: the excess uses the whole cell "
                        "and overstates the bulk correction.")
    if error > 0.05 * max(mean, 1.0):
        warnings.append(f"block error {100 * error / max(mean, 1):.0f} % "
                        "of the mean: too short to quote.")
    if drift > 1e-6 * max(1.0, abs(running)) + 1e-3:
        warnings.append(f"incremental energy drifted {drift:.3g} K from a "
                        "full recomputation: the Ewald update is wrong.")
    per_kg = (1.0 / (system.carbon_mass_g * 1e-3 * AVOGADRO)
              if system.carbon_mass_g else 0.0)
    return CO2Result(
        temperature=temperature, pressure_mpa=pressure_mpa,
        mean_count=mean, count_error=error,
        mol_per_kg=mean * per_kg, excess_mol_per_kg=(mean - bulk) * per_kg,
        bulk_count=bulk,
        acceptance={k: accepted[k] / tried[k] if tried[k] else 0.0
                    for k in tried},
        energy_drift_k=drift, warnings=warnings,
        configuration=([{"species": system.species[k].name,
                        "sites": np.asarray(m).tolist()}
                       for m, k in zip(system.molecules, system._all_kinds())]
                      if keep_configuration else None))


def henry_co2(framework: Atoms, temperature: float, samples: int = 200_000,
              seed: int = 0, cutoff: float = CUTOFF,
              wall: dict | None = None,
              species: Species = CO2,
              wall_grids: dict | None = None) -> tuple[float, float]:
    """Widom estimate of a molecule's Henry constant and zero-coverage q_st.

    ``species`` defaults to TraPPE CO2. Random centre and orientation.
    ``wall_grids`` (:func:`wall_grids_for`, built for ``(species,)``)
    replaces the neighbour sum against the wall by interpolation. With a charged ``wall`` the
    energy includes the Ewald interaction with the wall's charges (and
    the molecule's own periodic images, which are negligible in a cell
    of 24 A or more). Returns ``(K_H in mol/kg/MPa, q_st in kJ/mol)`` on the
    same basis as :mod:`carbonforge.adsorption.henry`.
    """
    rng = np.random.default_rng(seed)
    cell = np.diag(np.asarray(framework.cell, dtype=float))
    system = CO2System(framework, cell, cutoff, wall, species=(species,),
                       wall_grids=wall_grids)
    energies = np.empty(samples)
    for i in range(samples):
        sites = place(species, rng.random(3) * cell, random_rotation(rng))
        if system.wall_charge is None:
            energies[i] = system.wall_energy(sites)
        else:
            energies[i] = system.insertion(sites)[0] - system.constant
    energies = np.minimum(energies, 5e4)
    weight = np.exp(-energies / temperature)
    mean_weight = float(weight.mean())
    # <N>/P = V <w> / (k_B T); per kg of carbon.
    per_pa = system.volume * 1e-30 * mean_weight / (BOLTZMANN * temperature)
    k_h = per_pa * 1e6 / AVOGADRO / (system.carbon_mass_g * 1e-3)
    mean_u = float(np.sum(weight * energies) / np.sum(weight))
    q_st = (-mean_u + temperature) * 8.314462618e-3
    return k_h, q_st


def wall_grids_for(cell: Atoms, species: tuple[Species, ...], cutoff: float,
                   spacing: float | None = None, wall: dict | None = None,
                   charges=None) -> dict:
    """Wall-energy grids for every LJ site of ``species``,
    ``{(species index, site): WallGrid}``, plus ``"phi"`` for a charged wall.

    ``cell`` is ONE periodic cell of the framework: the box of a
    simulation may be several copies of it. Sites with the same
    parameters share one grid. The cross parameters with carbon are the
    species' fitted ``wall_sigma``/``wall_epsilon`` where it has them and
    Lorentz-Berthelot with Steele carbon otherwise, as in
    :class:`CO2System`. The cutoff may exceed half the cell (the grid sums
    the images), and the LJ tail beyond it is included.

    A typed wall (``wall``, from :func:`wall_parameters`) changes two
    things. Its non-carbon atoms (O, H, N, B...) get Lorentz-Berthelot
    with their own table parameters, per atom; every CARBON keeps the
    carbon cross parameters above, whatever its type, so a decorated wall
    and its bare parent share the same carbon-gas potential and differ
    only by what was added. And its charges -- ``wall["charge"]``, or
    ``charges`` (one per atom, e.g. from DFT or tight binding) when given
    -- go into ``"phi"``, the wall's Ewald potential
    (:func:`~carbonforge.adsorption.grid.build_potential_grid`): a site of
    charge q at r then has energy ``q * phi(r)``. Use such grids with
    ``wall=None`` in :class:`CO2System`: the typing is in the grids.
    """
    from .grid import SPACING, build_potential_grid, build_wall_grid
    built: dict = {}
    grids: dict = {}
    if wall is not None:
        is_c = np.array([s == "C" for s in cell.get_chemical_symbols()])
        w_sig = np.asarray(wall["sigma"], float)
        w_eps = np.asarray(wall["epsilon"], float)
    for k, sp in enumerate(species):
        for s in range(3):
            if sp.wall_sigma is not None:
                sigma, epsilon = sp.wall_sigma[s], sp.wall_epsilon[s]
            else:
                sigma = 0.5 * (WALL_SIGMA + sp.sigma[s])
                epsilon = float(np.sqrt(WALL_EPSILON * sp.epsilon[s]))
                if sp.sigma[s] == 0.0:
                    epsilon = 0.0
            if wall is not None:
                lb_sig = 0.5 * (w_sig + sp.sigma[s])
                lb_eps = np.sqrt(w_eps * sp.epsilon[s])
                lb_eps[(w_sig == 0.0) | (sp.sigma[s] == 0.0)] = 0.0
                sig_atoms = np.where(is_c, sigma, lb_sig)
                eps_atoms = np.where(is_c, epsilon, lb_eps)
                if not np.any(eps_atoms > 0.0):
                    continue
                key = ("typed", round(float(sp.sigma[s]), 6), round(float(sp.epsilon[s]), 6),
                       round(float(sigma), 6), round(float(epsilon), 6))
                if key not in built:
                    built[key] = build_wall_grid(cell, sig_atoms, eps_atoms, cutoff,
                                                 spacing or SPACING)
                grids[k, s] = built[key]
                continue
            if epsilon == 0.0:
                continue
            key = (round(float(sigma), 6), round(float(epsilon), 6))
            if key not in built:
                built[key] = build_wall_grid(cell, sigma, epsilon, cutoff,
                                             spacing or SPACING)
            grids[k, s] = built[key]
    if wall is not None:
        q = np.asarray(wall["charge"] if charges is None else charges, float)
        if np.any(q != 0.0):
            grids["phi"] = build_potential_grid(cell, q, spacing or SPACING)
    return grids

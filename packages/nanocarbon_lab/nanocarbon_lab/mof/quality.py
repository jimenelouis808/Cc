"""Check a metal-organic framework: what is framework, what is guest, what is missing.

The carbon checks of :mod:`nanocarbon_lab.validation` do not apply: a MOF has metals
with four to eight neighbours, oxygens bridging three metals, and solvent sitting in its
pores. This module has its own, and the one idea it rests on is that **framework and
guest are told apart by periodicity, not by size or by a solvent list**.

The bond graph of a periodic structure records, for every bond, which image of the cell
it reaches. Walking a connected piece of it, any closed loop that comes back to its start
in another cell is a lattice vector the piece repeats along; the rank of those vectors is
the piece's dimensionality. A framework is 3 (or 2 for a layered MOF, whose layers stack
by van der Waals), a water molecule or a free DMF is 0, wherever it sits. That needs no
list of solvents and cannot mistake a big guest for a framework or a small framework for
a guest.

What is reported, and what is refused:

* **errors** (the structure is not usable as it stands): atoms closer than 0.7 Å,
  hydrogen with more than one neighbour, carbon with more than four, partial-occupancy
  sites that sit on top of each other (unresolved disorder), and no periodic framework.
* **warnings** (usable, but say so): partial occupancy anywhere, a metal outside the
  coordination its catalogue entry allows, a carbon with two neighbours at a bent angle
  or with one (a hydrogen is probably missing), a discrete metal complex in the pores,
  more than one framework (interpenetration).

Charge neutrality is **not** checked: it needs oxidation states for metals and linkers
that a structure file does not carry. Missing hydrogens, the usual way a CIF ends up
charged, are what the carbon check catches.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from ase.neighborlist import neighbor_list

from .catalog import MOFEntry

#: Bonds: covalent radii summed and scaled. Metal-oxygen bonds run 1.9-2.3 Å against
#: covalent sums of 1.9-2.4, so the margin needed is small; 1.15 keeps a Jahn-Teller
#: apical Cu-O (2.3-2.6 Å) out, which is why HKUST-1's Cu is allowed 4 to 6.
BOND_SCALE = 1.15

#: Closer than this, two atoms are the same atom twice: unresolved disorder or a bad file.
MIN_CONTACT = 0.7

#: A two-neighbour carbon is fine when linear (nitrile, alkyne, cyanide bridge); bent, it
#: is an sp2 carbon that has lost a hydrogen.
LINEAR_ANGLE = 160.0

#: Elements counted as framework metals for the checks (everything that is not a typical
#: organic or halogen element).
NONMETALS = frozenset({"H", "B", "C", "N", "O", "F", "P", "S", "Cl", "Se", "Br", "I", "Si"})


@dataclass
class MOFReport:
    """What :func:`mof_quality` found.

    Attributes
    ----------
    formula
        Chemical formula of the structure checked.
    framework_dimensionality
        Largest dimensionality among the metal-containing periodic pieces (3, 2, 1), or
        0 when there is none.
    n_frameworks
        How many separate periodic frameworks (more than one: interpenetrated).
    guests
        Formula of every discrete piece without a metal (solvent, free linker).
    guest_atoms
        Indices of their atoms.
    metal_coordination
        Coordination numbers found per metal element, sorted and unique.
    warnings, errors
        Messages, in Spanish, for the user.
    """

    formula: str
    framework_dimensionality: int
    n_frameworks: int
    guests: list[str] = field(default_factory=list)
    guest_atoms: list[int] = field(default_factory=list)
    metal_coordination: dict[str, list[int]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when there is nothing in ``errors``."""
        return not self.errors


def bonds(atoms: Atoms, scale: float = BOND_SCALE):
    """Bonded pairs with their cell shifts: ``(i, j, S)`` arrays, each pair both ways."""
    cutoffs = [covalent_radii[z] * scale for z in atoms.numbers]
    return neighbor_list("ijS", atoms, cutoffs)


def periodic_components(n: int, i: np.ndarray, j: np.ndarray, shifts: np.ndarray
                        ) -> list[tuple[list[int], int]]:
    """Connected pieces of a periodic bond graph and the dimensionality of each.

    Each atom is given the cell image it is reached in; a bond that reaches an already
    placed atom in a different image closes a loop through the lattice, and the rank of
    those loop vectors is how many directions the piece repeats along.

    Returns
    -------
    list of (atom indices, dimensionality)
    """
    adjacency: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(n)]
    for a, b, s in zip(i, j, shifts, strict=True):
        adjacency[a].append((b, s))
    image: list[np.ndarray | None] = [None] * n
    out = []
    for start in range(n):
        if image[start] is not None:
            continue
        image[start] = np.zeros(3, dtype=int)
        members, loops = [start], []
        queue = deque([start])
        while queue:
            a = queue.popleft()
            for b, s in adjacency[a]:
                reached = image[a] + s
                if image[b] is None:
                    image[b] = reached
                    members.append(b)
                    queue.append(b)
                elif np.any(reached != image[b]):
                    loops.append(reached - image[b])
        rank = int(np.linalg.matrix_rank(np.array(loops))) if loops else 0
        out.append((sorted(members), rank))
    return out


def _formula(atoms: Atoms, indices) -> str:
    return atoms[list(indices)].get_chemical_formula(mode="hill")


def mof_quality(atoms: Atoms, entry: MOFEntry | None = None) -> MOFReport:
    """Check a periodic MOF structure.

    Parameters
    ----------
    atoms
        The structure, periodic in three directions.
    entry
        Its catalogue entry, if known: its metals' coordination ranges are then checked.

    Returns
    -------
    MOFReport
        Framework and guests separated by periodicity, with errors and warnings.
    """
    symbols = np.array(atoms.get_chemical_symbols())
    n = len(atoms)
    i, j, shifts = bonds(atoms)
    degree = np.bincount(i, minlength=n)
    pieces = periodic_components(n, i, j, shifts)
    is_metal = np.array([s not in NONMETALS for s in symbols])

    frameworks = [(m, d) for m, d in pieces if d > 0 and is_metal[m].any()]
    report = MOFReport(formula=atoms.get_chemical_formula(mode="hill"),
                       framework_dimensionality=max((d for _, d in frameworks), default=0),
                       n_frameworks=len(frameworks))

    # --- Huéspedes: piezas discretas (dimensionalidad 0) ---------------------------------
    for members, dim in pieces:
        if dim > 0:
            if not is_metal[members].any():
                report.warnings.append(
                    f"Pieza periódica sin metales ({_formula(atoms, members)}): ¿un enlazante "
                    "que no llega al metal por una distancia mal resuelta?")
            continue
        if is_metal[members].any():
            report.warnings.append(
                f"Complejo metálico discreto en los poros ({_formula(atoms, members)}): no "
                "se quita, puede ser parte del material o un contraión.")
        else:
            report.guests.append(_formula(atoms, members))
            report.guest_atoms.extend(members)
    if not frameworks:
        report.errors.append("No hay ningún armazón periódico con metales: no es un MOF, o "
                             "las distancias metal-ligando están fuera de rango.")
    elif len(frameworks) > 1:
        report.warnings.append(f"{len(frameworks)} armazones separados: estructura "
                               "interpenetrada.")

    # --- Contactos imposibles -----------------------------------------------------------
    close_i, close_j = neighbor_list("ij", atoms, MIN_CONTACT)
    pairs = {tuple(sorted(p)) for p in zip(close_i, close_j, strict=True)}
    if pairs:
        report.errors.append(f"{len(pairs)} pares de átomos a menos de {MIN_CONTACT} Å: "
                             "desorden sin resolver o átomos duplicados.")

    # --- Valencia de los átomos orgánicos -------------------------------------------------
    guests = set(report.guest_atoms)
    over_h = [k for k in range(n) if symbols[k] == "H" and degree[k] > 1]
    over_c = [k for k in range(n) if symbols[k] == "C" and degree[k] > 4]
    if over_h:
        report.errors.append(f"{len(over_h)} hidrógenos con más de un vecino.")
    if over_c:
        report.errors.append(f"{len(over_c)} carbonos con más de cuatro vecinos.")
    missing = []
    for k in np.flatnonzero(symbols == "C"):
        if k in guests or degree[k] >= 3:
            continue
        if degree[k] <= 1:
            missing.append(int(k))
            continue
        a, b = [atoms.positions[jj] + s @ atoms.cell.array
                for jj, s in zip(j[i == k], shifts[i == k], strict=True)]
        u, v = a - atoms.positions[k], b - atoms.positions[k]
        angle = np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v),
                                             -1, 1)))
        if angle < LINEAR_ANGLE:
            missing.append(int(k))
    if missing:
        report.warnings.append(f"{len(missing)} carbonos con menos vecinos de los que su "
                               "geometría pide: probablemente faltan hidrógenos.")

    # --- Coordinación de los metales --------------------------------------------------------
    for element in sorted(set(symbols[is_metal])):
        found = sorted({int(degree[k]) for k in np.flatnonzero(symbols == element)
                        if k not in guests})
        report.metal_coordination[element] = found
        if entry is not None and element in entry.coordination:
            low, high = entry.coordination[element]
            outside = [c for c in found if not low <= c <= high]
            if outside:
                report.warnings.append(
                    f"{element} con coordinación {outside}, fuera de {low}-{high} para "
                    f"{entry.name}.")

    # --- Desorden (ocupación parcial del CIF) --------------------------------------------
    occupancy = atoms.info.get("occupancy")
    if occupancy:
        partial = [int(k) for k, occ in occupancy.items()
                   if any(float(v) < 0.999 for v in occ.values())]
        if partial:
            report.warnings.append(f"{len(partial)} sitios con ocupación parcial en el CIF.")
            overlap = [p for p in pairs if p[0] in partial or p[1] in partial]
            if overlap:
                report.errors.append("Sitios de ocupación parcial superpuestos: hay que "
                                     "elegir una de las posiciones antes de usarlo.")
    return report

"""Read a MOF from a CIF, take the guests out, and say what was done.

The CIF is the user's: no structure is bundled (see :mod:`nanocarbon_lab.mof.catalog`
for why). Reading goes through :func:`nanocarbon_lab.nanoparticle.crystal.read_crystal`,
which already refuses a file with no usable cell; what this module adds is the MOF part:

1. check the structure with :func:`~nanocarbon_lab.mof.quality.mof_quality`;
2. remove the guests -- discrete pieces with no metal, found by periodicity -- when asked;
3. check again, and record in ``atoms.info`` what came in, what went out and from where.

Nothing is invented. A missing hydrogen is reported, never added; a disordered site is
refused, never averaged; a structure with errors is returned with its report rather than
repaired, and :func:`read_mof` raises only when ``strict`` asks it to.
"""

from __future__ import annotations

from pathlib import Path

from ase import Atoms

from ..nanoparticle.crystal import read_crystal
from .catalog import MOFEntry, get_entry
from .quality import MOFReport, mof_quality


def read_mof(path: str | Path, entry: MOFEntry | str | None = None,
             remove_guests: bool = True, strict: bool = False) -> tuple[Atoms, MOFReport]:
    """Read and clean a MOF.

    Parameters
    ----------
    path
        A ``.cif`` (or anything ASE reads that has a cell).
    entry
        Catalogue entry or its name, to check metal coordination and record provenance.
    remove_guests
        Delete the discrete metal-free pieces (solvent, free linker) from the pores.
    strict
        Raise ``ValueError`` with the report's errors instead of returning them.

    Returns
    -------
    (atoms, report)
        The structure (without guests if removed) and the report on it. ``report.guests``
        lists what was removed, measured before removal.
    """
    if isinstance(entry, str):
        entry = get_entry(entry)
    atoms, crystal = read_crystal(path)
    first = mof_quality(atoms, entry)
    if remove_guests and first.guest_atoms:
        guests = set(first.guest_atoms)
        keep = [k for k in range(len(atoms)) if k not in guests]
        occupancy = atoms.info.get("occupancy")
        atoms = atoms[keep]
        if occupancy:
            # La ocupación del CIF va por índice: se renumera a los átomos que quedan
            atoms.info["occupancy"] = {str(new): occupancy[str(old)]
                                       for new, old in enumerate(keep)
                                       if str(old) in occupancy}
        report = mof_quality(atoms, entry)
        report.guests = first.guests
        report.guest_atoms = first.guest_atoms
        report.warnings.insert(0, f"Quitados {len(first.guests)} huéspedes "
                                  f"({len(first.guest_atoms)} átomos).")
    else:
        report = first
    atoms.info.update({"source": str(Path(path)), "quality_family": "mof",
                       "removed_guests": report.guests if remove_guests else []})
    if entry is not None:
        # Solo si hay entrada: extxyz devuelve un None como True al leerlo
        atoms.info.update({"mof_name": entry.name, "mof_doi": entry.doi})
    atoms.info.pop("spacegroup", None)          # no es serializable en extxyz
    if crystal.warnings:
        report.warnings.extend(crystal.warnings)
    if strict and report.errors:
        raise ValueError("; ".join(report.errors))
    return atoms, report

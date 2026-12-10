"""Metal-organic frameworks: catalogue, CIF import and checks.

* :mod:`~nanocarbon_lab.mof.catalog` -- forty-seven reference frameworks with their
  chemistry, net, tags and source article, filtered by :func:`find`; no structures
  bundled (CSD licence).
* :mod:`~nanocarbon_lab.mof.io` -- read a user's CIF, remove the guests, record what
  was done.
* :mod:`~nanocarbon_lab.mof.quality` -- framework against guest by periodicity, metal
  coordination, missing hydrogens, unresolved disorder.

**Deliberately not under** ``builders/``, for the reason :mod:`nanocarbon_lab.tmd` is
not: a MOF is not carbon, and the sp2 checks would reject a sound one. Building from
topology (SBU + linker + net), 2D layers on graphene and MOF/carbon interfaces are the
next phases; heterostructures will live in :mod:`nanocarbon_lab.hetero`, which composes
families.
"""

from .catalog import CATALOGUE, TAGS, MOFEntry, find, get_entry, layered
from .io import read_mof
from .quality import MOFReport, mof_quality, periodic_components

__all__ = ["CATALOGUE", "TAGS", "MOFEntry", "MOFReport", "find", "get_entry", "layered",
           "mof_quality", "periodic_components", "read_mof"]

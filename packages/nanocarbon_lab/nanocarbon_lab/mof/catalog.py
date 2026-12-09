"""The reference metal-organic frameworks: what they are and where they were reported.

A catalogue, not a database. Sixteen frameworks chosen because they cover what the
workspace studies (CO2, H2, water, supercapacitors, Na/K storage) and because four of
them are 2D layers that stack on graphene. Each entry carries the chemistry a check
needs (metals and their coordination), the net, an approximate pore size, and the
article that reported it.

**No crystal structures are bundled.** Most CIFs of these frameworks come from the
Cambridge Structural Database, whose licence does not allow redistributing them, and the
freely downloadable subset of CoRE MOF 2024 is a fraction of the whole. The user brings
the CIF; :func:`nanocarbon_lab.mof.io.read_mof` reads it and checks it against the
entry here.

**What was checked and what was not.** Every DOI whose ``doi_checked`` is set was looked
up on 2026-12-09 (bibliographic records, not the articles). The four left unset were
written from memory and still need that look-up; they are marked rather than dropped.
Pore sizes are approximate, for orientation only: the CIF gives the real ones.
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: Date of the DOI look-up recorded in ``doi_checked``.
CHECKED = "2026-12-09"


@dataclass(frozen=True)
class MOFEntry:
    """One reference framework.

    Attributes
    ----------
    name
        Usual name (``"HKUST-1"``).
    metals
        Metal elements of the framework.
    sbu
        Secondary building unit, in words (``"Cu paddlewheel"``).
    linker
        Organic linker, abbreviated (``"BTC"``).
    net
        RCSR topology symbol, or a description where none is standard.
    dimensionality
        3 for a framework, 2 for a layered material whose layers stack by van der Waals.
    pore_A
        Approximate largest pore diameter (Å), orientation only.
    coordination
        Allowed coordination number per metal, ``(min, max)``, counting every atom
        bonded to it. Used by :func:`nanocarbon_lab.mof.quality.mof_quality`.
    doi
        Article that reported the framework.
    doi_checked
        Date the DOI was looked up, or ``None`` if it was written from memory.
    uses
        Why it is in the catalogue.
    aliases
        Other names it is searched by.
    """

    name: str
    metals: tuple[str, ...]
    sbu: str
    linker: str
    net: str
    dimensionality: int
    pore_A: float
    coordination: dict[str, tuple[int, int]]
    doi: str
    doi_checked: str | None
    uses: str
    aliases: tuple[str, ...] = field(default=())


CATALOGUE: tuple[MOFEntry, ...] = (
    MOFEntry("MOF-5", ("Zn",), "Zn4O", "BDC", "pcu", 3, 15.0, {"Zn": (4, 4)},
             "10.1038/46248", None, "H2 and CH4 reference", ("IRMOF-1",)),
    MOFEntry("HKUST-1", ("Cu",), "Cu paddlewheel", "BTC", "tbo", 3, 13.0, {"Cu": (4, 6)},
             "10.1126/science.283.5405.1148", None, "CO2, open metal sites",
             ("Cu-BTC", "Cu3(BTC)2")),
    MOFEntry("UiO-66", ("Zr",), "Zr6O4(OH)4", "BDC", "fcu", 3, 11.0, {"Zr": (7, 8)},
             "10.1021/ja8057953", CHECKED, "water-stable framework"),
    MOFEntry("ZIF-8", ("Zn",), "tetrahedral Zn", "2-methylimidazolate", "sod", 3, 11.4,
             {"Zn": (4, 4)}, "10.1073/pnas.0602439103", CHECKED,
             "membranes; precursor of N-doped carbon"),
    MOFEntry("ZIF-67", ("Co",), "tetrahedral Co", "2-methylimidazolate", "sod", 3, 11.4,
             {"Co": (4, 4)}, "10.1126/science.1152516", None, "precursor of Co-N-C carbon"),
    MOFEntry("Mg-MOF-74", ("Mg",), "Mg chains", "dobdc", "honeycomb rod packing", 3, 11.0,
             {"Mg": (5, 6)}, "10.1021/ja8036096", CHECKED,
             "low-pressure CO2 record; water-sensitive", ("CPO-27-Mg", "Mg2(dobdc)")),
    MOFEntry("CALF-20", ("Zn",), "Zn triazolate layers", "1,2,4-triazolate + oxalate",
             "pillared layers", 3, 4.3, {"Zn": (5, 5)}, "10.1126/science.abi7281", CHECKED,
             "CO2 capture at plant scale; loses CO2 to water above ~40 % RH"),
    MOFEntry("SIFSIX-3-Cu", ("Cu", "Si"), "Cu + SiF6 pillars", "pyrazine", "pcu (pillared sql)",
             3, 3.5, {"Cu": (6, 6), "Si": (6, 6)}, "10.1038/ncomms5228", CHECKED,
             "trace CO2 and direct air capture"),
    MOFEntry("MIL-53(Al)", ("Al",), "Al-OH chains", "BDC", "sra", 3, 8.5, {"Al": (6, 6)},
             "10.1002/chem.200305413", CHECKED, "breathing framework"),
    MOFEntry("MIL-101(Cr)", ("Cr",), "Cr3O trimer", "BDC", "mtn", 3, 34.0, {"Cr": (5, 6)},
             "10.1126/science.1116275", CHECKED, "mesoporous cages; very large cell"),
    MOFEntry("NU-1000", ("Zr",), "Zr6 node", "TBAPy", "csq", 3, 31.0, {"Zr": (7, 8)},
             "10.1021/ja4050828", CHECKED, "mesoporous channels"),
    MOFEntry("MOF-303", ("Al",), "Al-OH chains", "pyrazole-3,5-dicarboxylate", "xhh", 3, 6.0,
             {"Al": (6, 6)}, "10.1126/sciadv.aat3198", CHECKED, "water harvesting from air"),
    MOFEntry("MOF-801", ("Zr",), "Zr6 node", "fumarate", "fcu", 3, 7.0, {"Zr": (7, 8)},
             "10.1021/ja500330a", CHECKED, "water adsorption; pore in the 5-7 Å range"),
    MOFEntry("Ni3(HITP)2", ("Ni",), "square-planar Ni", "HITP", "hcb (layers)", 2, 15.0,
             {"Ni": (4, 4)}, "10.1021/ja502765n", CHECKED,
             "conductive 2D layer; supercapacitor electrode; stacks on graphene"),
    MOFEntry("Cu3(HHTP)2", ("Cu",), "square-planar Cu", "HHTP", "hcb (layers)", 2, 15.0,
             {"Cu": (4, 6)}, "10.1021/cm301194a", CHECKED,
             "conductive 2D catecholate (M-CAT-1 family); stacks on graphene",
             ("Cu-CAT-1",)),
    MOFEntry("Cu-BHT", ("Cu",), "Cu-S4", "benzenehexathiolate", "kagome layers", 2, 4.0,
             {"Cu": (4, 4)}, "10.1038/ncomms8408", None,
             "highly conductive 2D layer; Na/K electrodes; stacks on graphene"),
)


def get_entry(name: str) -> MOFEntry:
    """Catalogue entry by name or alias, case-insensitively.

    Raises
    ------
    KeyError
        With the list of known names, if nothing matches.
    """
    key = name.strip().lower()
    for entry in CATALOGUE:
        if key == entry.name.lower() or key in (a.lower() for a in entry.aliases):
            return entry
    known = ", ".join(e.name for e in CATALOGUE)
    raise KeyError(f"No MOF called {name!r} in the catalogue. Known: {known}.")


def layered() -> tuple[MOFEntry, ...]:
    """The 2D layered frameworks: the ones that stack on graphene."""
    return tuple(e for e in CATALOGUE if e.dimensionality == 2)

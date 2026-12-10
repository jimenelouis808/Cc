"""The reference metal-organic frameworks: what they are and where they were reported.

A catalogue, not a database. Forty-seven frameworks chosen because they cover what the
workspace studies: H2 and CH4 storage, CO2 capture, water, ions (Na, K, Ca exchange and
sieving, battery electrodes), supercapacitors, and the 3-6.5 Å pores the carbon
structures lack. Five are 2D conductive layers that stack on graphene. Each entry
carries the chemistry a check needs (metals and their coordination), the net, an
approximate pore size, tags and the article that reported it; :func:`find` filters by
tag, metal, pore size and dimensionality.

One entry is not a MOF in the strict sense: copper hexacyanoferrate, a Prussian-blue
coordination framework with no organic linker, is here because it is the reference
Na/K-ion electrode the ion studies compare against.

**No crystal structures are bundled.** Most CIFs of these frameworks come from the
Cambridge Structural Database, whose licence does not allow redistributing them, and the
freely downloadable subset of CoRE MOF 2024 is a fraction of the whole. The user brings
the CIF; :func:`nanocarbon_lab.mof.io.read_mof` reads it and checks it against the
entry here.

**What was checked and what was not.** Every DOI whose ``doi_checked`` is set was looked
up on that date (bibliographic records, not the articles). One, Ni-MOF-74's, was not
found in any record and stays marked rather than dropped. Several entries share an
article (UiO-66 and UiO-67; MOF-801 and MOF-808; SIFSIX-3-Zn and SIFSIX-2-Cu-i). Pore
sizes are approximate, for orientation only: the CIF gives the real ones. Those of the
two benzene-core layers, Ni3(HIB)2 and Ni3(BHT)2, are estimates from the honeycomb
geometry, not reported values.
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: Dates of the DOI look-ups recorded in ``doi_checked``.
CHECKED = "2026-12-09"
CHECKED_2 = "2026-12-10"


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
    tags
        What it is studied for, from :data:`TAGS`; :func:`find` filters by them.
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
    tags: tuple[str, ...] = field(default=())


CATALOGUE: tuple[MOFEntry, ...] = (
    # --- Zn4O and Cu paddlewheel classics: H2 and CH4 storage -----------------------
    MOFEntry("MOF-5", ("Zn",), "Zn4O", "BDC", "pcu", 3, 15.0, {"Zn": (4, 4)},
             "10.1038/46248", CHECKED, "H2 and CH4 reference", ("IRMOF-1",),
             ("H2", "CH4")),
    MOFEntry("MOF-177", ("Zn",), "Zn4O", "BTB", "qom", 3, 11.8, {"Zn": (4, 4)},
             "10.1038/nature02311", CHECKED_2, "high surface area; H2 and CO2 at high pressure",
             (), ("H2", "CO2")),
    MOFEntry("MOF-210", ("Zn",), "Zn4O", "BTE + BPDC", "toz", 3, 27.0, {"Zn": (4, 4)},
             "10.1126/science.1192160", CHECKED_2,
             "BET 6240 m2/g; very large cell, high-pressure storage", (), ("H2", "CH4", "CO2")),
    MOFEntry("HKUST-1", ("Cu",), "Cu paddlewheel", "BTC", "tbo", 3, 13.0, {"Cu": (4, 6)},
             "10.1126/science.283.5405.1148", CHECKED, "CO2, open metal sites",
             ("Cu-BTC", "Cu3(BTC)2"), ("CO2", "CH4")),
    MOFEntry("MOF-505", ("Cu",), "Cu paddlewheel", "bptc", "nbo", 3, 8.3, {"Cu": (4, 6)},
             "10.1002/anie.200462787", CHECKED_2, "H2 at 77 K, open metal sites",
             ("NOTT-100",), ("H2", "CH4")),
    MOFEntry("PCN-14", ("Cu",), "Cu paddlewheel", "adip (anthracene tetracarboxylate)", "nbo",
             3, 8.0, {"Cu": (4, 6)}, "10.1021/ja0771639", CHECKED_2,
             "CH4 storage benchmark (230 v/v at 35 bar, absolute)", (), ("CH4",)),
    MOFEntry("DUT-49", ("Cu",), "Cu paddlewheel", "BBCDC", "fcu (cuboctahedral cages)", 3,
             24.0, {"Cu": (4, 6)}, "10.1038/nature17430", CHECKED_2,
             "negative gas adsorption: the framework contracts and releases gas", (),
             ("CH4", "flexible")),
    # --- Zr, Ti and Fe frameworks: water-stable, catalysis -----------------------
    MOFEntry("UiO-66", ("Zr",), "Zr6O4(OH)4", "BDC", "fcu", 3, 11.0, {"Zr": (7, 8)},
             "10.1021/ja8057953", CHECKED,
             "water-stable framework; alkali-ion sieving membranes (10.1126/sciadv.aaq0066)",
             (), ("water", "ions")),
    MOFEntry("UiO-66-NH2", ("Zr",), "Zr6O4(OH)4", "2-aminoterephthalate", "fcu", 3, 11.0,
             {"Zr": (7, 8)}, "10.1021/cm102601v", CHECKED_2,
             "amine-tagged UiO-66: CO2, ion sieving, post-synthetic chemistry", (),
             ("CO2", "ions", "water")),
    MOFEntry("UiO-67", ("Zr",), "Zr6O4(OH)4", "BPDC", "fcu", 3, 16.0, {"Zr": (7, 8)},
             "10.1021/ja8057953", CHECKED, "longer-linker UiO; same article as UiO-66", (),
             ("water",)),
    MOFEntry("MOF-801", ("Zr",), "Zr6 node", "fumarate", "fcu", 3, 7.0, {"Zr": (7, 8)},
             "10.1021/ja500330a", CHECKED, "water adsorption; pore in the 5-7 Å range", (),
             ("water",)),
    MOFEntry("MOF-808", ("Zr",), "Zr6 node (6-connected)", "BTC", "spn", 3, 18.4,
             {"Zr": (7, 8)}, "10.1021/ja500330a", CHECKED,
             "open Zr sites; catalysis and water; same article as MOF-801", (),
             ("water", "catalysis")),
    MOFEntry("NU-1000", ("Zr",), "Zr6 node", "TBAPy", "csq", 3, 31.0, {"Zr": (7, 8)},
             "10.1021/ja4050828", CHECKED, "mesoporous channels", (), ("catalysis",)),
    MOFEntry("PCN-222", ("Zr",), "Zr6 node (8-connected)", "TCPP (porphyrin)", "csq", 3, 37.0,
             {"Zr": (7, 8)}, "10.1002/anie.201204475", CHECKED_2,
             "mesoporous metalloporphyrin framework; biomimetic catalysis", ("MOF-545",),
             ("catalysis",)),
    MOFEntry("MIL-125(Ti)", ("Ti",), "Ti8O8(OH)4", "BDC", "bcu", 3, 12.5, {"Ti": (6, 6)},
             "10.1021/ja903726m", CHECKED_2, "photoactive Ti framework", ("MIL-125",),
             ("catalysis",)),
    MOFEntry("MIL-100(Fe)", ("Fe",), "Fe3O trimer", "BTC", "mtn", 3, 29.0, {"Fe": (5, 6)},
             "10.1039/b704325b", CHECKED_2, "mesoporous cages; catalysis; very large cell",
             ("MIL-100",), ("catalysis", "water")),
    MOFEntry("MIL-101(Cr)", ("Cr",), "Cr3O trimer", "BDC", "mtn", 3, 34.0, {"Cr": (5, 6)},
             "10.1126/science.1116275", CHECKED, "mesoporous cages; very large cell", (),
             ("water",)),
    MOFEntry("PCN-250", ("Fe", "Co"), "Fe2Co(mu3-O) trimer", "ABTC (azobenzene tetracarboxylate)",
             "soc", 3, 6.3, {"Fe": (5, 6), "Co": (5, 6)}, "10.1038/ncomms6723", CHECKED_2,
             "water-stable; volumetric H2 and CH4", ("PCN-250(Fe2Co)",), ("H2", "CH4", "water")),
    # --- Rod MOFs (Al, Cr chains) and water harvesting ---------------------------
    MOFEntry("MIL-53(Al)", ("Al",), "Al-OH chains", "BDC", "sra", 3, 8.5, {"Al": (6, 6)},
             "10.1002/chem.200305413", CHECKED, "breathing framework", (), ("flexible",)),
    MOFEntry("MIL-53(Cr)", ("Cr",), "Cr-OH chains", "BDC", "sra", 3, 8.5, {"Cr": (6, 6)},
             "10.1021/ja0276974", CHECKED_2, "the first breathing MIL-53 (over 5 Å)", (),
             ("flexible",)),
    MOFEntry("Al-fumarate", ("Al",), "Al-OH chains", "fumarate", "sra", 3, 6.0, {"Al": (6, 6)},
             "10.1002/anie.201410459", CHECKED_2,
             "commercial MIL-53 analogue, more rigid; water adsorption",
             ("A520", "Basolite A520", "MIL-53(Al)-FA"), ("water",)),
    MOFEntry("CAU-10", ("Al",), "helical Al-OH chains", "isophthalate", "Al rod packing", 3, 7.0,
             {"Al": (6, 6)}, "10.1021/cm3025445", CHECKED_2,
             "water adsorption for heat pumps", ("CAU-10-H",), ("water",)),
    MOFEntry("MIL-160(Al)", ("Al",), "helical Al-OH chains", "2,5-furandicarboxylate",
             "Al rod packing (CAU-10 type)", 3, 5.0, {"Al": (6, 6)}, "10.1002/adma.201502418",
             CHECKED_2, "hydrophilic; adsorption heat pumps; bio-based linker", ("MIL-160",),
             ("water",)),
    MOFEntry("MOF-303", ("Al",), "Al-OH chains", "pyrazole-3,5-dicarboxylate", "xhh", 3, 6.0,
             {"Al": (6, 6)}, "10.1126/sciadv.aat3198", CHECKED, "water harvesting from air", (),
             ("water",)),
    MOFEntry("NOTT-300", ("Al",), "Al-OH chains", "bptc", "Al rod packing", 3, 6.5,
             {"Al": (6, 6)}, "10.1038/nchem.1457", CHECKED_2,
             "CO2 and SO2 held by bridging OH; water-stable", ("MFM-300(Al)",), ("CO2", "water")),
    # --- MOF-74 family: open metal sites in hexagonal channels -------------------
    MOFEntry("Mg-MOF-74", ("Mg",), "Mg chains", "dobdc", "honeycomb rod packing", 3, 11.0,
             {"Mg": (5, 6)}, "10.1021/ja8036096", CHECKED,
             "low-pressure CO2 record; water-sensitive", ("CPO-27-Mg", "Mg2(dobdc)"), ("CO2",)),
    MOFEntry("Zn-MOF-74", ("Zn",), "Zn chains", "dobdc", "honeycomb rod packing", 3, 11.0,
             {"Zn": (5, 6)}, "10.1021/ja045123o", CHECKED_2,
             "first member of the family (rod-packing article)", ("CPO-27-Zn", "Zn2(dobdc)"),
             ("CO2",)),
    MOFEntry("Ni-MOF-74", ("Ni",), "Ni chains", "dobdc", "honeycomb rod packing", 3, 11.0,
             {"Ni": (5, 6)}, "10.1039/b515434k", None,
             "the most water-tolerant MOF-74; H2 and CO2", ("CPO-27-Ni", "Ni2(dobdc)"),
             ("CO2", "H2")),
    MOFEntry("Fe-MOF-74", ("Fe",), "Fe(II) chains", "dobdc", "honeycomb rod packing", 3, 11.0,
             {"Fe": (5, 6)}, "10.1126/science.1217544", CHECKED_2,
             "olefin/paraffin separation at open Fe(II) sites", ("Fe2(dobdc)", "CPO-27-Fe"),
             ("separation",)),
    MOFEntry("mmen-Mg2(dobpdc)", ("Mg",), "Mg chains + appended diamine", "dobpdc",
             "honeycomb rod packing", 3, 18.0, {"Mg": (5, 6)}, "10.1021/ja300034j", CHECKED_2,
             "cooperative CO2 chemisorption (step isotherm); direct air capture",
             ("Mg2(dobpdc)",), ("CO2",)),
    # --- ZIFs ---------------------------------------------------------------------
    MOFEntry("ZIF-8", ("Zn",), "tetrahedral Zn", "2-methylimidazolate", "sod", 3, 11.4,
             {"Zn": (4, 4)}, "10.1073/pnas.0602439103", CHECKED,
             "membranes; alkali-ion sieving; precursor of N-doped carbon", (),
             ("ions", "carbon precursor")),
    MOFEntry("ZIF-67", ("Co",), "tetrahedral Co", "2-methylimidazolate", "sod", 3, 11.4,
             {"Co": (4, 4)}, "10.1126/science.1152516", CHECKED, "precursor of Co-N-C carbon",
             (), ("carbon precursor",)),
    MOFEntry("ZIF-90", ("Zn",), "tetrahedral Zn", "imidazolate-2-carboxaldehyde", "sod", 3, 11.2,
             {"Zn": (4, 4)}, "10.1021/ja805222x", CHECKED_2,
             "aldehyde-lined pores, covalently modified after synthesis", (),
             ("separation",)),
    # --- Ultramicroporous (find(max_pore=6.5) lists every one) ---------------------
    MOFEntry("CALF-20", ("Zn",), "Zn triazolate layers", "1,2,4-triazolate + oxalate",
             "pillared layers", 3, 4.3, {"Zn": (5, 5)}, "10.1126/science.abi7281", CHECKED,
             "CO2 capture at plant scale; loses CO2 to water above ~40 % RH", (),
             ("CO2",)),
    MOFEntry("SIFSIX-3-Cu", ("Cu", "Si"), "Cu + SiF6 pillars", "pyrazine", "pcu (pillared sql)",
             3, 3.5, {"Cu": (6, 6), "Si": (6, 6)}, "10.1038/ncomms5228", CHECKED,
             "trace CO2 and direct air capture", (), ("CO2",)),
    MOFEntry("SIFSIX-3-Zn", ("Zn", "Si"), "Zn + SiF6 pillars", "pyrazine", "pcu (pillared sql)",
             3, 3.8, {"Zn": (6, 6), "Si": (6, 6)}, "10.1038/nature11893", CHECKED_2,
             "CO2 selectivity from pore size, not surface area", (),
             ("CO2",)),
    MOFEntry("SIFSIX-2-Cu-i", ("Cu", "Si"), "Cu + SiF6 pillars", "4,4'-dipyridylacetylene",
             "pcu, two-fold interpenetrated", 3, 5.2, {"Cu": (6, 6), "Si": (6, 6)},
             "10.1038/nature11893", CHECKED_2, "CO2/N2 and CO2/CH4; same article as SIFSIX-3-Zn",
             (), ("CO2",)),
    MOFEntry("NbOFFIVE-1-Ni", ("Ni", "Nb"), "Ni + NbOF5 pillars", "pyrazine",
             "pcu (pillared sql)", 3, 3.5, {"Ni": (6, 6), "Nb": (6, 6)},
             "10.1021/jacs.6b05345", CHECKED_2,
             "trace CO2 removal and air capture by physisorption",
             ("KAUST-7",), ("CO2",)),
    MOFEntry("UTSA-16", ("K", "Co"), "Co4 citrate cluster + K", "citrate", "K-Co citrate framework",
             3, 4.5, {"Co": (4, 6)}, "10.1038/ncomms1956", CHECKED_2,
             "CO2 at ambient conditions (160 cm3/cm3)", (), ("CO2",)),
    MOFEntry("UTSA-280", ("Ca",), "Ca chains", "squarate", "1D channels", 3, 3.5, {"Ca": (7, 8)},
             "10.1038/s41563-018-0206-2", CHECKED_2,
             "rigid sieve: admits ethylene, excludes ethane; a Ca framework", (),
             ("separation",)),
    # --- Ions: batteries, ion exchange --------------------------------------------
    MOFEntry("Cu hexacyanoferrate", ("Cu", "Fe"), "Cu-N≡C-Fe", "cyanide", "pcu (Prussian blue)",
             3, 4.6, {"Cu": (6, 6), "Fe": (6, 6)}, "10.1038/ncomms1563", CHECKED_2,
             "Prussian-blue analogue, a coordination framework without an organic linker: "
             "K/Na-ion electrode in water, 40 000 cycles", ("CuHCF",),
             ("ions", "battery")),
    MOFEntry("bio-MOF-1", ("Zn",), "Zn-adeninate columns", "adeninate + BPDC",
             "rod packing", 3, 8.0, {"Zn": (4, 4)}, "10.1021/ja902972w", CHECKED_2,
             "anionic framework; guest cations exchanged (drug release by cation exchange)", (),
             ("ions",)),
    # --- Conductive 2D layers: stack on graphene ----------------------------------
    MOFEntry("Ni3(HITP)2", ("Ni",), "square-planar Ni", "HITP", "hcb (layers)", 2, 15.0,
             {"Ni": (4, 4)}, "10.1021/ja502765n", CHECKED,
             "conductive 2D layer; neat-MOF supercapacitor electrode (10.1038/nmat4766); "
             "stacks on graphene", (), ("conductive", "supercapacitor")),
    MOFEntry("Cu3(HHTP)2", ("Cu",), "square-planar Cu", "HHTP", "hcb (layers)", 2, 15.0,
             {"Cu": (4, 6)}, "10.1021/cm301194a", CHECKED,
             "conductive 2D catecholate (M-CAT-1 family); stacks on graphene",
             ("Cu-CAT-1",), ("conductive",)),
    MOFEntry("Ni3(HIB)2", ("Ni",), "square-planar Ni", "hexaiminobenzene", "hcb (layers)", 2,
             8.0, {"Ni": (4, 4)}, "10.1021/jacs.7b07234", CHECKED_2,
             "conductive 2D layer; 760 F/cm3 as a supercapacitor pellet "
             "(10.1038/s41560-017-0044-5)",
             ("Ni-HAB", "Ni3(HAB)2"), ("conductive", "supercapacitor")),
    MOFEntry("Ni3(BHT)2", ("Ni",), "Ni bis(dithiolene)", "benzenehexathiolate", "hcb (layers)", 2,
             9.0, {"Ni": (4, 4)}, "10.1021/ja312380b", CHECKED_2,
             "pi-conjugated nanosheet; redox-tunable", ("Ni-BHT", "NiDT"), ("conductive",)),
    MOFEntry("Cu-BHT", ("Cu",), "Cu-S4", "benzenehexathiolate", "kagome layers", 2, 4.0,
             {"Cu": (4, 4)}, "10.1038/ncomms8408", CHECKED,
             "highly conductive 2D layer; Na/K electrodes; stacks on graphene", (),
             ("conductive", "ions", "battery")),
)

#: Tags used in the catalogue, with what each one means.
TAGS: dict[str, str] = {
    "H2": "hydrogen storage",
    "CH4": "methane storage",
    "CO2": "CO2 capture or separation",
    "water": "water adsorption, harvesting or stability in water",
    "ions": "ion exchange, sieving or transport (Na, K, Ca, Li)",
    "battery": "ion-battery electrode",
    "supercapacitor": "supercapacitor electrode",
    "conductive": "electrically conductive framework",
    "separation": "molecular separation by sieving or binding",
    "catalysis": "catalyst or photocatalyst",
    "flexible": "framework that breathes or contracts with guests",
    "carbon precursor": "pyrolysed into doped carbon",
}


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


def find(tag: str | None = None, metal: str | None = None, max_pore: float | None = None,
         min_pore: float | None = None, dimensionality: int | None = None
         ) -> tuple[MOFEntry, ...]:
    """Entries matching every criterion given.

    Parameters
    ----------
    tag
        One of :data:`TAGS` (case-insensitive).
    metal
        An element among the entry's metals (``"Zr"``).
    max_pore, min_pore
        Bounds on the approximate largest pore (Å), inclusive.
    dimensionality
        3 for frameworks, 2 for layers.

    Raises
    ------
    KeyError
        For a tag that is not in :data:`TAGS`.
    """
    if tag is not None:
        known = {t.lower(): t for t in TAGS}
        if tag.lower() not in known:
            raise KeyError(f"Unknown tag {tag!r}. Known: {', '.join(TAGS)}.")
        tag = known[tag.lower()]
    return tuple(
        e for e in CATALOGUE
        if (tag is None or tag in e.tags)
        and (metal is None or metal in e.metals)
        and (max_pore is None or e.pore_A <= max_pore)
        and (min_pore is None or e.pore_A >= min_pore)
        and (dimensionality is None or e.dimensionality == dimensionality)
    )

"""One description of "what to build", shared by the GUI and the CLI.

The GUI used to carry its own ninety-line ``if mode == ...`` chain mapping
widget values onto builder arguments, duplicating what the CLI already
knew. Three things fall out of writing that mapping down once:

* the GUI can hand a job to a **separate process**, because a
  :class:`Job` is a plain dataclass of built-in types and pickles
  cleanly, whereas a bound method closing over Tk variables does not;
* it can tell you **how big and how slow** a build will be before you
  commit to it, which matters when the same button produces either a
  60-atom cage in a tenth of a second or a 3000-atom coil in six
  minutes;
* it can show you the **equivalent command line**, so anything found by
  dragging sliders can be reproduced, scripted and put in a paper's
  methods section.

Nothing here imports tkinter, matplotlib or anything else the GUI needs.
That is deliberate: the worker subprocess imports this module, and it
should pay for numpy and the builders, not for a windowing toolkit.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

# Canonical mode names, grouped by material family. The GUI shows the
# family in one dropdown and the modes of that family in the next, so a
# carbon control never appears next to a dichalcogenide one.
CARBON_MODES = (
    # The capped tube stays first because the first entry is what the
    # window opens on, and changing that is a different decision from
    # adding a mode. The open tube goes next to it: `build_cnt` has
    # always existed and the command line has always exposed it, and only
    # the GUI insisted on a cap.
    "capped tube",
    "nanotube (open)",
    # One turn of a helix, closed on the z-torus: a real cell for a
    # plane-wave code rather than a fragment with two dangling ends.
    "coil (periodic, DFT)",
    # Periodic along its length, finite across it: the 1D counterpart of
    # graphene, and the builder has been here all along without the
    # window ever offering it.
    "nanoribbon",
    # A real (n, m) lattice wound on a helix, as opposed to the two coil
    # modes above, which mesh a surface. Its wall is graphitic and its
    # rings are hexagons; the price is that it has to be wide, because
    # bending a finished lattice can only stretch it.
    "nanocoil",
    "haeckelite",
    # The flat haeckelite lattice rolled. A cylinder is developable, so
    # the roll is an isometry and the census carries over unchanged --
    # the one curved builder here that does NOT have to derive its rings.
    "haeckelite tube",
    # A trivalent net of nothing but heptagons. It exists only in
    # hyperbolic geometry, and its smallest orientable realisation --
    # the Klein quartic, 56 atoms at genus 3 -- does not reach carbon's
    # bond lengths. The mode is here because the REFUSAL is the result,
    # and a result nobody can reach from the window is not a result.
    "heptanene",
    "coil (relaxed)",
    "fullerene",
    "nano-onion",
    # A nanotube bent until its ends meet. Genus 1, so sum(6-n) = 0 and
    # every pentagon is paired with a heptagon -- the cleanest test there
    # is of the disclination rule, because a torus is the surface the
    # coil papers are actually describing.
    # A wedge cut out of graphene and the edges joined. A cone is
    # developable, so the roll is an isometry and the apex angle is
    # QUANTISED by the disclination: sin(theta/2) = 1 - N/6, which is the
    # five angles Krishnan observed.
    "nanocone",
    "toroid",
    # The same ring, built the other way: a finished (n,m) lattice bent
    # until its ends meet, so the wall is ALL HEXAGONS and there are no
    # disclinations at all. The price is size -- bending can only stretch
    # a polyhex -- so it is a separate mode rather than a flag, exactly
    # as the two coil routes are.
    "toroid (polyhex)",
    # The third ring: straight all-hexagon arms joined by mitred KNEES,
    # each carrying two pentagons on the outer elbow and two heptagons on
    # the inner one. A 5-7 pair turns the axis 30 deg and a torus asks for
    # exactly twelve, so six knees is the whole budget -- the census is
    # exact by construction rather than derived from a remesh.
    "toroid (knees)",
    # The same knee on a helix instead of a ring. `nanocoil` winds a
    # finished lattice and can only stretch it, so it refuses a 25 A coil;
    # here the disclinations absorb the bend and a 12 A one comes out at
    # D/d 3.73, inside the published single-wall band.
    "coil (knees)",
    # One turn of the same coil, welded to itself through the cell
    # rather than left with two rims -- what a plane-wave code wants.
    # A periodic cell of a coil is a TORUS, so chi = 0 and the
    # pentagons and heptagons come out equal: 2 per knee of each.
    "coil (knees, periodic)",
    # The same node with six arms instead of two. A node of `c` arms is a
    # sphere with `c` holes, so sum(6-n) = 6(2-c) = -24 -- which is the
    # Schwarz P budget, reached with hexagons and exactly 24 heptagons and
    # NO pentagons, a minimal surface having no positive curvature at all.
    "schwarzite (knees)",
    # The same node with three arms at 120 deg, or four at 109.47.
    # A node of `c` arms is a sphere with `c` holes, so chi = 2-c and
    # sum(6-n) = 6(2-c), paid in heptagons alone -- six for the Y,
    # twelve for the tetrahedral node -- because a junction saddles
    # everywhere and can carry no pentagon. The implicit route returns
    # fifty pentagons and thirty-eight heptagons on a comparable Y.
    "junction (knees)",
    # The same node repeated on a net instead of standing alone. A
    # node of c arms is a sphere with c holes, so summed over a graph
    # sum_v 6(2 - deg v) = 12(V - E) -- which is exactly
    # SuperGraph.ring_budget, reached there from chi = 2(V - E). The
    # two laws agree to the integer on every net in that catalogue.
    "supernetwork (knees)",
    # The third route to an exact wall, the one the schwarzite literature
    # uses (Mackay & Terrones 1991; Koshino & Aoki 2016): flat graphene
    # patches on a coarse polyhedral map, the defects only at its
    # vertices. Schwarz P comes out as twelve octagons per cell and
    # nothing else that is not a hexagon; see builders/goldberg.py.
    "superstructure (Goldberg)",
    # Octahedral nodes and prism arms (builders/frame.py): the census is
    # the minimum the graph allows and every defect is isolated -- and it
    # builds finite CAGES, which the knee route cannot: a cage corner
    # carries six pentagons outside and twelve heptagons in its necks.
    "superstructure (frame)",
    # Geodesic-sphere nodes and antiprism arms (builders/geodesic.py): a
    # deltahedral carrier for cages whose arms are not on the bcc
    # directions. The five Platonic cages and the C60 of tubes come out
    # clean, every disclination placed.
    "superstructure (geodesic)",
    "junction",
    "schwarzite",
    "network",
    # A nanotube on every edge of a graph: the same implicit route as the
    # network above, with the net given rather than chosen from two. It
    # covers the 3D nets and the finite cages alike -- a C60 whose bonds
    # are tubes is the same construction as a cubic lattice of them.
    "supernetwork",
    "bead chain",
    "bamboo tube",
    "multi-wall",
    "bundle",
)

#: MX2 dichalcogenides, flat through curved. The curved two need even
#: rings to keep the M/X alternation, which is why they carry a `parity`
#: choice the carbon ones do not; see `tmd/curved.py`. Their defaults
#: differ on purpose: a junction is genus 0, where even rings are
#: sufficient and `split` always reaches a perfectly alternating net; a
#: schwarzite is not, so `flip` trades alternation for geometry.
TMD_MODES = (
    "TMD layers",
    "TMD bulk",
    "TMD ribbon",
    "TMD nanotube",
    "TMD coil",
    "TMD schwarzite",
    "TMD junction",
)

#: Stacks of two or more 2D layers, twisted or aligned. A third family
#: because a stack is neither carbon nor dichalcogenide -- it may be
#: either, or one of each, and its controls (twist angle, layer order)
#: belong to none of the other panels.
HETERO_MODES = (
    "twisted bilayer",
    "vdW stack",
)

#: A particle cut out of an imported crystal, optionally wrapped in
#: carbon. A fourth family because it is the only one whose input is a
#: FILE: the others are built from indices and lengths, and this one
#: starts from somebody's .cif, so its controls (a path, a shape, a
#: centring) belong to none of the other panels. Whether the particle is
#: coated is a parameter rather than a second mode -- the pipeline is the
#: same four steps either way, and `shells = 0` is the bare core.
NANOPARTICLE_MODES = (
    "nanoparticle",
)

FAMILIES = {
    "carbon": CARBON_MODES,
    "dichalcogenide": TMD_MODES,
    "heterostructure": HETERO_MODES,
    "nanoparticle": NANOPARTICLE_MODES,
}

MODES = CARBON_MODES + TMD_MODES + HETERO_MODES + NANOPARTICLE_MODES


def family_of(mode: str) -> str:
    """Which material family a mode belongs to."""
    for family, modes in FAMILIES.items():
        if mode in modes:
            return family
    raise ValueError(f"Unknown mode {mode!r}.")

# Modes that go through marching cubes + isotropic remeshing rather than a
# seed polyhedron. They cost orders of magnitude more time per atom, which
# is the single most useful thing to know before pressing Build.
IMPLICIT_MODES = frozenset({"coil (relaxed)", "junction", "schwarzite",
                            "network", "TMD schwarzite", "TMD junction"})

# Area of one period of each triply periodic minimal surface, in units of
# the cell length squared. Standard values for the trigonometric
# approximations; used only to estimate atom counts.
TPMS_AREA = {"primitive": 2.345, "diamond": 3.838, "gyroid": 3.091}

# Area a single graphitic ring covers: a regular hexagon of side 1.42 Å.
RING_AREA = 1.5 * math.sqrt(3.0) * 1.42**2

# Atoms per ring in a closed honeycomb (Euler: F = 2V - 4).
ATOMS_PER_RING = 2.0

# Fraction of a nanotube network's summed strut area that survives the
# nodes. Summing the struts counts the node region once per strut meeting
# there, and these are what four real builds imply (see `_estimate_atoms`).
NETWORK_OVERLAP = {"cubic": 0.71, "diamond": 0.74}


@dataclass(frozen=True)
class Job:
    """A structure to build: the mode, the builder's arguments, chemistry.

    Attributes
    ----------
    mode
        One of :data:`MODES`.
    params
        Keyword arguments for that mode's builder, already in the
        builder's own units and spelling.
    dopant
        ``None`` or an element symbol substituted after the build. The
        host is always carbon; ``None`` is the default and means a pure
        carbon structure.
    dopant_conc
        Substitution fraction, ignored when ``dopant`` is ``None``.
    codope
        Several heteroatoms at once, as ``"N:0.05,B:0.05"`` -- each
        fraction of the **original** carbon count, so both mean what they
        say. Mutually exclusive with `dopant`: they both substitute
        carbons, and running one after the other would make the second
        one's fraction mean something different again.
    codope_affinity
        Whether the species seek each other out (``"seek"``, the B-N
        domain case), keep apart (``"avoid"``) or ignore each other
        (``"random"``). See :mod:`~nanocarbon_lab.dopants.codoping`.
    dopant_site
        Where the substitutions go: ``"random"`` anywhere, ``"edge"`` on
        under-coordinated atoms, ``"bulk"`` on fully sp2 ones, or a ring
        size -- ``"pentagon"``, ``"heptagon"``, ``"octagon"`` -- on the
        disclinations that carry a curved structure's curvature and its
        reactivity. **Which** ring size is the interesting one follows
        the sign of that curvature: a fullerene or a capped tube is where
        the pentagons are, and a saddle -- a schwarzite, a junction, a
        knee supernetwork -- carries no pentagon at all and does its
        chemistry on the heptagons. For a ring-selected site the fraction
        is of that ring's sites, not of the whole structure; those differ
        by a large factor on a long tube.
    tmd_edit
        Post-build chemistry for a dichalcogenide: ``None``, ``"janus"``,
        ``"alloy"``, ``"vacancies"`` or ``"antisites"``. The carbon
        `dopant` fields do not apply to an MX2 -- substituting a
        heteroatom for a carbon means nothing there -- so the two
        families get separate fields rather than one overloaded pair.
    tmd_edit_element
        Which species the edit introduces: the new chalcogen for a Janus
        layer, or the substituent for an alloy. Ignored by the two defect
        edits.
    tmd_edit_amount
        Fraction for an alloy, count for the two defect edits, side
        (+1 outer / -1 inner) for a Janus layer.
    graft
        ``None``, or the name of a functional group to attach to the
        finished surface. Unlike `dopant`, which *replaces* a carbon,
        this *adds* atoms on top of one -- so it applies to a
        dichalcogenide as readily as to carbon, and is a third axis
        rather than an alternative to either.
    graft_swap
        Element substitutions applied to the group before it is placed,
        as ``"O:S"`` or ``"O:S,H:F"``. This is what makes the group
        library composable: the same hydroxyl definition becomes a
        thiol, a selenol or a tellurol, with the bond lengths rebuilt
        each time.
    graft_coverage
        Fraction of the candidate sites to graft. What is *achieved* may
        be less, and is recorded: a carboxyl does not fit everywhere a
        fluorine does.
    graft_where
        Which sites are candidates: ``"all"``, ``"edge"``, ``"defect"``
        or ``"ring:N"``.
    graft_face
        ``"outer"``, ``"inner"`` or ``"both"``.
    seed
        RNG seed, threaded into the builder, the doping, the MX2
        chemistry and the grafting.
    """

    mode: str
    params: dict[str, Any] = field(default_factory=dict)
    dopant: str | None = None
    dopant_conc: float = 0.0
    dopant_site: str = "random"
    codope: str = ""
    codope_affinity: str = "random"
    tmd_edit: str | None = None
    tmd_edit_element: str = "Se"
    tmd_edit_amount: float = 1.0
    graft: str | None = None
    graft_swap: str = ""
    graft_coverage: float = 0.1
    graft_where: str = "all"
    graft_face: str = "outer"
    seed: int = 0

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(
                f"Unknown mode {self.mode!r}; expected one of {list(MODES)}."
            )
        if self.codope and self.dopant:
            raise ValueError(
                "Pass either `dopant` or `codope`, not both: they both "
                "substitute carbons, so running one after the other would "
                "make the second one's fraction a fraction of what the first "
                "left rather than of the structure. For several elements use "
                f"codope alone, e.g. '{self.dopant}:{self.dopant_conc:g},...'."
            )

    def with_params(self, **changes: Any) -> Job:
        """A copy with some builder arguments replaced."""
        return replace(self, params={**self.params, **changes})


def builder_for(mode: str):
    """The builder callable behind a mode.

    Exposed so that a sweep can check parameter names against the real
    signature before building anything. Imports lazily, like
    :func:`build`, so merely describing a job stays cheap.
    """
    if mode in NANOPARTICLE_MODES:
        # Its own import, and not in the table below: the nanoparticle
        # builder is not under `builders/` (what comes out of it is gold
        # or magnetite, not nanocarbon), and importing the table would
        # pull in every mesh builder to answer a question about a .cif.
        from .nanoparticle.build import build_nanoparticle

        return build_nanoparticle
    from .builders import (
        build_bundle,
        build_capped_cnt,
        build_cnt,
        build_coil,
        build_frame,
        build_fullerene,
        build_geodesic_superstructure,
        build_goldberg,
        build_haeckelite,
        build_haeckelite_tube,
        build_heptanene,
        build_junction,
        build_knee_coil,
        build_knee_junction,
        build_knee_periodic_coil,
        build_knee_schwarzite,
        build_knee_supernetwork,
        build_knee_toroid,
        build_multiwall_cnt,
        build_nano_onion,
        build_nanocoil,
        build_nanocone,
        build_nanoribbon,
        build_nanotube_network,
        build_periodic_coil,
        build_polyhex_toroid,
        build_schwarzite,
        build_toroid,
    )
    from .builders.bamboo import build_bamboo_cnt
    from .builders.beads import build_bead_chain
    from .builders.supernetwork import build_supernetwork
    from .hetero import build_twisted_bilayer, build_vdw_stack
    from .tmd import (
        build_tmd_bulk,
        build_tmd_coil,
        build_tmd_junction,
        build_tmd_layers,
        build_tmd_nanotube,
        build_tmd_ribbon,
        build_tmd_schwarzite,
    )

    builders = {
        "twisted bilayer": build_twisted_bilayer,
        "vdW stack": build_vdw_stack,
        "TMD layers": build_tmd_layers,
        "TMD bulk": build_tmd_bulk,
        "TMD ribbon": build_tmd_ribbon,
        "TMD nanotube": build_tmd_nanotube,
        "TMD coil": build_tmd_coil,
        "TMD schwarzite": build_tmd_schwarzite,
        "TMD junction": build_tmd_junction,
        "nanotube (open)": build_cnt,
        "capped tube": build_capped_cnt,
        "coil (periodic, DFT)": build_periodic_coil,
        "nanoribbon": build_nanoribbon,
        "nanocoil": build_nanocoil,
        "coil (relaxed)": build_coil,
        "fullerene": build_fullerene,
        "haeckelite": build_haeckelite,
        "haeckelite tube": build_haeckelite_tube,
        "heptanene": build_heptanene,
        "nano-onion": build_nano_onion,
        "nanocone": build_nanocone,
        "toroid": build_toroid,
        "toroid (polyhex)": build_polyhex_toroid,
        "toroid (knees)": build_knee_toroid,
        "coil (knees)": build_knee_coil,
        "coil (knees, periodic)": build_knee_periodic_coil,
        "schwarzite (knees)": build_knee_schwarzite,
        "junction (knees)": build_knee_junction,
        "supernetwork (knees)": build_knee_supernetwork,
        "superstructure (Goldberg)": build_goldberg,
        "superstructure (frame)": build_frame,
        "superstructure (geodesic)": build_geodesic_superstructure,
        "junction": build_junction,
        "schwarzite": build_schwarzite,
        "network": build_nanotube_network,
        "supernetwork": build_supernetwork,
        "bead chain": build_bead_chain,
        "bamboo tube": build_bamboo_cnt,
        "multi-wall": build_multiwall_cnt,
        "bundle": build_bundle,
    }
    try:
        return builders[mode]
    except KeyError:
        raise ValueError(f"Unknown mode {mode!r}.") from None


def parameter_names(mode: str) -> tuple[str, ...]:
    """Parameter names a mode's builder accepts, in signature order.

    A sweep checks against this. Without it a mistyped name is accepted
    silently -- the estimate quietly uses the default and the mistake
    surfaces as a TypeError on the first real build, which on a long
    sweep is hours in.
    """
    import inspect

    signature = inspect.signature(builder_for(mode))
    return tuple(name for name, parameter in signature.parameters.items()
                 if parameter.kind is not inspect.Parameter.VAR_KEYWORD)


def build(job: Job):
    """Run a job and return the resulting :class:`ase.Atoms`.

    The builder table lives in :func:`builder_for`, which is also what
    the sweep checks parameter names against -- one table, so a mode
    cannot be buildable and un-sweepable at the same time.
    """
    builder = builder_for(job.mode)

    if job.mode in NANOPARTICLE_MODES:
        # The chemistry is part of the build here rather than a step
        # after it, and that is not a shortcut: the dopant and the graft
        # go on the SHELL, and the shell does not exist until the coating
        # has run. Routing them through `apply_doping` afterwards would
        # substitute heteroatoms into the metal core, which is not doping
        # -- it is a different compound.
        atoms, _, _, _ = builder(
            **job.params, dopant=job.dopant, dopant_conc=job.dopant_conc,
            dopant_site=job.dopant_site,
            codope_spec=parse_codope_spec(job.codope) if job.codope else (),
            codope_affinity=job.codope_affinity, graft=job.graft,
            graft_coverage=job.graft_coverage, graft_where=job.graft_where,
            seed=job.seed,
        )
        return atoms

    if job.mode in HETERO_MODES:
        # Commensurate stacking is exact crystallography, no randomness.
        atoms = builder(**job.params)
    elif job.mode in TMD_MODES:
        # The TMD builders are deterministic -- exact crystallography, no
        # random defect placement -- so they take no seed, and passing one
        # would be a TypeError rather than a no-op. The chemistry that
        # *is* random is applied afterwards, like carbon's doping.
        atoms = builder(**job.params)
        if job.tmd_edit:
            atoms = apply_tmd_chemistry(atoms, job)
    else:
        # Ask the signature rather than assuming. Most carbon builders
        # place defects or roughness and need a seed; an exact-lattice
        # one -- the nanocone's sector cut, the polyhex toroid's bend,
        # heptanene's group-theoretic map -- has no randomness at all and
        # no `seed` parameter, and passing one is a TypeError rather than
        # a no-op. Three modes shipped broken this way: the GUI raised
        # the moment their preset was picked, before anything was drawn.
        extra = {"seed": job.seed} if "seed" in parameter_names(job.mode) else {}
        atoms = builder(**job.params, **extra)
        if job.codope:
            atoms = apply_codoping(atoms, job)
        elif job.dopant and job.dopant_conc > 0:
            atoms = apply_doping(atoms, job)

    # Grafting comes last and applies to every family. A group is added
    # *on top of* a surface rather than substituted into it, so unlike
    # the carbon dopants it is as meaningful on a dichalcogenide or a
    # twisted bilayer as on a nanotube -- and it must see the finished
    # surface, since a vacancy or a Janus face changes where a group can
    # go.
    if job.graft:
        atoms = apply_grafting(atoms, job)
    return atoms


#: Where a substitution may be placed. "pentagon" is the one that needs
#: ring metadata, which every mesh-based builder records and a plain
#: sheet does not.
#: Where a substitution goes. The three ring sizes are one rule, not
#: three: a disclination is where a curved wall's curvature and therefore
#: its reactivity sit, and **which** disclination depends on the sign of
#: that curvature. A fullerene or a capped tube carries pentagons, so
#: "pentagon" is the interesting site there. A saddle carries none at all
#: -- a schwarzite, a junction or a knee-route supernetwork is hexagons
#: plus heptagons and nothing else -- so asking for "pentagon" on one is
#: asking for a site that does not exist, and the heptagons are where the
#: chemistry happens. `dopants.rings` always took the ring size; only
#: this policy layer hardcoded five.
DOPANT_SITES = ("random", "pentagon", "heptagon", "octagon", "edge", "bulk")

#: The ring size each ring-selected site names.
DOPANT_RING_SIZES = {"pentagon": 5, "heptagon": 7, "octagon": 8}


def apply_doping(atoms, job: Job):
    """Substitute ``job.dopant`` into a freshly built structure.

    Split out of :func:`build` so the CLI and the GUI go through one
    placement policy rather than three. A **ring-selected** site counts
    its fraction against that ring size's sites; the others against all
    carbons, or against the eligible pool for edge and bulk.
    """
    from .dopants import dope_directed, dope_random, dope_rings

    site = job.dopant_site
    if site not in DOPANT_SITES:
        raise ValueError(
            f"Unknown dopant_site {site!r}; expected one of {list(DOPANT_SITES)}."
        )
    if site == "random":
        return dope_random(atoms, job.dopant, job.dopant_conc, seed=job.seed)
    if site in DOPANT_RING_SIZES:
        return dope_rings(atoms, job.dopant,
                          ring_size=DOPANT_RING_SIZES[site],
                          concentration=job.dopant_conc, seed=job.seed)
    # Edge and bulk take a count rather than a fraction, so turn the
    # fraction into one against that pool -- against the whole structure
    # it would mean something different for each mode.
    from .dopants.substitutional import _bulk_indices, _edge_indices

    pool = _edge_indices(atoms) if site == "edge" else _bulk_indices(atoms)
    count = max(1, int(round(job.dopant_conc * len(pool))))
    # dope_directed spells them "edges" and "bulk", which do not pluralise
    # the same way -- hence a map rather than an f-string.
    where = {"edge": "edges", "bulk": "bulk"}[site]
    return dope_directed(atoms, job.dopant, where=where,
                         count=count, seed=job.seed)


#: Post-build edits for a dichalcogenide. These are the chemistry an MX2
#: actually undergoes -- there is no such thing as substituting a
#: heteroatom for a "carbon" here -- so they are a separate axis from the
#: carbon dopants rather than more entries in the same list.
TMD_EDITS = ("janus", "alloy", "vacancies", "antisites")


def apply_tmd_chemistry(atoms, job: Job):
    """Apply one post-build edit to a dichalcogenide.

    The counterpart of :func:`apply_doping`, and split out for the same
    reason: the GUI and the CLI must not each carry their own version of
    what "40% alloy" means.

    ``tmd_edit_amount`` is deliberately one field doing three jobs -- a
    fraction for an alloy, a count for the two defect edits, a side for
    a Janus layer. The alternative is four fields of which three are
    always ignored, and the GUI would then have to show or hide them per
    edit anyway.
    """
    from .tmd.modify import alloy, antisites, chalcogen_vacancies, make_janus

    edit = job.tmd_edit
    if edit not in TMD_EDITS:
        raise ValueError(
            f"Unknown tmd_edit {edit!r}; expected one of {list(TMD_EDITS)}."
        )
    if edit == "janus":
        side = 1 if job.tmd_edit_amount >= 0 else -1
        return make_janus(atoms, chalcogen=job.tmd_edit_element, side=side)
    if edit == "alloy":
        # Which sublattice follows from the element: a chalcogen replaces
        # chalcogens and anything else replaces the metal. Asking the user
        # to say so as well would only let the two disagree.
        site = "chalcogen" if job.tmd_edit_element in ("S", "Se", "Te") else "metal"
        return alloy(atoms, job.tmd_edit_element,
                     fraction=job.tmd_edit_amount, seed=job.seed, site=site)
    if edit == "vacancies":
        return chalcogen_vacancies(atoms, n_defects=int(job.tmd_edit_amount),
                                   seed=job.seed)
    return antisites(atoms, n_defects=int(job.tmd_edit_amount), seed=job.seed)


def _divacancy_atoms(params: Mapping[str, object]) -> int:
    """Atoms a job's divacancies remove -- two each, by definition.

    Stone-Wales rotations move atoms without removing any, so only this
    one edit changes the count.
    """
    return 2 * sum(
        int(spec.get("count", 0))
        for spec in (params.get("defects") or [])
        if spec.get("type") == "divacancy"
    )


def _estimate_nanoparticle_atoms(params: Mapping[str, Any]) -> int:
    """Core from the crystal's density, shells from their area."""
    from .nanoparticle.build import estimate_nanoparticle_atoms

    path = params.get("cif")
    if not path:
        return 0
    return estimate_nanoparticle_atoms(
        path,
        shape=str(params.get("shape", "sphere")),
        shape_params=params.get("shape_params") or {},
        hollow=float(params.get("hollow", 0.0) or 0.0),
        shells=int(params.get("shells", 0) or 0),
        gap=float(params.get("gap", 3.35) or 3.35),
        interlayer=float(params.get("interlayer", 3.35) or 3.35),
    )


def estimate_atoms(job: Job) -> int:
    """Predict the atom count without building anything.

    Exact for the seed-polyhedron modes, where the count is a closed form:
    subdividing a seed with ``F`` faces by frequency ``f`` gives ``F*f**2``
    triangles, and the dual puts one atom on each. Approximate for the
    implicit modes, where it is the meshed surface area divided by the
    area one ring covers -- good to a few per cent against the real
    builds (gyroid at 36 Å: 1529 predicted, 1502 built).
    """
    p = job.params
    mode = job.mode

    if mode in NANOPARTICLE_MODES:
        return _estimate_nanoparticle_atoms(p)

    if mode == "coil (periodic, DFT)":
        # One turn of tube, and a tube of radius r and length L carries
        # 2*pi*r*L / 2.62 atoms -- graphene's area per atom, the same
        # relation the swept helix estimate uses and which lands within
        # a few percent of every coil measured.
        coil_radius = float(p.get("coil_radius", 15.0))
        pitch = float(p.get("pitch", 8.0))
        tube_radius = float(p.get("tube_radius", 3.0))
        arc = math.hypot(2.0 * math.pi * coil_radius, pitch)
        return int(2.4 * tube_radius * arc)

    if mode == "nanoribbon":
        # ASE's two edge conventions differ by a factor of two in the
        # repeat unit: a zigzag row is two atoms wide, an armchair row
        # four. Passivation adds one hydrogen per edge site, which is one
        # row's worth per unit of length.
        width = int(p.get("width", 4))
        length = int(p.get("length", 6))
        per_row = 2 if str(p.get("edge", "zigzag")) == "zigzag" else 4
        atoms = per_row * width * length
        if p.get("passivate"):
            atoms += per_row * length
        return atoms - _divacancy_atoms(p)

    if mode == "nanotube (open)":
        # Exact, not an approximation: a tube is an integer number of
        # translational periods, and both the period and the atoms per
        # period are closed forms in (n, m). With
        # d = gcd(2m+n, 2n+m) and q = n^2+nm+m^2, a cell holds 4q/d atoms
        # and is 3*a_CC*sqrt(q)/d long, so the count is one ceiling away.
        n, m = int(p.get("n", 6)), int(p.get("m", 6))
        bond = float(p.get("bond", 1.42))
        q = n * n + n * m + m * m
        divisor = math.gcd(2 * m + n, 2 * n + m)
        per_cell = 4 * q // divisor
        period = 3.0 * bond * math.sqrt(q) / divisor
        cells = max(1, math.ceil(float(p.get("length", 10.0)) / max(period, 1e-9)))
        return int(per_cell * cells) - _divacancy_atoms(p)

    if mode == "nanocoil":
        # The tube's own closed form, run over the helix's arc length:
        # a cell of 4q/d atoms every 3*a_CC*sqrt(q)/d Å, and the helix is
        # turns * sqrt((2*pi*R)^2 + P^2) long.
        n, m = int(p.get("n", 6)), int(p.get("m", 6))
        bond = float(p.get("bond", 1.42))
        q = n * n + n * m + m * m
        divisor = math.gcd(2 * m + n, 2 * n + m)
        arc = float(p.get("n_turns", 1.0)) * math.hypot(
            2.0 * math.pi * float(p.get("coil_radius", 25.0)),
            float(p.get("pitch", 12.0)))
        period = 3.0 * bond * math.sqrt(q) / divisor
        return int(4 * q // divisor * math.ceil(arc / period))

    if mode == "capped tube":
        # Seed capsule has 10*n_rings faces; subdivision multiplies by f^2.
        straight = int(10 * int(p.get("n_body_rings", 8))
                       * int(p.get("freq", 3)) ** 2)
        shape = str(p.get("shape", "straight"))
        if shape == "straight":
            return straight
        # Swept along a centreline the tube is as long as the path, and
        # the seed-capsule count knows nothing about that: it returned
        # 320 atoms for a three-turn helix that builds 8120, so the
        # window called a six-minute build "near-instant". A tube of
        # radius r and length L carries 2*pi*r*L / 2.62 atoms, graphene's
        # area per atom, which lands within 2% on the helices measured.
        from .builders import centerline as cl
        from .builders import fullerene_mesh as fm

        radius = float(fm.radius_for_freq(int(p.get("freq", 3)),
                                          float(p.get("bond", 1.42))))
        if shape == "helix" and p.get("helix_radius"):
            arc = cl.helix_arc_length(
                float(p["helix_radius"]), float(p.get("helix_pitch", 25.0)),
                float(p.get("helix_turns", 1.0)),
                taper=float(p.get("helix_taper", 1.0)))
        else:
            # Arc/S-curve/random stay close to the straight length; the
            # waviness only wrinkles a path it does not lengthen much.
            return straight
        return max(straight, int(2.4 * radius * arc))

    if mode == "fullerene":
        base = 60 if p.get("family", "C60") == "C60" else 20
        return int(base * int(p.get("freq", 1)) ** 2)

    if mode == "nano-onion":
        base = 60 if p.get("family", "C60") == "C60" else 20
        inner = int(p.get("inner_freq", 1))
        step = int(p.get("freq_step", 1))
        shells = int(p.get("n_shells", 3))
        return int(sum(base * (inner + k * step) ** 2 for k in range(shells)))

    if mode == "multi-wall":
        rings = int(p.get("n_body_rings", 10))
        inner = int(p.get("inner_freq", 3))
        step = int(p.get("freq_step", 2))
        shells = int(p.get("n_shells", 2))
        return int(sum(10 * rings * (inner + k * step) ** 2 for k in range(shells)))

    if mode == "bundle":
        across = int(p.get("n_rings_across", 1))
        n_tubes = 3 * across * across + 3 * across + 1
        per_tube = 10 * int(p.get("n_body_rings", 10)) * int(p.get("freq", 3)) ** 2
        return int(n_tubes * per_tube)

    if mode == "haeckelite":
        # Exact, not an estimate: a Stone-Wales rotation moves bonds, never
        # atoms, so every pattern gives graphene's own count.
        return 4 * int(p.get("nx", 4)) * int(p.get("ny", 4))

    if mode == "haeckelite tube":
        # Exact for the same reason the flat sheet is: rolling moves no
        # atoms either, so the tube holds graphene's own count.
        return 4 * int(p.get("nx", 8)) * int(p.get("ny", 4))

    if mode == "toroid":
        # Surface of a torus over graphene's area per atom: the same
        # relation every meshed builder here uses.
        major = float(p.get("major_radius", 20.0))
        minor = float(p.get("minor_radius", 5.0))
        return int(4.0 * math.pi ** 2 * major * minor / RING_AREA
                   * ATOMS_PER_RING)

    if mode == "nanocone":
        # A disc of graphene at 2.62 A^2 per atom, less the wedge.
        radius = float(p.get("radius", 22.0))
        pentagons = int(p.get("n_pentagons", 1))
        area = math.pi * radius ** 2 * (1.0 - pentagons / 6.0)
        return int(area / 2.62)

    if mode == "toroid (polyhex)":
        # Exact: an (n,m) tube has 4*(n^2+nm+m^2)/gcd... atoms per period
        # in general, but the builder knows, so ask it rather than
        # re-deriving. Cheap -- one unit cell, no relaxation.
        from .builders.cnt import build_cnt

        unit = build_cnt(n=int(p.get("n", 5)), m=int(p.get("m", 5)),
                         length=1.0)
        return len(unit) * int(p.get("periods", 110))

    if mode in ("toroid (knees)", "coil (knees)",
                "schwarzite (knees)", "junction (knees)",
                "supernetwork (knees)", "coil (knees, periodic)"):
        # Exact, and cheap to ask for: the mesh is combinatorial, so build
        # it without relaxing and count the triangles -- one atom each.
        from .builders.knee import (
            build_knee_coil,
            build_knee_junction,
            build_knee_periodic_coil,
            build_knee_schwarzite,
            build_knee_supernetwork,
            build_knee_toroid,
        )

        maker = {"toroid (knees)": build_knee_toroid,
                 "coil (knees)": build_knee_coil,
                 "coil (knees, periodic)": build_knee_periodic_coil,
                 "schwarzite (knees)": build_knee_schwarzite,
                 "junction (knees)": build_knee_junction,
                 "supernetwork (knees)": build_knee_supernetwork}[mode]
        keep = set(parameter_names(mode))
        arguments = {k: v for k, v in p.items() if k in keep}
        arguments["relax"] = False
        # The interpenetrated copy is counted, not built: its gap is only
        # meaningful after relaxation.
        doubled = 2 if arguments.pop("double", False) else 1
        return doubled * len(maker(**arguments))

    if mode == "superstructure (geodesic)":
        from .builders.geodesic import geodesic_atom_count

        doubled = 2 if p.get("double") else 1
        return doubled * geodesic_atom_count(
            str(p.get("graph", "super-icosahedron")),
            int(p.get("m", 2)), int(p.get("freq", 2)),
            int(p.get("rows", 1)), int(p.get("n", 0)),
            int(p.get("window_radius", 1)), p.get("tolerance_deg"))

    if mode == "superstructure (frame)":
        from .builders.frame import frame_atom_count

        return frame_atom_count(str(p.get("kind", "cube cage")),
                                int(p.get("m", 2)), int(p.get("rows", 2)),
                                bool(p.get("class_two", False)))

    if mode == "superstructure (Goldberg)":
        # Exact and free: coarse faces per cell times T.
        from .builders.goldberg import goldberg_atom_count

        return goldberg_atom_count(str(p.get("kind", "primitive")),
                                   int(p.get("m", 3)), int(p.get("n", 0)))

    if mode == "heptanene":
        # Exact: the Klein quartic has 56 vertices and there is nothing
        # to estimate. The next member up is 84.
        return 56

    if mode == "bamboo tube":
        # Exact on both counts: the tube is a rolled lattice and each
        # cup a sector cut, so nothing is meshed and nothing estimated.
        # Atoms per unit area of graphene times the two areas.
        compartments = int(p.get("n_compartments", 3))
        length = float(p.get("compartment_length", 20.0)) * compartments
        index_n = int(p.get("n", 16))
        index_m = int(p.get("m", 16))
        radius = (2.46 * math.sqrt(index_n ** 2 + index_n * index_m
                                   + index_m ** 2) / (2.0 * math.pi))
        wall = 2.0 * math.pi * radius * length
        rim = max(0.0, radius - float(p.get("cup_clearance", 3.4)))
        # A cone of rim r and the clean apex has slant r / (5/6), and
        # lateral area pi * r * slant.
        cup = math.pi * rim * (rim / (1.0 - 1.0 / 6.0))
        return int(ATOMS_PER_RING * (wall + compartments * cup) / RING_AREA)

    if mode == "bead chain":
        # Spheres plus necks, with the same overlap correction the
        # supernetwork uses and for the same reason: a neck buries part
        # of the bead it joins, so summing the two areas counts the
        # join twice. Coordination here is 2 along a chain, so the
        # correction is mild.
        from .builders.beads import bead_graph

        bead_r = float(p.get("bead_radius", 7.0))
        neck_r = float(p.get("neck_radius", 3.0))
        spacing = p.get("spacing") or 1.7 * bead_r
        vertices, edges = bead_graph(
            str(p.get("layout", "chain")), int(p.get("count", 3)),
            float(spacing), arms=int(p.get("arms", 4)))
        area = len(vertices) * 4.0 * math.pi * bead_r ** 2
        for first, second in edges:
            step = vertices[second] - vertices[first]
            length = float(sum(value * value for value in step) ** 0.5)
            area += 2.0 * math.pi * neck_r * length
        return int(ATOMS_PER_RING * 0.85 * area / RING_AREA)

    if mode == "supernetwork":
        # Struts as cylinders, with the same measured overlap correction
        # the `network` mode uses -- tubes bury each other at a node, so
        # summing strut areas counts the node once per strut meeting
        # there. The graph knows its own struts, so unlike `network`
        # nothing here is keyed on a hardcoded net.
        from .builders.supernetwork import named_graph

        radius = float(p.get("tube_radius", 5.0))
        scale = float(p.get("scale", 40.0))
        graph = p.get("graph", "super-graphene")
        if isinstance(graph, str):
            graph = named_graph(graph, scale)
        length = float(graph.strut_lengths(scale).sum())
        area = 2 * math.pi * radius * length
        # Coordination 3 buries least, 12 most; the same linear form as
        # `network`, read off the graph instead of a table.
        overlap = max(0.45, 1.0 - 0.05 * graph.coordination)
        return int(ATOMS_PER_RING * overlap * area / RING_AREA)

    if mode == "schwarzite":
        cell = float(p.get("cell", 36.0))
        area = TPMS_AREA.get(p.get("kind", "primitive"), 2.345) * cell**2
        return int(ATOMS_PER_RING * area / RING_AREA)

    if mode == "network":
        # Struts as cylinders. The nodes are where the estimate loses
        # accuracy -- tubes bury each other there, so summing the struts
        # counts the node region once per strut meeting at it -- and the
        # correction is the same linear one the MX2 junction uses, keyed
        # on the node coordination rather than an arm count.
        from .builders.network import STRUT_FRACTION

        kind = p.get("kind", "cubic")
        radius = float(p.get("tube_radius", 6.0))
        cell = float(p.get("cell", 40.0))
        n_struts = 3 if kind == "cubic" else 16
        strut = STRUT_FRACTION.get(kind, 1.0) * cell
        area = n_struts * 2 * math.pi * radius * strut
        # A measured constant per net, not the junction's linear law in
        # the node count: that law predicted the diamond net to 1% and
        # the cubic one 27% low, because at coordination 6 it hits its
        # own floor. Implied overlap from four real builds -- cubic 0.686
        # / 0.724 / 0.716 and diamond 0.739 -- so the honest summary is
        # one number each, near 0.7, not a fitted trend through two points.
        overlap = NETWORK_OVERLAP.get(kind, 0.72)
        return int(ATOMS_PER_RING * area * overlap / RING_AREA)

    if mode == "junction":
        radius = float(p.get("tube_radius", 6.0))
        arm = float(p.get("arm_length", 22.0))
        n_arms = {"L": 2, "T": 3, "Y": 3, "X": 4, "cross3d": 6}.get(p.get("kind", "Y"), 3)
        # Arms as cylinders plus one hemispherical tip each; the shared
        # neck is ignored, which is why this reads slightly high.
        area = n_arms * (2 * math.pi * radius * arm + 2 * math.pi * radius**2)
        return int(ATOMS_PER_RING * area / RING_AREA)

    if mode in TMD_MODES:
        return _estimate_tmd_atoms(mode, p)

    if mode in HETERO_MODES:
        return _estimate_hetero_atoms(mode, p)

    if mode == "coil (relaxed)":
        radius = float(p.get("tube_radius", 6.0))
        coil_radius = float(p.get("coil_radius", 40.0))
        pitch = float(p.get("pitch", 25.0))
        turns = float(p.get("turns", 2.0))
        taper = float(p.get("taper", 1.0))
        mean_radius = coil_radius * (1.0 + taper) / 2.0
        arc = turns * math.hypot(2 * math.pi * mean_radius, pitch)
        area = 2 * math.pi * radius * arc + 4 * math.pi * radius**2
        return int(ATOMS_PER_RING * area / RING_AREA)

    return 0


def _estimate_hetero_atoms(mode: str, p: dict) -> int:
    """Atom counts for a stack -- exact, from the commensurate cell.

    A twist is not a free parameter: the cell holds ``m^2 + mn + n^2``
    primitive cells per layer, and that jumps from 7 at 21.8 deg to 2791
    at the magic angle, so the count is worth knowing before building.
    """
    from .hetero.moire import get_layer, nearest_commensurate

    if mode == "twisted bilayer":
        bottom = get_layer(p.get("layer", "graphene"))
        top = get_layer(p.get("top_layer") or p.get("layer", "graphene"))
        *_, cells = nearest_commensurate(float(p.get("target_angle", 5.0)),
                                         int(p.get("max_index", 40)))
        return cells * (bottom.n_sites + top.n_sites)

    names = p.get("layers", ["graphene", "graphene"])
    sites = sum(get_layer(name).n_sites for name in names)
    return sites * int(p.get("nx", 1)) * int(p.get("ny", 1))


def _estimate_tmd_atoms(mode: str, p: dict) -> int:
    """Atom counts for the dichalcogenides -- exact, all of them.

    Every TMD structure here is placed on ideal lattice sites, so the
    count is combinatorics rather than a surface-area guess: three atoms
    per formula unit, times the cells.
    """
    if mode == "TMD layers":
        return 3 * int(p.get("n_layers", 1)) * int(p.get("nx", 1)) * int(
            p.get("ny", 1)) * (2 if p.get("phase") == "1T'" else 1)
    if mode == "TMD bulk":
        repeat = {"2H": 2, "3R": 3, "AA": 1}.get(p.get("stacking", "2H"), 2)
        return 3 * repeat * int(p.get("nx", 1)) * int(p.get("ny", 1))
    if mode == "TMD ribbon":
        # `width` rows of one formula unit each, times the length repeats.
        return 3 * int(p.get("width", 6)) * int(p.get("length", 1))
    if mode == "TMD junction":
        # Same surface-area argument as the schwarzite, on a junction's
        # arms and central sphere instead of a periodic minimal surface.
        from .tmd.materials import get_material

        a = get_material(p.get("material", "MoS2")).a
        radius = float(p.get("tube_radius", 12.0))
        arm = float(p.get("arm_length", 26.0))
        n_arms = {"L": 2, "T": 3, "Y": 3, "X": 4}.get(p.get("kind", "Y"), 3)
        area = n_arms * (2 * math.pi * radius * arm
                         + 2 * math.pi * radius**2)
        # Arms bury each other where they meet, and summing them counts
        # the junction body once per arm. The shortfall grows with the
        # arm count -- measured 0.96 for an L, 0.85 for a Y, 0.73 for an
        # X -- so correct for it linearly rather than pretending the
        # arms are disjoint.
        overlap = min(1.0, max(0.5, 1.19 - 0.115 * n_arms))
        triangles = area * overlap / (math.sqrt(3.0) / 4.0 * a * a)
        crowding = 1.22 if p.get("parity", "split") == "split" else 1.0
        return int(round(1.5 * triangles * crowding))
    if mode == "TMD schwarzite":
        # Meshed, not enumerated: surface area over the area one
        # equilateral triangle of side `a` covers, then 1.5 atoms per
        # triangle (one metal or two chalcogens, half the sites each).
        from .tmd.materials import get_material

        a = get_material(p.get("material", "MoS2")).a
        cell = float(p.get("cell", 36.0))
        area = TPMS_AREA.get(p.get("kind", "primitive"), 2.345) * cell**2
        triangles = area / (math.sqrt(3.0) / 4.0 * a * a)
        # Splitting adds a vertex per repair step. How many depends on how
        # many odd vertices the remesh happened to leave, so this is the
        # one genuinely approximate factor here: measured 1.22 on Schwarz P.
        crowding = 1.22 if p.get("parity") == "split" else 1.0
        return int(round(1.5 * triangles * crowding))

    if mode in ("TMD nanotube", "TMD coil"):
        n, m = int(p.get("n", 20)), int(p.get("m", 0))
        divisor = math.gcd(2 * n + m, 2 * m + n)
        # Lattice points in one translational cell of an (n, m) tube.
        cells = 2 * (n * n + n * m + m * m) // divisor
        per_period = 3 * cells
        if mode == "TMD nanotube":
            return per_period * int(p.get("length", 1))
        return per_period * _coil_periods(p)
    return 0


def _coil_periods(p: dict) -> int:
    """How many tube periods a coil's helix arc length calls for.

    Mirrors the builder, which tiles one period along the axis: the
    count is what makes a coil expensive, and it grows with the coil
    radius rather than with anything the user thinks of as "size".
    """
    from .tmd.materials import get_material

    material = get_material(p.get("material", "MoS2"))
    n, m = int(p.get("n", 30)), int(p.get("m", 0))
    divisor = math.gcd(2 * n + m, 2 * m + n)
    # |axial vector| for the (n, m) cell, in the 60-degree basis.
    ca = ((2 * m + n) // divisor)
    cb = ((2 * n + m) // divisor)
    period = material.a * math.sqrt(ca * ca - ca * cb + cb * cb)
    radius = float(p.get("coil_radius", 220.0))
    pitch = float(p.get("pitch", 90.0))
    turns = float(p.get("turns", 0.5))
    arc = math.hypot(2.0 * math.pi * radius * turns, pitch * turns)
    return max(1, int(round(arc / period))) if period > 0 else 1


def estimate_cost(job: Job) -> tuple[str, str]:
    """``(severity, human text)`` for how long a job will take.

    Severity is ``"fast"``, ``"slow"`` or ``"very slow"``, meant for
    colouring a label. The split is not about atom count alone: the
    implicit modes mesh and remesh a surface before they relax it, so a
    2000-atom coil takes minutes where a 2000-atom cage takes under a
    second.
    """
    n = estimate_atoms(job)
    if job.mode in NANOPARTICLE_MODES:
        shells = int(job.params.get("shells", 0) or 0)
        if not shells:
            # Selecting atoms out of a block. No meshing, no relaxation,
            # and no builder in this framework is faster -- the cost is
            # the block, which is why the carver guards its size rather
            # than the particle's.
            return ("slow" if n > 50000 else "fast",
                    f"~{n} atoms, selected from the lattice — no meshing "
                    "and no relaxation")
        # Each shell is a full mesh-and-relax, and the shells get bigger
        # outward, so the cost is super-linear in the shell count.
        return ("very slow" if n > 4000 or shells > 2 else "slow",
                f"~{n} atoms, {shells} shell(s) meshed and relaxed — "
                "about ten seconds a shell at this size, and each shell "
                "outward is bigger than the last")
    if job.mode in HETERO_MODES:
        # Exact lattice placement, so only the drawing costs anything --
        # but a small twist angle makes a very large cell, and that is
        # the surprise worth warning about.
        return ("very slow" if n > 30000 else "slow" if n > 8000 else "fast",
                f"~{n} atoms — a smaller twist angle means a bigger cell")
    if job.mode in ("TMD schwarzite", "TMD junction"):
        # The one TMD mode that meshes and relaxes -- twice, in fact (the
        # site net, then the atoms) -- so it is costed like the carbon
        # implicit modes rather than like its own family.
        return ("very slow" if n > 2500 else "slow",
                f"~{n} atoms, meshed and relaxed — a minute or more")
    if job.mode == "TMD coil":
        # Still no meshing or relaxation, but a coil is not "one cell":
        # its length is the helix arc, so the atom count follows the coil
        # radius rather than anything that reads as a size, and it is the
        # one TMD mode that can reach six figures by accident.
        return ("very slow" if n > 60000 else "slow" if n > 20000 else "fast",
                f"~{n} atoms — a swept tube, so the count grows with the "
                "coil radius")
    if job.mode in TMD_MODES:
        # Exact lattice placement, no meshing and no relaxation, so these
        # are instant regardless of size; only the drawing is a cost.
        return ("slow" if n > 20000 else "fast",
                f"~{n} atoms, placed directly on lattice sites")
    if job.mode == "coil (periodic, DFT)":
        # Meshed and relaxed like the implicit modes, but only ever one
        # turn, so it stays in seconds where a multi-turn coil is minutes.
        return ("slow" if n > 1500 else "fast",
                f"~{n} atoms, one periodic turn — meshed and relaxed")

    if job.mode in IMPLICIT_MODES:
        if n < 900:
            return "slow", f"~{n} atoms, tens of seconds"
        if n < 2500:
            return "slow", f"~{n} atoms, a minute or two"
        return "very slow", f"~{n} atoms, several minutes — consider smaller"
    # A capped tube swept along a curve is not the same job as a straight
    # one of the same size: the sweep resamples the path and relaxes the
    # wall against it. Eight thousand atoms straight is seconds; the same
    # eight thousand wound into three turns measured five and a half
    # minutes, and this said "near-instant" because it only looked at n.
    if job.mode == "capped tube" and str(job.params.get("shape",
                                                        "straight")) != "straight":
        if n > 6000:
            return "very slow", f"~{n} atoms swept along a path, several minutes"
        if n > 2000:
            return "slow", f"~{n} atoms swept along a path, a minute or two"
        return "slow", f"~{n} atoms swept along a path, tens of seconds"
    if n > 20000:
        return "very slow", f"~{n} atoms, slow to relax and to draw"
    if n > 4000:
        return "slow", f"~{n} atoms, a few seconds"
    return "fast", f"~{n} atoms, near-instant"


# Mode -> (sub-command, {builder argument: command-line flag}). Arguments
# not listed have no flag and are dropped from the generated command.
_CLI_MAP: dict[str, tuple[str, dict[str, str]]] = {
    "nanoribbon": ("ribbon", {
        "width": "--width", "length": "--length", "edge": "--edge",
        "bond": "--bond", "vacuum": "--vacuum", "passivate": "--passivate",
        "defects": "--defect", "roughness": "--roughness",
        "shape": "--shape", "shape_turns": "--shape-turns",
        "waviness": "--waviness", "bend_plane": "--bend-plane",
        "max_strain": "--max-strain",
    }),
    "nanocoil": ("nanocoil", {
        "n": "--n", "m": "--m", "coil_radius": "--coil-radius",
        "pitch": "--pitch", "n_turns": "--turns", "bond": "--bond",
        "vacuum": "--vacuum",
    }),
    "nanotube (open)": ("cnt", {
        "n": "--n", "m": "--m", "length": "--length", "bond": "--bond",
        "vacuum": "--vacuum", "defects": "--defect",
        "roughness": "--roughness",
    }),
    "coil (periodic, DFT)": ("coil-periodic", {
        "coil_radius": "--coil-radius", "pitch": "--pitch",
        # Seen down its axis a real single-wall coil is a POLYGON, not a
        # circle (Liu et al.), and this is what builds one. It was in the
        # window and missing from here, so the copy-as-command-line
        # button handed back a command that quietly built a SMOOTH helix
        # -- a different structure with a different ring census.
        "sides": "--sides",
        "tube_radius": "--tube-radius", "bond": "--bond",
        "handedness": "--handedness", "vacuum": "--vacuum",
        "resolution": "--resolution",
        "remesh_iterations": "--remesh-iterations",
    }),
    "capped tube": ("cnt-cap", {
        "n_body_rings": "--rings", "freq": "--freq", "bond": "--bond",
        "bend_angle": "--bend-angle", "shape": "--shape",
        "waviness": "--waviness", "max_strain": "--max-strain",
        "shape_points": "--shape-points", "helix_turns": "--helix-turns",
        "helix_radius": "--helix-radius", "helix_pitch": "--helix-pitch",
        "helix_taper": "--helix-taper", "roughness": "--roughness",
        "defects": "--defect",
    }),
    "coil (relaxed)": ("coil", {
        "coil_radius": "--coil-radius", "pitch": "--pitch", "turns": "--turns",
        "tube_radius": "--tube-radius", "taper": "--taper", "bond": "--bond",
        "anneal_sweeps": "--anneal-sweeps", "roughness": "--roughness",
    }),
    "fullerene": ("fullerene", {
        "freq": "--freq", "family": "--family", "bond": "--bond",
        "roughness": "--roughness",
    }),
    "nano-onion": ("onion", {
        "n_shells": "--shells", "inner_freq": "--inner-freq",
        "freq_step": "--freq-step", "family": "--family", "bond": "--bond",
        "roughness": "--roughness",
    }),
    "junction": ("junction", {
        "kind": "--kind", "tube_radius": "--tube-radius",
        "arm_length": "--arm-length", "blend": "--blend", "bond": "--bond",
        "anneal_sweeps": "--anneal-sweeps", "roughness": "--roughness",
    }),
    "network": ("network", {
        "kind": "--kind", "cell": "--cell", "tube_radius": "--tube-radius",
        "blend": "--blend",
    }),
    "haeckelite": ("haeckelite", {
        "nx": "--nx", "ny": "--ny", "pattern": "--pattern",
        "period": "--period", "density": "--density", "bond": "--bond",
        "vacuum": "--vacuum",
    }),
    "haeckelite tube": ("haeckelite-tube", {
        "nx": "--nx", "ny": "--ny", "pattern": "--pattern",
        "roll": "--roll", "period": "--period", "density": "--density",
        "bond": "--bond", "vacuum": "--vacuum",
    }),
    "toroid": ("toroid", {
        "major_radius": "--major-radius", "minor_radius": "--minor-radius",
        "bond": "--bond", "vacuum": "--vacuum",
    }),
    "nanocone": ("nanocone", {
        "n_pentagons": "--pentagons", "radius": "--radius",
        "bond": "--bond", "vacuum": "--vacuum", "strict": "--no-strict",
    }),
    "toroid (polyhex)": ("toroid-polyhex", {
        "n": "--n", "m": "--m", "periods": "--periods", "bond": "--bond",
        "vacuum": "--vacuum",
    }),
    "toroid (knees)": ("toroid-knees", {
        "knees": "--knees", "circumference": "--circumference",
        "arm_rows": "--arm-rows", "knee": "--knee", "bond": "--bond",
        "vacuum": "--vacuum",
    }),
    "coil (knees)": ("coil-knees", {
        "coil_radius": "--coil-radius", "pitch": "--pitch",
        "sides_per_turn": "--sides", "turns": "--turns",
        "circumference": "--circumference", "knee": "--knee",
        "arm": "--arm",
        "bond": "--bond", "vacuum": "--vacuum",
    }),
    "coil (knees, periodic)": ("coil-knees-periodic", {
        "coil_radius": "--coil-radius", "pitch": "--pitch",
        "sides_per_turn": "--sides",
        "circumference": "--circumference", "knee": "--knee",
        "arm": "--arm",
        "bond": "--bond", "vacuum": "--vacuum",
    }),
    "schwarzite (knees)": ("schwarzite-knees", {
        "kind": "--kind",
        "circumference": "--circumference", "arm_rows": "--arm-rows",
        "bond": "--bond", "double": "--double",
    }),
    "junction (knees)": ("junction-knees", {
        "kind": "--kind", "circumference": "--circumference",
        "arm_rows": "--arm-rows", "bond": "--bond",
        "vacuum": "--vacuum",
    }),
    "supernetwork (knees)": ("supernetwork-knees", {
        "net": "--net", "circumference": "--circumference",
        "arm_rows": "--arm-rows", "bond": "--bond",
        "vacuum": "--vacuum",
    }),
    "superstructure (geodesic)": ("geodesic", {
        "graph": "--graph", "m": "--m", "n": "--n", "freq": "--freq",
        "rows": "--rows", "window_radius": "--window-radius",
        "tolerance_deg": "--tolerance", "seed": "--frame-seed",
        "mirror": "--mirror", "double": "--double", "bond": "--bond",
        "vacuum": "--vacuum",
    }),
    "superstructure (frame)": ("frame", {
        "kind": "--kind", "m": "--m", "rows": "--rows",
        "class_two": "--class-two", "bond": "--bond", "vacuum": "--vacuum",
    }),
    "superstructure (Goldberg)": ("goldberg", {
        "kind": "--kind", "m": "--m", "n": "--n", "bond": "--bond",
        "vacuum": "--vacuum",
    }),
    "heptanene": ("heptanene", {
        "bond": "--bond", "strict": "--no-strict",
    }),
    "bamboo tube": ("bamboo", {
        "n": "--n", "m": "--m",
        "n_compartments": "--compartments",
        "compartment_length": "--compartment-length",
        "cup_pentagons": "--cup-pentagons",
        "orientation": "--orientation",
        "cup_clearance": "--cup-clearance", "bond": "--bond",
    }),
    "bead chain": ("beads", {
        "layout": "--layout", "count": "--count",
        "bead_radius": "--bead-radius", "neck_radius": "--neck-radius",
        "spacing": "--spacing", "arms": "--arms", "blend": "--blend",
        "zigzag_angle": "--zigzag-angle", "zigzag_leg": "--zigzag-leg",
        "bond": "--bond", "roughness": "--roughness",
    }),
    "supernetwork": ("supernetwork", {
        "graph": "--graph", "scale": "--scale",
        "tube_radius": "--tube-radius", "blend": "--blend", "bond": "--bond",
        "goldberg": "--goldberg",
    }),
    "schwarzite": ("schwarzite", {
        "kind": "--kind", "cell": "--cell", "thickness": "--thickness",
        "bond": "--bond", "anneal_sweeps": "--anneal-sweeps",
        "roughness": "--roughness", "goldberg": "--goldberg",
    }),
    "multi-wall": ("mwcnt", {
        "n_shells": "--shells", "inner_freq": "--inner-freq",
        "freq_step": "--freq-step", "n_body_rings": "--rings",
        "bond": "--bond", "roughness": "--roughness",
    }),
    "TMD layers": ("tmd", {
        "material": "--material", "n_layers": "--layers", "phase": "--phase",
        "stacking": "--stacking", "nx": "--nx", "ny": "--ny",
        "vacuum": "--vacuum",
    }),
    "TMD bulk": ("tmd-bulk", {
        "material": "--material", "phase": "--phase", "stacking": "--stacking",
        "nx": "--nx", "ny": "--ny",
    }),
    "TMD ribbon": ("tmd-ribbon", {
        "material": "--material", "width": "--width", "length": "--length",
        "edge": "--edge", "termination": "--termination", "phase": "--phase",
    }),
    "TMD nanotube": ("tmd-tube", {
        "material": "--material", "n": "--n", "m": "--m",
        "length": "--length", "phase": "--phase",
    }),
    "twisted bilayer": ("twist", {
        "layer": "--layer", "top_layer": "--top-layer",
        "target_angle": "--angle", "max_index": "--max-index",
        "gap": "--gap",
    }),
    "vdW stack": ("stack", {
        "layers": "--layers", "gap": "--gap", "nx": "--nx", "ny": "--ny",
    }),
    "TMD junction": ("tmd-junction", {
        "material": "--material", "kind": "--kind",
        "tube_radius": "--tube-radius", "arm_length": "--arm-length",
        "blend": "--blend", "parity": "--parity", "phase": "--phase",
    }),
    "TMD schwarzite": ("tmd-schwarzite", {
        "material": "--material", "kind": "--kind", "cell": "--cell",
        "parity": "--parity", "phase": "--phase",
    }),
    "TMD coil": ("tmd-coil", {
        "material": "--material", "n": "--n", "m": "--m",
        "coil_radius": "--coil-radius", "pitch": "--pitch",
        "turns": "--turns", "phase": "--phase",
        "handedness": "--handedness",
    }),
    "bundle": ("bundle", {
        "n_rings_across": "--shells", "freq": "--freq",
        "n_body_rings": "--rings", "gap": "--gap", "bond": "--bond",
        "roughness": "--roughness",
    }),
}


def _tmd_edit_flags(job: Job) -> list[str]:
    """The command-line form of one dichalcogenide edit.

    Each edit gets its own flag rather than a generic
    ``--tmd-edit NAME --amount N`` pair, because the amount means a
    different thing for each and a shared flag would have to be
    documented four ways.
    """
    edit = job.tmd_edit
    if edit == "janus":
        flags = ["--janus", job.tmd_edit_element]
        if job.tmd_edit_amount < 0:
            flags += ["--janus-side", "inner"]
        return flags
    if edit == "alloy":
        return ["--alloy", job.tmd_edit_element,
                "--alloy-fraction", f"{job.tmd_edit_amount:g}",
                "--seed", str(job.seed)]
    if edit == "vacancies":
        return ["--chalcogen-vacancies", str(int(job.tmd_edit_amount)),
                "--seed", str(job.seed)]
    return ["--antisites", str(int(job.tmd_edit_amount)),
            "--seed", str(job.seed)]


def parse_codope_spec(text: str) -> list[tuple[str, float]]:
    """Parse ``"N:0.05,B:0.05"`` into ``[("N", 0.05), ("B", 0.05)]``.

    One spelling for the GUI, the CLI and a sweep, as `parse_swaps` is for
    the group substitutions. The fraction is of the original carbon count,
    which is the whole point of co-doping in one pass rather than twice.
    """
    spec: list[tuple[str, float]] = []
    for piece in (part.strip() for part in text.split(",")):
        if not piece:
            continue
        if piece.count(":") != 1:
            raise ValueError(
                f"Cannot read the co-doping term {piece!r}. Write it as "
                "'element:fraction', for example 'N:0.05', and separate "
                "several with commas: 'N:0.05,B:0.05'."
            )
        element, _, value = piece.partition(":")
        try:
            fraction = float(value)
        except ValueError:
            raise ValueError(
                f"The fraction in {piece!r} is not a number. Write it as a "
                "decimal fraction of the carbon atoms, so 'N:0.05' for 5%."
            ) from None
        spec.append((element.strip(), fraction))
    return spec


def apply_codoping(atoms, job: Job):
    """Place every species of ``job.codope`` in one pass.

    Split out of :func:`build` for the same reason as
    :func:`apply_doping`: the GUI, the CLI and a sweep share one placement
    policy rather than growing three.
    """
    from .dopants.codoping import codope as _codope

    return _codope(atoms, parse_codope_spec(job.codope),
                   affinity=job.codope_affinity, seed=job.seed)


def parse_swaps(text: str) -> dict[str, str]:
    """Parse ``"O:S"`` or ``"O:S,H:F"`` into a substitution mapping.

    One spelling for the GUI, the CLI and a sweep, so a swap that works
    in one works in all three.

    Raises
    ------
    ValueError
        On anything that is not ``from:to``, naming what was given --
        a silently ignored swap would return the unsubstituted group and
        look like the substitution simply had no effect.
    """
    swaps: dict[str, str] = {}
    for piece in (part.strip() for part in text.split(",")):
        if not piece:
            continue
        if piece.count(":") != 1:
            raise ValueError(
                f"Cannot read the element swap {piece!r}. Write it as "
                "'from:to', for example 'O:S' to turn a hydroxyl into a "
                "thiol, and separate several with commas."
            )
        source, target = (half.strip() for half in piece.split(":"))
        if not source or not target:
            raise ValueError(
                f"Cannot read the element swap {piece!r}: both sides must "
                "name an element, as in 'O:S'."
            )
        swaps[source] = target
    return swaps


def apply_grafting(atoms, job: Job):
    """Attach ``job.graft`` to a finished structure.

    The counterpart of :func:`apply_doping` and :func:`apply_tmd_chemistry`,
    and split out for the same reason: one placement policy, shared by
    the GUI and the CLI, rather than one each.
    """
    from .functionalize import functionalize, get_group, substitute

    group = get_group(job.graft)
    if job.graft_swap:
        group = substitute(group, parse_swaps(job.graft_swap))
    return functionalize(atoms, group,
                         coverage=job.graft_coverage,
                         where=job.graft_where,
                         face=job.graft_face,
                         seed=job.seed)


def _graft_flags(job: Job) -> list[str]:
    """CLI flags reproducing this job's grafting."""
    parts = ["--graft", job.graft,
             "--graft-coverage", f"{job.graft_coverage:g}"]
    if job.graft_swap:
        parts += ["--graft-swap", job.graft_swap]
    if job.graft_where != "all":
        parts += ["--graft-where", job.graft_where]
    if job.graft_face != "outer":
        parts += ["--graft-face", job.graft_face]
    return parts


def _nanoparticle_cli(job: Job, out: str) -> str:
    """The ``nanocarbon nanoparticle`` line for a nanoparticle job.

    Written out here rather than through ``_CLI_MAP`` because the shape's
    parameters are a nested dict whose keys depend on which shape it is,
    and the flat ``{param: flag}`` table that serves every other mode
    cannot express that. The sizes go out as ``--set name=value`` rather
    than as positional ``--size`` values: both work, and the named form
    does not silently mean something else if the catalogue's parameter
    order ever changes.
    """
    params = job.params
    parts = ["nanocarbon", "nanoparticle",
             "--cif", str(params.get("cif", "crystal.cif")),
             "--shape", str(params.get("shape", "sphere"))]
    for key, value in (params.get("shape_params") or {}).items():
        text = f"{value:g}" if isinstance(value, float) else str(value)
        parts += ["--set", f"{key}={text}"]
    if params.get("hollow"):
        parts += ["--hollow", f"{float(params['hollow']):g}"]
    parts += ["--centre", str(params.get("centre", "cell"))]
    if params.get("stoichiometric"):
        parts.append("--stoichiometric")
    if params.get("trim_loose") is False:
        parts.append("--keep-loose")
    shells = int(params.get("shells", 0) or 0)
    parts += ["--shells", str(shells)]
    if shells:
        parts += ["--gap", f"{float(params.get('gap', 3.35)):g}"]
        if shells > 1:
            parts += ["--interlayer",
                      f"{float(params.get('interlayer', 3.35)):g}"]
        if job.codope:
            parts += ["--codope", job.codope,
                      "--codope-affinity", job.codope_affinity]
        elif job.dopant and job.dopant_conc > 0:
            parts += ["--dopant", job.dopant,
                      "--dopant-conc", f"{job.dopant_conc:g}",
                      "--dopant-site", job.dopant_site]
        if job.graft:
            parts += _graft_flags(job)
        parts += ["--seed", str(job.seed)]
    parts += ["--out", out]
    return " ".join(parts)


def to_cli(job: Job, out: str = "out/structure") -> str:
    """The ``nanocarbon`` command line equivalent to this job.

    Lets anything found by dragging sliders be reproduced exactly, put in
    a script, or pasted into a methods section. Flags whose value equals
    the builder default are still emitted: the point is a command that
    states the whole structure, not the shortest one.

    Handedness is a special case -- the builders take ``+1``/``-1`` while
    the CLI takes ``right``/``left`` -- so it is translated rather than
    printed as a number that the CLI would reject.
    """
    if job.mode in NANOPARTICLE_MODES:
        return _nanoparticle_cli(job, out)
    subcommand, flags = _CLI_MAP[job.mode]
    parts = ["nanocarbon", subcommand]

    for name, value in sorted(job.params.items()):
        if value is None:
            continue
        if name in ("helix_handedness", "handedness"):
            parts += ["--helix-handedness" if name.startswith("helix") else
                      "--handedness", "right" if int(value) >= 0 else "left"]
            continue
        if name == "pin_ends":
            if value:
                parts.append("--pin-ends")
            continue
        if name == "strict":
            # Inverted, because the builder REFUSES by default and the
            # generic bool rule below emits a flag only when the value is
            # true. Left to that rule, strict=False would emit nothing
            # and the copied command would refuse where the window did
            # not -- a command line that does not reproduce what it was
            # copied from.
            if not value:
                parts.append("--no-strict")
            continue
        flag = flags.get(name)
        if flag is None:
            continue
        if name == "defects":
            # A repeatable flag, one per spec, rather than one flag with
            # several values: that is how the parser declares it, and a
            # copied command line that the CLI rejects is worse than none.
            for spec in value:
                parts += [flag, f"{spec['type']}:{int(spec.get('count', 1))}"]
            continue
        if isinstance(value, bool):
            if value:
                parts.append(flag)
        elif isinstance(value, float):
            parts += [flag, f"{value:g}"]
        elif isinstance(value, (list, tuple)):
            # An nargs="+" flag such as `--layers graphene hBN graphene`.
            parts += [flag, *(str(item) for item in value)]
        else:
            parts += [flag, str(value)]

    if job.mode in TMD_MODES or job.mode in HETERO_MODES:
        # Exact crystallography in both families, so no carbon dopant and
        # nothing to seed -- emitting either would be a flag the parser
        # does not have. The MX2 chemistry *is* random, though, so it
        # carries its seed with it.
        if job.mode in TMD_MODES and job.tmd_edit:
            parts += _tmd_edit_flags(job)
        if job.graft:
            # Grafting is random placement, so it carries a seed even in
            # the two families whose builders have none.
            parts += _graft_flags(job)
            if not (job.mode in TMD_MODES and job.tmd_edit):
                parts += ["--seed", str(job.seed)]
        parts += ["--out", out]
        return " ".join(parts)

    if job.mode == "heptanene":
        # Nothing here is random: the map is derived from PSL(2,7), the
        # placement is a linear solve and the relaxation starts from it.
        # A --seed would be a knob that does nothing, so the parser has
        # none and this must not emit one. Dopants are equally out of
        # place on a lattice that is refused for not being carbon.
        parts += ["--out", out]
        return " ".join(parts)

    if job.codope:
        parts += ["--codope", job.codope]
        if job.codope_affinity != "random":
            parts += ["--codope-affinity", job.codope_affinity]
    elif job.dopant and job.dopant_conc > 0:
        parts += ["--dopant", job.dopant, "--dopant-conc", f"{job.dopant_conc:g}"]
        if job.dopant_site != "random":
            parts += ["--dopant-site", job.dopant_site]
    if job.graft:
        parts += _graft_flags(job)
    parts += ["--seed", str(job.seed), "--out", out]
    return " ".join(parts)


__all__ = [
    "DOPANT_SITES",
    "apply_codoping",
    "parse_codope_spec",
    "IMPLICIT_MODES",
    "MODES",
    "NANOPARTICLE_MODES",
    "TMD_EDITS",
    "Job",
    "parse_swaps",
    "apply_doping",
    "apply_grafting",
    "apply_tmd_chemistry",
    "build",
    "builder_for",
    "estimate_atoms",
    "estimate_cost",
    "parameter_names",
    "to_cli",
]

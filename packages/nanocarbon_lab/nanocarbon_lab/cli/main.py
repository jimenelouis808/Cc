"""``nanocarbon`` command line entry point.

Sub-commands:

* ``cnt``        — build a single CNT and export it.
* ``graphene``   — build a graphene supercell.
* ``ribbon``     — build a graphene nanoribbon.
* ``foam``       — build a 3D carbon foam.
* ``cnt-cap``    — build a fully capped/defected CNT and export XYZ + a
  Blender-ready render bundle (see ``nanocarbon_lab/blender/``).
* ``coil``       — build a nanocoil whose rings follow the curvature.
* ``fullerene``  — build a closed cage (C60, C240, C540, ...).
* ``onion``      — build a carbon nano-onion (C60@C240@C540).
* ``junction``   — build a capped L/T/Y/X nanotube junction.
* ``schwarzite`` — build a periodic negative-curvature schwarzite unit cell.
* ``network``    — build a periodic 3D network of interconnected nanotubes.
* ``mwcnt``      — build a multi-wall nanotube from concentric shells.
* ``bundle``     — build a hexagonally packed rope of tubes.
* ``tmd``        — build an MX2 monolayer, bilayer or few-layer slab.
* ``tmd-bulk``   — build the bulk MX2 crystal (2H, 3R or AA).
* ``tmd-ribbon`` — build an MX2 nanoribbon with a chosen edge termination.
* ``tmd-tube``   — roll an MX2 monolayer into an (n, m) nanotube.
* ``tmd-coil``   — coil an MX2 nanotube onto a helix.
* ``tmd-schwarzite`` — MX2 on a triply periodic minimal surface.
* ``tmd-junction`` — a finite, closed MX2 L/T/Y/X tube junction.
* ``twist``      — two layers with a commensurate twist (moire).
* ``stack``      — aligned van der Waals stack of 2D layers.
* ``validate``   — run validation on an existing structure file.
* ``dopants``    — list the heteroatoms available for carbon and what each does.
* ``unitcell``   — convert any structure file into a periodic unit cell.
* ``sweep``      — build a parameter sweep of any mode and write a dataset.

Every carbon sub-command builds **pure carbon** unless ``--dopant`` is
given; doping is an edit applied afterwards, never a different material.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

from ase import io as ase_io

from ..builders import (
    BEND_PLANES,
    FRAMES,
    GEODESIC_CAGES,
    GOLDBERG_MAPS,
    build_bundle,
    build_capped_cnt,
    build_carbon_foam,
    build_cnt,
    build_coil,
    build_frame,
    build_fullerene,
    build_geodesic_superstructure,
    build_goldberg,
    build_graphene_supercell,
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
    build_supernetwork,
    build_toroid,
)
from ..builders.bamboo import CUP_ORIENTATIONS, build_bamboo_cnt
from ..builders.beads import (
    BEAD_LAYOUTS,
    DEFAULT_SPACING_FRACTION,
    MIN_SPACING_FRACTION,
    build_bead_chain,
)
from ..builders.haeckelite import PATTERNS as HAECKELITE_PATTERNS
from ..builders.knee import (
    DEFAULT_SUPERNET_SHAPE,
    JUNCTION_AXES,
    SCHWARZITE_CELLS,
)
from ..builders.periodic_coil import LITERATURE_RATIO as PERIODIC_COIL_RATIO
from ..builders.supernetwork import CAGES, SUPERLATTICES
from ..cell import (
    MIN_IMAGE_SEPARATION,
    cell_report,
    describe_periodicity,
    to_unit_cell,
)
from ..defects import introduce_vacancies
from ..dopants import DOPANT_CHEMISTRY, DOPANT_ELEMENTS
from ..dopants.codoping import AFFINITIES, describe_codoping
from ..exports.lammps import write_lammps
from ..exports.qe import QESettings, write_qe_input
from ..exports.xyz import write_cif, write_render_bundle
from ..functionalize import (
    GROUPS,
    describe,
    describe_functionalization,
    viable_swaps,
)
from ..hetero import available_layers, build_twisted_bilayer, build_vdw_stack
from ..jobs import (
    DOPANT_SITES,
    MODES,
    Job,
    apply_codoping,
    apply_doping,
    apply_grafting,
    apply_tmd_chemistry,
    parse_codope_spec,
)
from ..tmd import (
    MATERIALS,
    build_tmd_bulk,
    build_tmd_coil,
    build_tmd_layers,
    build_tmd_nanotube,
    build_tmd_ribbon,
    build_tmd_schwarzite,
)
from ..tmd.curved import build_tmd_junction, schwarzite_quality
from ..tmd.materials import (
    available_chalcogens,
    available_metals,
    material_for,
)
from ..tmd.quality import geometry_report as tmd_geometry_report
from ..tmd.quality import tmd_quality
from ..utils.constants import MAX_DOPING_FRACTION, MIN_DOPING_FRACTION
from ..validation.checks import run_basic_checks
from ..validation.quality import sp2_quality


def _add_graft_arguments(p) -> None:
    """Attach the surface-functionalisation flags.

    Shared by both families on purpose. A dopant *replaces* an atom of
    the host and so belongs to carbon alone; a group is *added on top of*
    a surface, which a dichalcogenide has as much as a nanotube does --
    on an MX2 it attaches to the chalcogen, since the metal is buried.
    """
    p.add_argument("--graft", choices=sorted(GROUPS), default=None,
                   help="Functional group attached to the finished surface. "
                        "Run `nanocarbon groups` for what each one is and "
                        "which elements it can be rebuilt with.")
    p.add_argument("--graft-coverage", type=float, default=0.1,
                   help="Fraction of the candidate sites to graft (default "
                        "0.1). What is achieved may be less and is reported: "
                        "a carboxyl does not fit everywhere a fluorine does.")
    p.add_argument("--graft-swap", metavar="FROM:TO", default="",
                   help="Rebuild the group with different elements, e.g. "
                        "'O:S' turns a hydroxyl into a thiol and a carboxyl "
                        "into a thioacid. The bond lengths are recomputed, "
                        "not carried over. Comma-separate several. Only "
                        "same-valence swaps are allowed.")
    p.add_argument("--graft-where", default="all", metavar="WHERE",
                   help="Which sites are candidates: 'all', 'edge' "
                        "(under-coordinated atoms, where oxidation actually "
                        "happens), 'defect' (any non-hexagonal ring) or "
                        "'ring:N'. The last two need a builder that records "
                        "its rings.")
    p.add_argument("--graft-face", choices=["outer", "inner", "both"],
                   default="outer",
                   help="Which side of the surface to graft on. 'both' "
                        "alternates by sublattice, the chair conformation "
                        "real fluorographene and graphene oxide adopt, and "
                        "the only way full coverage is reachable on a sheet.")


def _graft(atoms, args):
    """Apply the grafting flags, if any were given."""
    if not getattr(args, "graft", None):
        return atoms
    job = Job(mode="capped tube", graft=args.graft,
              graft_swap=getattr(args, "graft_swap", ""),
              graft_coverage=getattr(args, "graft_coverage", 0.1),
              graft_where=getattr(args, "graft_where", "all"),
              graft_face=getattr(args, "graft_face", "outer"),
              seed=getattr(args, "seed", 0))
    try:
        atoms = apply_grafting(atoms, job)
    except ValueError as exc:
        # A group that cannot be rebuilt with the requested elements, a
        # selection that matches nothing, a structure with no recorded
        # rings: all mistakes in the request rather than crashes.
        raise SystemExit(str(exc)) from None
    print(describe_functionalization(atoms))
    return atoms


def _add_doping_arguments(p, seed_help: str | None = None) -> None:
    """Attach the doping flags every carbon sub-command shares.

    One helper rather than three copies: the choices used to be spelled
    out at each call site, so adding a dopant meant editing all of them
    and the lists had already drifted apart.
    """
    p.add_argument("--dopant", choices=list(DOPANT_ELEMENTS), default=None,
                   help="Heteroatom substituted into the carbon lattice after "
                        "the build. Omit for pure carbon, which is the "
                        "default. Run `nanocarbon dopants` for what each one "
                        "does and how much of it is realistic.")
    p.add_argument("--dopant-conc", type=float, default=0.0,
                   help=f"Substitution fraction, "
                        f"{MIN_DOPING_FRACTION:g}-{MAX_DOPING_FRACTION:g} for "
                        "the range that describes a real doped carbon. Higher "
                        "is allowed but warns.")
    p.add_argument("--dopant-site", choices=list(DOPANT_SITES), default="random",
                   help="Where the substitutions go. 'pentagon' puts them on "
                        "the five-membered rings, which is where a cap or cage "
                        "carries its curvature and its reactivity; the "
                        "fraction is then of the pentagon sites. Needs a "
                        "builder that records rings.")
    p.add_argument("--codope", default="", metavar="SPEC",
                   help="Several heteroatoms at once, as 'N:0.05,B:0.05'. "
                        "Each fraction is of the ORIGINAL carbon count, so "
                        "both mean what they say -- doping twice in sequence "
                        "makes the second fraction a fraction of what the "
                        "first left. Mutually exclusive with --dopant.")
    p.add_argument("--codope-affinity", default="random",
                   choices=list(AFFINITIES),
                   help="Whether the co-dopants seek each other out or keep "
                        "apart. 'seek' places them as bonded pairs of unlike "
                        "species, which is the B-N domain case; 'avoid' "
                        "leaves no two dopants bonded; 'random' ignores the "
                        "correlation. The achieved dopant-dopant and unlike "
                        "bond counts are reported, so the rule's effect is a "
                        "number rather than a claim.")
    _add_graft_arguments(p)
    if seed_help:
        p.add_argument("--seed", type=int, default=0, help=seed_help)


def _add_tmd_chemistry_arguments(p) -> None:
    """Attach the post-build chemistry an MX2 actually undergoes.

    Not the carbon `--dopant` flags: substituting a heteroatom for a
    "carbon" means nothing in a dichalcogenide. What an MX2 gets instead
    is a Janus face, an alloyed sublattice, chalcogen vacancies or
    antisites -- all four already in `tmd/modify.py`, and until now
    reachable only from Python.
    """
    _add_graft_arguments(p)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--janus", metavar="X", choices=["S", "Se", "Te"],
                       help="Replace the chalcogens on one face, giving a "
                            "Janus MXY layer (MoSSe and friends). Breaks the "
                            "mirror symmetry, switching on an out-of-plane "
                            "dipole neither parent has.")
    group.add_argument("--alloy", metavar="ELEMENT",
                       help="Substitute this element into one sublattice: a "
                            "chalcogen alloys the chalcogens, anything else "
                            "the metal. Mo(1-x)W(x)S2 and MoS(2-2x)Se(2x) "
                            "move their band gap continuously with x.")
    group.add_argument("--chalcogen-vacancies", type=int, metavar="N",
                       help="Remove N chalcogen atoms — the commonest point "
                            "defect in grown MoS2.")
    group.add_argument("--antisites", type=int, metavar="N",
                       help="Put a metal on N chalcogen sites, as in "
                            "sulphur-poor growth.")
    p.add_argument("--janus-side", choices=["outer", "inner"], default="outer",
                   help="Which face --janus replaces. On a tube these are the "
                        "outer and inner walls; on a flat layer, top and "
                        "bottom.")
    p.add_argument("--alloy-fraction", type=float, default=0.5, metavar="X",
                   help="Fraction of the sublattice --alloy replaces. The "
                        "achieved fraction is reported, since nine sites "
                        "cannot be split in half.")
    _add_unit_cell_flags(p)



def _apply_tmd_chemistry(atoms, args):
    """Run whichever chemistry flag was given, if any."""
    if getattr(args, "janus", None):
        edit, element = "janus", args.janus
        amount = 1.0 if args.janus_side == "outer" else -1.0
    elif getattr(args, "alloy", None):
        edit, element, amount = "alloy", args.alloy, args.alloy_fraction
    elif getattr(args, "chalcogen_vacancies", None):
        edit, element = "vacancies", "Se"
        amount = float(args.chalcogen_vacancies)
    elif getattr(args, "antisites", None):
        edit, element, amount = "antisites", "Se", float(args.antisites)
    else:
        edit = None

    if edit is None:
        return _graft(atoms, args)

    job = Job(mode="TMD layers", tmd_edit=edit, tmd_edit_element=element,
              tmd_edit_amount=amount, seed=getattr(args, "seed", 0))
    try:
        atoms = apply_tmd_chemistry(atoms, job)
    except ValueError as exc:
        # Asking for more vacancies than there are chalcogens, or a Janus
        # face of the species already there: a mistake in the request, not
        # a crash worth a traceback.
        raise SystemExit(str(exc)) from None
    return _graft(atoms, args)


def _add_material_argument(p) -> None:
    """Attach the three ways to name a dichalcogenide.

    ``--material`` takes the formula; ``--metal`` and ``--chalcogen``
    take the two elements separately, which is how the choice is usually
    actually made -- "a tungsten selenide" rather than "WSe2". They are
    alternatives, not a combination, and giving both is an error rather
    than a silent precedence rule.
    """
    p.add_argument("--material", default=None, choices=sorted(MATERIALS),
                   help="Compound by formula. Default MoS2. Alternatively "
                        "give --metal and --chalcogen.")
    p.add_argument("--metal", default=None, choices=list(available_metals()),
                   help="Transition metal (or Sn), used with --chalcogen "
                        "instead of --material.")
    p.add_argument("--chalcogen", default=None,
                   choices=list(available_chalcogens()),
                   help="Chalcogen, used with --metal instead of --material.")


def _resolve_material(args) -> None:
    """Turn --metal/--chalcogen into the formula the builders take.

    Done once here rather than in each of the seven dichalcogenide
    sub-commands, so a new one cannot forget it. A pair with no tabulated
    compound raises from `material_for`, whose message names what *is*
    available for each of the two elements.
    """
    if not hasattr(args, "metal"):
        return
    metal, chalcogen, formula = args.metal, args.chalcogen, args.material
    if (metal is None) != (chalcogen is None):
        raise SystemExit(
            "--metal and --chalcogen go together: give both, or give "
            "--material instead."
        )
    if metal is not None:
        if formula is not None:
            raise SystemExit(
                f"Give either --material {formula} or --metal {metal} "
                f"--chalcogen {chalcogen}, not both."
            )
        try:
            args.material = material_for(metal, chalcogen).formula
        except KeyError as exc:
            # material_for's message already names what is available for
            # each element; a traceback on top of it helps nobody.
            raise SystemExit(str(exc).strip("'")) from None
    elif formula is None:
        args.material = "MoS2"


def _dope(atoms, args):
    """Apply the doping flags, honouring the placement choice.

    Co-doping and single-element doping are mutually exclusive, and `Job`
    refuses both together rather than letting one silently redefine the
    other's fraction. Both paths go through `jobs.py`, so the GUI, the CLI
    and a sweep share one placement policy.
    """
    spec = getattr(args, "codope", "")
    if spec:
        job = Job(mode="capped tube", codope=spec,
                  codope_affinity=getattr(args, "codope_affinity", "random"),
                  seed=args.seed)
        return apply_codoping(atoms, job)
    if not getattr(args, "dopant", None) or getattr(args, "dopant_conc", 0) <= 0:
        return atoms
    job = Job(mode="capped tube", dopant=args.dopant,
              dopant_conc=args.dopant_conc,
              dopant_site=getattr(args, "dopant_site", "random"),
              seed=args.seed)
    return apply_doping(atoms, job)


def _apply_post(atoms, args):
    atoms = _dope(atoms, args)
    if getattr(args, "vacancies", 0):
        atoms = introduce_vacancies(atoms, n_defects=args.vacancies, seed=args.seed)
    # Grafting last: it must see the finished surface, since a vacancy
    # opens under-coordinated sites a group can reach and a dopant
    # changes what the anchor element is.
    return _graft(atoms, args)


def _export(atoms, outdir: Path, fmt: str, calculation: str, force: bool):
    if fmt in ("qe", "both"):
        write_qe_input(atoms, outdir / "qe",
                       settings=QESettings(calculation=calculation), force=force)
    if fmt in ("lammps", "both"):
        write_lammps(atoms, outdir / "lammps", force=force)


def _cmd_cnt(args):
    atoms = build_cnt(n=args.n, m=args.m, length=args.length,
                      bond=args.bond, vacuum=args.vacuum,
                      defects=_parse_defect_specs(args.defect),
                      roughness=args.roughness, seed=args.seed)
    atoms = _apply_post(atoms, args)
    _export(atoms, Path(args.out), args.format, args.calculation, args.force)
    return 0


def _cmd_graphene(args):
    atoms = build_graphene_supercell(nx=args.nx, ny=args.ny,
                                     bond=args.bond, vacuum=args.vacuum)
    atoms = _apply_post(atoms, args)
    _export(atoms, Path(args.out), args.format, args.calculation, args.force)
    return 0


def _cmd_ribbon(args):
    atoms = build_nanoribbon(width=args.width, length=args.length,
                             edge=args.edge, bond=args.bond,
                             vacuum=args.vacuum, passivate=args.passivate,
                             defects=_parse_defect_specs(args.defect),
                             roughness=args.roughness,
                             shape=args.shape, shape_turns=args.shape_turns,
                             waviness=args.waviness,
                             bend_plane=args.bend_plane,
                             max_strain=args.max_strain, seed=args.seed)
    atoms = _apply_post(atoms, args)
    _export(atoms, Path(args.out), args.format, args.calculation, args.force)
    return 0


def _cmd_nanocoil(args):
    atoms = build_nanocoil(
        n=args.n, m=args.m,
        coil_radius=args.coil_radius, pitch=args.pitch,
        n_turns=args.turns, bond=args.bond, vacuum=args.vacuum,
        stone_wales_density=args.sw_density, seed=args.seed,
    )
    atoms = _apply_post(atoms, args)
    _export(atoms, Path(args.out), args.format, args.calculation, args.force)
    return 0


def _cmd_foam(args):
    atoms = build_carbon_foam(box_size=args.box, n_flakes=args.flakes,
                              flake_radius=args.radius, seed=args.seed)
    _export(atoms, Path(args.out), args.format, args.calculation, args.force)
    return 0


def _parse_defect_specs(raw: list[str] | None) -> list[dict]:
    """Parse repeated ``--defect TYPE[:COUNT]`` flags into DefectSpec dicts."""
    specs = []
    for item in raw or []:
        if ":" in item:
            kind, count_s = item.split(":", 1)
            count = int(count_s)
        else:
            kind, count = item, 1
        kind = kind.strip()
        if kind not in ("stone_wales", "divacancy"):
            raise ValueError(
                f"Unknown --defect type {kind!r}; expected 'stone_wales' or 'divacancy'."
            )
        specs.append({"type": kind, "count": count})
    return specs


def _cmd_cnt_cap(args):
    atoms = build_capped_cnt(
        n_body_rings=args.rings,
        freq=args.freq,
        target_radius=args.target_radius,
        bond=args.bond,
        bend_angle=args.bend_angle,
        shape=args.shape,
        waviness=args.waviness,
        max_strain=args.max_strain,
        shape_points=args.shape_points,
        helix_turns=args.helix_turns,
        helix_radius=args.helix_radius,
        helix_pitch=args.helix_pitch,
        helix_handedness=-1 if args.helix_handedness == "left" else 1,
        helix_taper=args.helix_taper,
        roughness=args.roughness,
        defects=_parse_defect_specs(args.defect),
        relax_iterations=args.relax_iterations,
        seed=args.seed, goldberg=args.goldberg,
    )
    atoms = _maybe_dope(atoms, args)
    xyz_path, json_path = write_render_bundle(atoms, Path(args.out))
    g = atoms.info["geometry"]
    print(f"Wrote {xyz_path} and {json_path}")
    print(f"  n_atoms     = {len(atoms)}")
    print(f"  radius      = {atoms.info['radius']:.2f} A   length = {atoms.info['length']:.1f} A")
    print(f"  shape       = {atoms.info['shape']}  "
          f"(path strain {atoms.info['path_strain']:.1%})")
    print(f"  ring_counts = {atoms.info['ring_counts']}")
    print(f"  bond length = {g['bond_min']:.3f} / {g['bond_mean']:.3f} / {g['bond_max']:.3f} A"
          f"  (std {g['bond_std']:.4f})")
    print(f"  bond angle  = {g['angle_min']:.1f} / {g['angle_mean']:.1f} / {g['angle_max']:.1f} deg"
          f"  (std {g['angle_std']:.2f})")
    print(f"  close contacts (<2 A, non-bonded) = {g['n_close_contacts']}")
    _report_doping(atoms)
    # The window follows the structure. A heptagon's interior angle is
    # 128.6 deg before any strain, so judging a haeckelite against the
    # hexagonal window calls every sound one BROKEN.
    verdict, why = sp2_quality(g, atoms.info.get("quality_family", "sp2"))
    print(f"  sp2 verdict = {verdict.upper()}: {why}")
    return 0


def _add_unit_cell_flags(p) -> None:
    """Attach the "give me a unit cell" flags.

    Every plane-wave code and periodic viewer is three-dimensionally
    periodic, so a finite structure needs a box and a slab needs its
    vacuum declared. This turns any sub-command's output into something
    those programs accept directly, rather than leaving the user to set
    a cell by hand in the file afterwards.
    """
    p.add_argument("--unit-cell", action="store_true",
                   help="Also write a periodic unit cell (.cif): the "
                        "structure with pbc on all three axes and vacuum "
                        "where it does not repeat. This is the file to feed "
                        "a DFT code or a periodic viewer.")
    p.add_argument("--cell-vacuum", type=float, default=None,
                   help="Padding (Å) per side of each non-periodic axis for "
                        "--unit-cell. Defaults to 15 for a slab, 12 "
                        "otherwise.")


def _add_surface_flags(p, anneal: bool | int = True):
    """Surface finish and doping, shared by the structure sub-commands.

    ``anneal=False`` for the seed-polyhedron builders (fullerenes,
    onions), whose topology comes from an exact seed rather than a
    remeshed surface -- there is nothing for flip annealing to clean up,
    so offering the flag would only imply a control that does nothing.
    An int sets a different default. Every remeshed builder now asks for
    0: the schwarzite always did, and the junction joined it once its wall
    was measured rather than its ring census (see ``build_junction``).
    """
    if anneal is not False:
        default = 0 if anneal is True else int(anneal)
        p.add_argument("--anneal-sweeps", type=int, default=default,
                       help="Flip-annealing passes that remove pentagon-heptagon "
                            "pairs beyond those curvature needs (39->14 on a Y "
                            "junction). Defaults to 0 on every curved surface: "
                            "the pairs are how a hexagonal net takes up Gaussian "
                            "curvature, and annealing them away leaves the "
                            "survivors to carry all of it, which buckles the "
                            "wall. Measured on all four junction kinds, the "
                            "as-grown wall is the smoother one.")
    p.add_argument("--roughness", type=float, default=0.0,
                   help="RMS out-of-plane corrugation (Å) for a CVD-grown "
                        "rather than ideal wall; 0.1-0.3 is realistic.")
    _add_doping_arguments(p, seed_help="RNG seed for defects, roughness and doping.")
    _add_unit_cell_flags(p)


def _maybe_dope(atoms, args):
    """Post-build chemistry for the mesh-based carbon builders.

    Both this and :func:`_apply_post` must apply every post-build edit --
    they are two entry points to the same stage, and a step added to only
    one of them is silently skipped by half the sub-commands. Grafting was
    added to `_apply_post` alone at first, so `--graft` on a capped tube,
    fullerene, junction or schwarzite did nothing at all and did not even
    report the swap it had been asked for as impossible.
    """
    return _graft(_dope(atoms, args), args)


#: The structure the sub-command just built, so `main` can convert it to
#: a unit cell without every report function growing an `args` parameter
#: it does not otherwise need. Set by `_remember`, read once, in one
#: place -- a narrow hand-off rather than shared state.
_LAST_BUILT: list = []


def _remember(atoms):
    """Record the built structure for the --unit-cell step in `main`."""
    _LAST_BUILT.clear()
    _LAST_BUILT.append(atoms)
    return atoms


def _maybe_unit_cell(args) -> None:
    """Write the periodic unit cell too, if it was asked for."""
    if not getattr(args, "unit_cell", False) or not _LAST_BUILT:
        return
    converted = to_unit_cell(_LAST_BUILT[0],
                             vacuum=getattr(args, "cell_vacuum", None))
    path = write_cif(converted, Path(args.out).with_suffix(".cif"))
    print(f"Wrote {path}")
    _report_cell(converted)


def _report_doping(atoms) -> None:
    """Print what was substituted, if anything.

    Silent on a pure carbon structure, which is the default and the
    common case. When there *is* doping the placement matters as much as
    the amount, so both are printed -- and for ring placement both
    fractions, since "10% of the pentagon sites" and "2.5% of the
    structure" are the same edit described two ways, and quoting either
    one alone reads as the other.
    """
    entries = atoms.info.get("dopants")
    if not entries:
        return
    counts: dict[str, int] = {}
    for entry in entries:
        counts[entry["element"]] = (counts.get(entry["element"], 0)
                                    + len(entry["indices"]))
    formula = ", ".join(f"{n} {sym}" for sym, n in sorted(counts.items()))
    mode = atoms.info.get("doping_mode", "random")
    overall = sum(counts.values()) / max(1, len(atoms))
    print(f"  doping      = {formula}  ({overall:.1%} of all atoms, {mode})")
    if "doping_sites_available" in atoms.info:
        size = atoms.info.get("doping_ring_size", 5)
        print(f"                {atoms.info['doping_concentration']:.1%} of the "
              f"{atoms.info['doping_sites_available']} {size}-ring sites")
    record = atoms.info.get("codoping")
    if record:
        # The achieved fraction, and the bond counts the affinity is
        # judged by -- `avoid` must show 0 and `seek` many. Reporting the
        # requested fraction alone would be reporting an intention.
        print(f"                {describe_codoping(atoms)}")


def _report_structure(atoms, xyz_path, json_path):
    """Shared summary printer for the structure-building sub-commands."""
    _remember(atoms)
    g = atoms.info["geometry"]
    print(f"Wrote {xyz_path} and {json_path}")
    print(f"  n_atoms     = {len(atoms)}")
    if "genus" in atoms.info:
        print(f"  euler       = {atoms.info['euler']}   genus = {atoms.info['genus']}")
    if all(atoms.get_pbc()):
        print(f"  periodic    = yes, cubic cell {atoms.cell[0][0]:.2f} A")
    print(f"  ring_counts = {atoms.info['ring_counts']}")
    print(f"  bond length = {g['bond_min']:.3f} / {g['bond_mean']:.3f} / {g['bond_max']:.3f} A"
          f"  (std {g['bond_std']:.4f})")
    print(f"  bond angle  = {g['angle_min']:.1f} / {g['angle_mean']:.1f}"
          f" / {g['angle_max']:.1f} deg")
    print(f"  close contacts (<2 A, non-bonded) = {g['n_close_contacts']}")
    _report_doping(atoms)
    # Measured, not inferred from a D/G ratio. And NOT a restatement of
    # the ring census: a flat haeckelite is all pentagons and heptagons
    # and reads exactly 360.0 deg, which is exactly sp2.
    try:
        import numpy as _np

        from ..analyse.hybridisation import (
            describe_hybridisation,
            hybridisation_report,
        )

        _hyb = hybridisation_report(atoms.positions,
                                    atoms.info.get("bonds", []),
                                    _np.asarray(atoms.cell))
        if _hyb["n_measured"]:
            print(f"  hybridisation = {describe_hybridisation(_hyb)}")
    except Exception:  # noqa: BLE001 - a reading, never fatal
        pass
    # The window follows the structure. A heptagon's interior angle is
    # 128.6 deg before any strain, so judging a haeckelite against the
    # hexagonal window calls every sound one BROKEN.
    verdict, why = sp2_quality(g, atoms.info.get("quality_family", "sp2"))
    print(f"  sp2 verdict = {verdict.upper()}: {why}")
    # A pentagon is a +60 deg disclination and a heptagon a -60 deg one,
    # so they belong in positive and negative curvature respectively --
    # the one structural claim about these surfaces that can be checked
    # on a finished model without running anything. Printed here rather
    # than per command so every builder that records it says so.
    check = atoms.info.get("disclination_check")
    if check and check.get("agreement") is not None:
        pieces = []
        for size, row in sorted(check["sizes"].items()):
            pieces.append(f"{size}:{row['mean_sign']:+.2f}")
        print(f"  disclinations = {100 * check['agreement']:.0f}% on the "
              f"curvature side they belong on "
              f"({check['n_correct']}/{check['n_scored']} non-hexagonal); "
              f"mean sign of K per ring size {', '.join(pieces)}")
        wrong = check["n_scored"] - check["n_correct"]
        if wrong:
            print(f"                  {wrong} on the wrong side: defects of "
                  "the model, reported rather than rounded away")


def _report_tmd_chemistry(atoms) -> None:
    """Print any post-build MX2 edit, and stay silent when there was none.

    The achieved amount, not the requested one: nine metal sites cannot
    be split in half, so an alloy asked for at 50% lands somewhere near
    it and reporting the request would be reporting a number that is not
    in the structure.
    """
    info = atoms.info
    if info.get("janus"):
        print(f"  janus       = {info['chalcogen_top']} outward / "
              f"{info['chalcogen_bottom']} inward, "
              f"{info['janus_replaced']} atoms replaced")
    if info.get("alloy"):
        alloy_info = info["alloy"]
        print(f"  alloy       = {alloy_info['replacement']} on the "
              f"{alloy_info['site']} sublattice, "
              f"{alloy_info['achieved_fraction']:.1%} achieved "
              f"(asked {alloy_info['requested_fraction']:.0%})")
    for entry in info.get("defect_log", []):
        if entry.get("type") == "chalcogen_vacancy":
            print(f"  vacancies   = {entry['count']} chalcogen removed"
                  f"{' (paired)' if entry.get('paired') else ''}")
        elif entry.get("type") == "antisite":
            print(f"  antisites   = {entry['count']} metal on chalcogen sites")


def _report_tmd(atoms, xyz_path, json_path, stoichiometric=True):
    """Summary printer for the dichalcogenides.

    Separate from the carbon one because almost nothing carries over:
    there are no rings to count, the metal is six-coordinate rather than
    three, and the bond to check against is material-specific.
    """
    _remember(atoms)
    report = tmd_geometry_report(atoms)
    info = atoms.info
    print(f"Wrote {xyz_path} and {json_path}")
    print(f"  n_atoms     = {len(atoms)}  ({atoms.get_chemical_formula()})")
    print(f"  material    = {info['material']}  phase {info['phase']} "
          f"({info['coordination']})")
    if "stacking" in info and info["stacking"] != "n/a":
        print(f"  stacking    = {info['stacking']}, {info['n_layers']} layers")
    if all(atoms.get_pbc()):
        lengths = atoms.cell.lengths()
        print(f"  periodic    = 3D, a = {lengths[0]:.3f} A, c = {lengths[2]:.3f} A")
    if "edge" in info:
        print(f"  edge        = {info['edge']} / {info['termination']}, "
              f"width {info['width_angstrom']:.1f} A")
    if "chiral_indices" in info and "radius" in info:
        n, m = info["chiral_indices"]
        print(f"  tube        = ({n},{m}) {info['chirality']}, "
              f"R = {info['radius']:.2f} A, diameter {info['diameter']:.2f} A")
        print(f"  roll strain = {info['roll_strain']:.1%} on the outer "
              f"{info['chalcogen']} plane (goes as h/2R)")
    if info.get("structure_type") == "tmd_coil":
        n, m = info["chiral_indices"]
        print(f"  tube        = ({n},{m}) {info['chirality']}, "
              f"R = {info['tube_radius']:.2f} A")
        print(f"  coil        = R {info['coil_radius']:.1f} A, pitch "
              f"{info['pitch']:.1f} A, {info['turns']:g} turns, "
              f"{info['periods']} periods")
        if abs(info["coil_radius"] - info["requested_coil_radius"]) > 0.05:
            print(f"                (asked {info['requested_coil_radius']:.1f} A "
                  f"/ {info['requested_pitch']:.1f} A — the path is scaled to a "
                  "whole number of tube periods)")
        print(f"  roll strain = {info['roll_strain']:.1%}  (h/2R, from rolling)")
        print(f"  bend strain = {info['bend_strain']:.1%}  (R_outer * kappa, "
              "from coiling)")
        print(f"  total       = {info['total_strain']:.1%} on the outer "
              f"{info['chalcogen']} plane")
    _report_tmd_chemistry(atoms)
    print(f"  M-X bond    = {report['bond_min']:.3f} / {report['bond_mean']:.3f} "
          f"/ {report['bond_max']:.3f} A  (ideal {report['bond_ideal']:.3f})")
    print(f"  coordination= metal {report['metal_coordination_min']}-"
          f"{report['metal_coordination_max']}, chalcogen "
          f"{report['chalcogen_coordination_min']}-"
          f"{report['chalcogen_coordination_max']}")
    print(f"  X/M ratio   = {report['stoichiometry']:.3f}")
    # A point defect is off-composition by construction -- that is what
    # a vacancy or an antisite *is* -- so it must not be judged against
    # perfect MX2 any more than a deliberately terminated ribbon is.
    if atoms.info.get("defect_log"):
        stoichiometric = False
    verdict, why = tmd_quality(report, expect_stoichiometric=stoichiometric,
                               structure_type=info.get("structure_type"))
    print(f"  verdict     = {verdict.upper()}: {why}")
    if "phase_note" in info:
        print(f"  note        = {info['phase_note']}")
    return 0


def _cmd_tmd(args):
    atoms = build_tmd_layers(
        args.material, n_layers=args.layers, phase=args.phase,
        stacking=args.stacking, nx=args.nx, ny=args.ny, vacuum=args.vacuum,
    )
    atoms = _apply_tmd_chemistry(atoms, args)
    return _report_tmd(atoms, *write_render_bundle(atoms, Path(args.out)))


def _cmd_tmd_bulk(args):
    atoms = build_tmd_bulk(args.material, phase=args.phase,
                           stacking=args.stacking, nx=args.nx, ny=args.ny)
    atoms = _apply_tmd_chemistry(atoms, args)
    return _report_tmd(atoms, *write_render_bundle(atoms, Path(args.out)))


def _cmd_tmd_ribbon(args):
    atoms = build_tmd_ribbon(
        args.material, width=args.width, length=args.length, edge=args.edge,
        termination=args.termination, phase=args.phase,
    )
    atoms = _apply_tmd_chemistry(atoms, args)
    return _report_tmd(atoms, *write_render_bundle(atoms, Path(args.out)),
                       stoichiometric=(args.termination == "mixed"))


def _cmd_tmd_tube(args):
    atoms = build_tmd_nanotube(args.material, n=args.n, m=args.m,
                               length=args.length, phase=args.phase)
    atoms = _apply_tmd_chemistry(atoms, args)
    return _report_tmd(atoms, *write_render_bundle(atoms, Path(args.out)))


def _report_stack(atoms, xyz_path, json_path):
    _remember(atoms)
    info = atoms.info
    report = run_basic_checks(atoms)
    print(f"Wrote {xyz_path} and {json_path}")
    print(f"  n_atoms     = {len(atoms)}  ({atoms.get_chemical_formula()})")
    if info["structure_type"] == "twisted_bilayer":
        m, n = info["commensurate_index"]
        print(f"  stack       = {info['bottom_layer']} / {info['top_layer']}")
        print(f"  twist       = {info['twist_angle']:.4f} deg  (m,n) = ({m},{n})"
              f"   asked {info['requested_angle']:.3f}")
        print(f"  moire       = {info['moire_period']:.1f} A period, "
              f"{info['cells_per_layer']} cells per layer")
    else:
        print(f"  stack       = {' / '.join(info['layers'])}")
    print(f"  gap         = {info['interlayer_gap']:.2f} A between facing planes")
    strain = info.get("imposed_strain", 0.0)
    if isinstance(strain, list):
        print(f"  strain      = {max(abs(v) for v in strain):.2%} worst, "
              "imposed to share one cell")
    elif strain:
        print(f"  strain      = {strain:+.2%} on the top layer, imposed to "
              "share one cell")
    print(f"  cell        = {atoms.cell.lengths()[0]:.2f} x "
          f"{atoms.cell.lengths()[1]:.2f} A in plane")
    print(f"  validation  = {'OK' if report.ok else 'FAILED'}"
          + ("" if report.ok else f": {report.errors}"))
    return 0


def _cmd_twist(args):
    atoms = build_twisted_bilayer(
        layer=args.layer, target_angle=args.angle, max_index=args.max_index,
        gap=args.gap, top_layer=args.top_layer,
    )
    return _report_stack(atoms, *write_render_bundle(atoms, Path(args.out)))


def _cmd_stack(args):
    atoms = build_vdw_stack(args.layers, gap=args.gap, nx=args.nx, ny=args.ny)
    return _report_stack(atoms, *write_render_bundle(atoms, Path(args.out)))


def _cmd_tmd_junction(args):
    atoms = build_tmd_junction(
        args.material, kind=args.kind, tube_radius=args.tube_radius,
        arm_length=args.arm_length, blend=args.blend, parity=args.parity,
        phase=args.phase, seed=args.seed,
    )
    atoms = _apply_tmd_chemistry(atoms, args)
    xyz_path, json_path = write_render_bundle(atoms, Path(args.out))
    info = atoms.info
    verdict, why = schwarzite_quality(atoms)
    print(f"Wrote {xyz_path} and {json_path}")
    print(f"  n_atoms     = {len(atoms)}  ({atoms.get_chemical_formula()})")
    print(f"  material    = {info['material']}  {info['junction_kind']} junction, "
          f"R = {info['tube_radius']:.1f} A arms {info['arm_length']:.1f} A")
    print(f"  genus       = {info['genus']}  (Euler {info['euler']})")
    rings = ", ".join(f"{k}:{v}" for k, v in sorted(info["ring_counts"].items()))
    print(f"  rings       = {rings}")
    expected = 6 * info["euler"]
    print(f"  sum(6-n)    = {info['ring_deficit']}  (6*chi = {expected})"
          f"  {'ok' if info['ring_deficit'] == expected else 'MISMATCH'}")
    print("                a capped junction is sphere-like, so this is "
          "POSITIVE — paid in squares, since MX2 has no pentagons")
    print(f"  parity      = {info['parity']}  ->  {info['odd_rings']} odd rings"
          + (f", {info['parity_splits']} splits" if info["parity_splits"] else ""))
    print(f"  antiphase   = {info['antiphase_bonds']}/{info['n_net_bonds']} bonds "
          f"({info['antiphase_fraction']:.1%}) are M-M or X-X")
    print(f"  M-X spread  = {info['bond_deviation_p95']:.1%} at p95, "
          f"{info['bond_deviation_max']:.1%} worst")
    print(f"  coordination= metal {info['graph_metal_coordination'][0]}-"
          f"{info['graph_metal_coordination'][1]}, chalcogen "
          f"{info['graph_chalcogen_coordination'][0]}-"
          f"{info['graph_chalcogen_coordination'][1]}  (from the bond graph)")
    print(f"  X/M ratio   = {info['stoichiometry']:.3f}")
    print(f"  verdict     = {verdict.upper()}: {why}")
    return 0


def _cmd_tmd_schwarzite(args):
    atoms = build_tmd_schwarzite(
        args.material, kind=args.kind, cell=args.cell, parity=args.parity,
        phase=args.phase, seed=args.seed,
    )
    atoms = _apply_tmd_chemistry(atoms, args)
    xyz_path, json_path = write_render_bundle(atoms, Path(args.out))
    info = atoms.info
    verdict, why = schwarzite_quality(atoms)
    print(f"Wrote {xyz_path} and {json_path}")
    print(f"  n_atoms     = {len(atoms)}  ({atoms.get_chemical_formula()})")
    print(f"  material    = {info['material']}  on the "
          f"{info['schwarzite_kind']} surface, {info['cell']:.0f} A cell")
    print(f"  genus       = {info['genus']}  (Euler {info['euler']})")
    rings = ", ".join(f"{k}:{v}" for k, v in sorted(info["ring_counts"].items()))
    print(f"  rings       = {rings}")
    print(f"  sum(6-n)    = {info['ring_deficit']}  (6*chi = "
          f"{6 * info['euler']})"
          f"  {'ok' if info['ring_deficit'] == 6 * info['euler'] else 'MISMATCH'}")
    print(f"  parity      = {info['parity']}  ->  {info['odd_rings']} odd rings"
          + (f", {info['parity_splits']} splits" if info["parity_splits"] else ""))
    print(f"  antiphase   = {info['antiphase_bonds']}/{info['n_net_bonds']} bonds "
          f"({info['antiphase_fraction']:.1%}) are M-M or X-X")
    print(f"  M-X spread  = {info['bond_deviation_p95']:.1%} at p95, "
          f"{info['bond_deviation_max']:.1%} worst")
    print(f"  coordination= metal {info['graph_metal_coordination'][0]}-"
          f"{info['graph_metal_coordination'][1]}, chalcogen "
          f"{info['graph_chalcogen_coordination'][0]}-"
          f"{info['graph_chalcogen_coordination'][1]}  (from the bond graph)")
    print(f"  X/M ratio   = {info['stoichiometry']:.3f}")
    print(f"  verdict     = {verdict.upper()}: {why}")
    return 0


def _cmd_tmd_coil(args):
    atoms = build_tmd_coil(
        args.material, n=args.n, m=args.m, coil_radius=args.coil_radius,
        pitch=args.pitch, turns=args.turns, phase=args.phase,
        handedness=1 if args.handedness == "right" else -1,
    )
    atoms = _apply_tmd_chemistry(atoms, args)
    return _report_tmd(atoms, *write_render_bundle(atoms, Path(args.out)))


def _cmd_junction(args):
    atoms = build_junction(
        kind=args.kind, tube_radius=args.tube_radius, arm_length=args.arm_length,
        blend=args.blend, bond=args.bond, grid_resolution=args.grid,
        remesh_iterations=args.remesh_iterations,
        anneal_sweeps=args.anneal_sweeps, roughness=args.roughness,
        seed=args.seed,
    )
    atoms = _maybe_dope(atoms, args)
    _report_structure(atoms, *write_render_bundle(atoms, Path(args.out)))
    return 0


def _cmd_network(args):
    atoms = build_nanotube_network(
        kind=args.kind, cell=args.cell, tube_radius=args.tube_radius,
        blend=args.blend, bond=args.bond, grid_resolution=args.grid,
        remesh_iterations=args.remesh_iterations,
        anneal_sweeps=args.anneal_sweeps, roughness=args.roughness,
        seed=args.seed,
    )
    atoms = _maybe_dope(atoms, args)
    xyz_path, json_path = write_render_bundle(atoms, Path(args.out))
    info = atoms.info
    _report_structure(atoms, xyz_path, json_path)
    print(f"  network     = {info['network_kind']}, {info['n_nodes']} node(s) "
          f"per cell, {info['node_coordination']}-coordinate")
    print(f"  tubes       = R {info['tube_radius']:.1f} A, struts "
          f"{info['strut_length']:.1f} A long")
    return 0


def _cmd_haeckelite(args):
    atoms = build_haeckelite(
        nx=args.nx, ny=args.ny, pattern=args.pattern, period=args.period,
        density=args.density, bond=args.bond, vacuum=args.vacuum,
        seed=args.seed,
    )
    atoms = _maybe_dope(atoms, args)
    _report_structure(atoms, *write_render_bundle(atoms, Path(args.out)))
    info = atoms.info
    # The applied/asked gap is usually large and is the only honest
    # account of what was built: the rules in `apply_flips` turn most
    # candidates of a dense pattern down.
    asked = info["n_flips"] + info["n_flips_refused"]
    kind = "catalogue" if info.get("catalogue") else "generative"
    print(f"  pattern     = {info['pattern']} ({kind}), {info['n_flips']} of "
          f"{asked} rotation(s) applied, "
          f"{100 * info['non_hexagonal_fraction']:.0f}% non-hexagonal")
    print(f"  cell        = {info['cell_a']:.2f} x {info['cell_b']:.2f} A, "
          f"{info['cell_a'] * info['cell_b'] / len(atoms):.3f} A^2 per atom "
          "(graphene 2.619)")
    return 0


def _cmd_haeckelite_tube(args):
    atoms = build_haeckelite_tube(
        nx=args.nx, ny=args.ny, pattern=args.pattern, roll=args.roll,
        period=args.period, density=args.density, bond=args.bond,
        vacuum=args.vacuum, seed=args.seed,
    )
    atoms = _maybe_dope(atoms, args)
    _report_structure(atoms, *write_render_bundle(atoms, Path(args.out)))
    info = atoms.info
    kind = "catalogue" if info.get("catalogue") else "generative"
    print(f"  lattice     = {info['pattern']} ({kind}) rolled along "
          f"{info['roll']}, {100 * info['non_hexagonal_fraction']:.0f}% "
          "non-hexagonal")
    # Rolled against achieved, because neither is held: the wall relieves
    # the chord compression by moving, and which way it moves depends on
    # the lattice.
    print(f"  radius      = {info['radius']:.2f} A achieved, rolled at "
          f"{info['rolled_radius']:.2f} A "
          f"({100 * info['roll_compression']:.2f}% chord compression)")
    print(f"  axis        = {info['axial_period']:.2f} A period, "
          f"{100 * (info['axial_factor'] - 1):+.1f}% on the flat sheet's")
    return 0


def _cmd_toroid(args):
    atoms = build_toroid(
        major_radius=args.major_radius, minor_radius=args.minor_radius,
        bond=args.bond, vacuum=args.vacuum,
        remesh_iterations=args.remesh_iterations,
        anneal_sweeps=args.anneal_sweeps, roughness=args.roughness,
        seed=args.seed,
    )
    atoms = _maybe_dope(atoms, args)
    _report_structure(atoms, *write_render_bundle(atoms, Path(args.out)))
    info = atoms.info
    low, high = info["literature_aspect"]
    band = ("in" if low <= info["aspect_ratio"] <= high else "outside")
    print(f"  torus       = R {info['major_radius']:.1f} / r "
          f"{info['minor_radius']:.1f} A, R/r {info['aspect_ratio']:.2f} "
          f"({band} the published {low}-{high} band)")
    # Genus 1, so the budget is exactly zero and every pentagon is paired
    # with a heptagon. Printing the pair count is printing the check.
    counts = info["ring_counts"]
    print(f"  pairing     = {counts.get(5, 0)} pentagon(s) against "
          f"{counts.get(7, 0)} heptagon(s); a torus is genus 1, so "
          "sum(6-n) is 0 and they must match")
    print(f"  inner bend  = {100 * info['inner_bend_strain']:.1f}% "
          "(r/R, the wall's curvature at the inner equator)")
    return 0


def _cmd_nanocone(args):
    atoms = build_nanocone(
        n_pentagons=args.pentagons, radius=args.radius, bond=args.bond,
        vacuum=args.vacuum, strict=not args.no_strict,
    )
    atoms = _maybe_dope(atoms, args)
    _report_structure(atoms, *write_render_bundle(atoms, Path(args.out)))
    info = atoms.info
    print(f"  cone        = {info['n_pentagons']} x 60 deg disclination -> "
          f"apex angle {info['apex_angle']:.1f} deg, apex ring "
          f"{info['apex_ring']}-membered")
    # The angle is not a parameter; it follows from the disclination, and
    # these are the five angles Krishnan et al. observed.
    print("  angle        = sin(theta/2) = 1 - N/6, so the five possible "
          "cones are 112.9 / 83.6 / 60.0 / 38.9 / 19.2 deg")
    print(f"  seam         = cut at {info['cut_offset_deg']:.0f} deg, chosen "
          f"because it is the one whose ring budget came out at "
          f"{info['n_pentagons']:+d} as the disclination requires")
    print(f"  rim          = {len(info['rim_atoms'])} two-coordinate atoms; "
          "a nanocone is open at the base, as a nanoribbon is at its edges")
    return 0


def _cmd_toroid_polyhex(args):
    atoms = build_polyhex_toroid(
        n=args.n, m=args.m, periods=args.periods, bond=args.bond,
        vacuum=args.vacuum,
    )
    atoms = _maybe_dope(atoms, args)
    _report_structure(atoms, *write_render_bundle(atoms, Path(args.out)))
    info = atoms.info
    print(f"  ring        = ({info['n']},{info['m']}) tube bent over "
          f"{info['periods']} periods: R {info['major_radius']:.1f} / r "
          f"{info['minor_radius']:.2f} A, R/r {info['aspect_ratio']:.2f}")
    # The whole point of this route: no disclinations at all. Saying so
    # beside the strain is saying what it cost.
    census = info["ring_counts"]
    verdict = ("all hexagons -- no disclinations at all"
               if set(census) == {6} else
               f"NOT all hexagons: {dict(sorted(census.items()))}")
    print(f"  wall        = {verdict}")
    print(f"  outer wall  = stretched {100 * info['outer_wall_strain']:.1f}% "
          "(r/R). Bending a finished lattice can only stretch it, so this "
          "is geometry rather than an unfinished relaxation")
    return 0


def _cmd_toroid_knees(args):
    atoms = build_knee_toroid(
        knees=args.knees, circumference=args.circumference,
        arm_rows=args.arm_rows, knee=args.knee, bond=args.bond,
        vacuum=args.vacuum, relax=not args.no_relax,
    )
    atoms = _maybe_dope(atoms, args)
    _report_structure(atoms, *write_render_bundle(atoms, Path(args.out)))
    info = atoms.info
    print(f"  ring        = {info['knees']} knees of "
          f"{info['bend_per_knee_deg']:.1f} deg, R {info['major_radius']:.1f} "
          f"/ r {info['minor_radius']:.2f} A, R/r {info['aspect_ratio']:.2f}")
    census = info["ring_counts"]
    print(f"  wall        = {dict(sorted(census.items()))}, sum(6-n) = "
          f"{info['ring_deficit']:+d}")
    # The two numbers this route exists for: where the disclinations went,
    # and whether any of them are touching.
    print(f"  placement   = {100 * info['disclinations_placed']:.0f}% on the "
          "curvature side they belong on (pentagons outside, heptagons in)")
    print(f"  isolation   = {info['like_sign_pairs']} like-sign contacts, "
          f"{info['fused_dipoles']} fused 5-7 dipoles")
    # A torus's positive curvature integrates to 4*pi whatever its radii,
    # which is twelve 60 deg disclinations -- so the budget is a constant.
    # The law: a 5-7 pair turns the axis 30 deg and a torus asks for 12 of
    # them, so knees * pairs has to be 12 and six knees of two pairs is it.
    print(f"  law         = {info['pairs_per_knee']} pairs a knee, "
          f"{info['turn_per_pair_deg']:.1f} deg a pair against the "
          f"{info['turn_per_pair_law_deg']:.0f} deg a pentagon-heptagon pair "
          f"buys; {census.get(5, 0) or census.get(4, 0)} disclinations "
          f"against the {info['curvature_pentagons']} a torus asks for "
          f"(balance {info['curvature_balance']:.2f})")
    return 0


def _cmd_coil_knees(args):
    atoms = build_knee_coil(
        coil_radius=args.coil_radius, pitch=args.pitch,
        sides_per_turn=args.sides, turns=args.turns,
        circumference=args.circumference, knee=args.knee, arm=args.arm,
        bond=args.bond,
        vacuum=args.vacuum, relax=not args.no_relax,
    )
    atoms = _maybe_dope(atoms, args)
    _report_structure(atoms, *write_render_bundle(atoms, Path(args.out)))
    info = atoms.info
    print(f"  coil        = {info['turns']} turns of {info['sides_per_turn']} "
          f"sides, {info['knees']} knees of "
          f"{info['bend_per_knee_deg']:.1f} deg, R {info['coil_radius']:.1f} "
          f"/ r {info['tube_radius']:.2f} A, pitch {info['pitch']:.1f} A")
    low, high = info["literature_coil_aspect"]
    band = ("inside" if low <= info["coil_aspect"] <= high else "outside")
    print(f"  D/d         = {info['coil_aspect']:.2f}, {band} the "
          f"{low}-{high} band the single-wall coil papers report")
    print(f"  wall        = {dict(sorted(info['ring_counts'].items()))}")
    # The two numbers this route exists for.
    print(f"  placement   = {100 * info['disclinations_placed']:.0f}% on the "
          "curvature side they belong on (pentagons outside the helix, "
          "heptagons inside)")
    print(f"  isolation   = {info['like_sign_pairs']} like-sign contacts, "
          f"{info['fused_dipoles']} fused 5-7 dipoles")
    print(f"  rim         = {len(info['rim_atoms'])} two-coordinate atoms; a "
          "coil is open at both ends, as a nanocone is at its base")
    return 0


def _cmd_schwarzite_knees(args):
    atoms = build_knee_schwarzite(
        kind=args.kind,
        circumference=args.circumference, arm_rows=args.arm_rows,
        bond=args.bond, relax=not args.no_relax, double=args.double,
    )
    atoms = _maybe_dope(atoms, args)
    _report_structure(atoms, *write_render_bundle(atoms, Path(args.out)))
    info = atoms.info
    print(f"  cell        = {info['cell_length']:.1f} A cubic, {info['nodes']} "
          f"node(s) of {info['arms']} arms, genus {info['genus']} ({info['surface']})")
    print(f"  wall        = {dict(sorted(info['ring_counts'].items()))}, "
          f"sum(6-n) = {info['ring_deficit']:+d} against a budget of "
          f"{info['ring_budget']:+d}")
    # The number the implicit route cannot get to zero.
    verdict = ("none, which is what a minimal surface must have"
               if not info["pentagons"] else f"{info['pentagons']}")
    print(f"  pentagons   = {verdict}")
    print(f"  law         = a node of c arms is a sphere with c holes, so "
          f"sum(6-n) = 6(2-c) = {info['ring_budget']:+d} for c = "
          f"{info['arms']}")
    return 0


def _cmd_goldberg(args):
    from ..builders.goldberg import describe_goldberg

    atoms = build_goldberg(kind=args.kind, m=args.m, n=args.n, bond=args.bond,
                           vacuum=args.vacuum, relax=not args.no_relax)
    atoms = _maybe_dope(atoms, args)
    _report_structure(atoms, *write_render_bundle(atoms, Path(args.out)))
    print(f"  structure   = {describe_goldberg(atoms)}")
    print("  route       = flat graphene patches on a coarse map; the only "
          "rings that are not hexagons are the map's own vertices")
    return 0


def _cmd_geodesic(args):
    from ..builders.geodesic import describe_geodesic

    own = GEODESIC_CAGES.get(args.graph, {})
    tolerance = (args.tolerance if args.tolerance is not None
                 else own.get("tolerance_deg", 2.5))
    freq = args.freq if args.freq is not None else own.get("freq", 2)
    atoms = build_geodesic_superstructure(
        graph=args.graph, m=args.m, n=args.n, freq=freq, rows=args.rows,
        window_radius=args.window_radius,
        tolerance_deg=tolerance, bond=args.bond, vacuum=args.vacuum,
        relax=not args.no_relax, seed=args.frame_seed, mirror=args.mirror,
        double=args.double)
    atoms = _maybe_dope(atoms, args)
    _report_structure(atoms, *write_render_bundle(atoms, Path(args.out)))
    print(f"  structure   = {describe_geodesic(atoms)}")
    return 0


def _cmd_frame(args):
    from ..builders.frame import describe_frame

    atoms = build_frame(kind=args.kind, m=args.m, rows=args.rows,
                        class_two=args.class_two, bond=args.bond,
                        vacuum=args.vacuum, relax=not args.no_relax)
    atoms = _maybe_dope(atoms, args)
    _report_structure(atoms, *write_render_bundle(atoms, Path(args.out)))
    print(f"  structure   = {describe_frame(atoms)}")
    return 0


def _cmd_coil_knees_periodic(args):
    atoms = build_knee_periodic_coil(
        coil_radius=args.coil_radius, pitch=args.pitch,
        sides_per_turn=args.sides, circumference=args.circumference,
        knee=args.knee, arm=args.arm, bond=args.bond, vacuum=args.vacuum,
        relax=not args.no_relax,
    )
    atoms = _maybe_dope(atoms, args)
    _report_structure(atoms, *write_render_bundle(atoms, Path(args.out)))
    info = atoms.info
    print(f"  cell        = one turn of {info['sides_per_turn']} sides, "
          f"period {info['pitch']:.1f} A along the axis, genus "
          f"{info['genus']}")
    print(f"  coil        = R={info['coil_radius']:.1f} r="
          f"{info['tube_radius']:.2f} A, D/d {info['coil_aspect']:.2f} "
          f"(single-wall band {info['literature_coil_aspect'][0]}-"
          f"{info['literature_coil_aspect'][1]})")
    print(f"  wall        = {dict(sorted(info['ring_counts'].items()))}, "
          f"sum(6-n) = {info['ring_deficit']:+d}")
    print(f"  law         = a periodic coil cell is a TORUS, so sum(6-n) = 0 "
          f"and the {info['pairs_expected']} pentagons and "
          f"{info['pairs_expected']} heptagons come out equal: "
          f"{info['pairs_per_knee']} pairs at each of "
          f"{info['sides_per_turn']} knees")
    print(f"  placement   = {100 * info['disclinations_placed']:.0f}% of "
          "disclinations on the curvature side they belong on")
    return 0


def _cmd_junction_knees(args):
    atoms = build_knee_junction(
        kind=args.kind, circumference=args.circumference,
        arm_rows=args.arm_rows, bond=args.bond, vacuum=args.vacuum,
        relax=not args.no_relax,
    )
    atoms = _maybe_dope(atoms, args)
    _report_structure(atoms, *write_render_bundle(atoms, Path(args.out)))
    info = atoms.info
    print(f"  node        = {info['arms']} arms of radius "
          f"{info['tube_radius']:.2f} A and {info['arm_length']:.1f} A, "
          f"chi = {info['euler']}")
    print(f"  wall        = {dict(sorted(info['ring_counts'].items()))}, "
          f"sum(6-n) = {info['ring_deficit']:+d} against a budget of "
          f"{info['ring_budget']:+d}")
    # A junction saddles everywhere, so a pentagon on one is never right.
    # The implicit route returns fifty on a comparable Y.
    verdict = ("none, which is what a saddle must have"
               if not info["pentagons"] else f"{info['pentagons']}")
    print(f"  pentagons   = {verdict}")
    print(f"  law         = a node of c arms is a sphere with c holes, so "
          f"sum(6-n) = 6(2-c) = {info['ring_budget']:+d} for c = "
          f"{info['arms']}")
    print(f"  mouths      = {len(info['rim_atoms'])} two-coordinate atoms; a "
          "junction is open at its arms, as a nanocone is at its base")
    return 0


def _cmd_supernetwork_knees(args):
    atoms = build_knee_supernetwork(
        net=args.net, circumference=args.circumference,
        arm_rows=args.arm_rows, bond=args.bond, vacuum=args.vacuum,
        relax=not args.no_relax,
    )
    atoms = _maybe_dope(atoms, args)
    _report_structure(atoms, *write_render_bundle(atoms, Path(args.out)))
    info = atoms.info
    lengths = info["cell_lengths"]
    print(f"  sheet       = {info['nodes']} nodes of {info['arms']} arms, "
          f"cell {lengths[0]:.1f} x {lengths[1]:.1f} A, chi = {info['euler']}")
    print(f"  struts      = {info['strut_length']:.1f} A of radius "
          f"{info['tube_radius']:.2f} A")
    print(f"  wall        = {dict(sorted(info['ring_counts'].items()))}, "
          f"sum(6-n) = {info['ring_deficit']:+d} against a budget of "
          f"{info['ring_budget']:+d}")
    verdict = ("none, which is what a saddle must have"
               if not info["pentagons"] else f"{info['pentagons']}")
    print(f"  pentagons   = {verdict}")
    print("  law         = summed over a graph, sum_v 6(2 - deg v) = "
          f"12(V - E) = {info['ring_budget']:+d} -- the same number "
          "SuperGraph.ring_budget reaches from chi = 2(V - E)")
    return 0


def _cmd_heptanene(args):
    """Print the geometry verdict, then try to build the smallest one."""
    from ..builders.heptanene import (
        admissible_geometries,
        angular_excess,
        atoms_per_handle,
        closed_surface_series,
        klein_quartic_map,
    )

    print("Can a trivalent net of nothing but heptagons exist?")
    print("  sum(6-n) = 6*chi, and every heptagon pays -1, so chi = -F/6:")
    for geometry in admissible_geometries(7):
        mark = "yes" if geometry.possible else "NO "
        print(f"    {geometry.name:11s} {mark}  -- {geometry.reason}")
    print("  The {p,3} test agrees: {6,3} is Euclidean at exactly 4 and")
    print("  {7,3} hyperbolic at 5. Hilbert's theorem then forbids a flat")
    print("  sheet, so heptanene is not a 2D material at any size.")
    print("\n  Smallest closed orientable surfaces that carry it:")
    print("    heptagons  atoms  bonds    chi  genus")
    for faces, vertices, edges, chi, genus in closed_surface_series(7, 3):
        print(f"    {faces:9d}  {vertices:5d}  {edges:5d}  {chi:+5d}  {genus:5d}")
    bonds, rings = klein_quartic_map()
    print(f"\n  The genus-3 member is the Klein quartic, built here from "
          f"PSL(2,7): {len(rings)} heptagons, "
          f"{len({a for b in bonds for a in b})} trivalent atoms, "
          f"{len(bonds)} bonds.")
    print(f"  Angular excess {angular_excess(7):.1f} deg per vertex -- LESS "
          "than the 36 deg C20 carries, and C20 exists, so the curvature")
    print(f"  is not the obstruction. Genus 3 gives only "
          f"{atoms_per_handle(2):.1f} atoms per handle, and the walls meet.")

    print("\nBuilding it...")
    try:
        atoms = build_heptanene(bond=args.bond, strict=not args.no_strict)
    except ValueError as exc:
        print(f"\nRefused, and the refusal IS the result:\n  {exc}")
        return 0
    _report_structure(atoms, *write_render_bundle(atoms, Path(args.out)))
    print(f"  cocycle     = {atoms.info['cocycle']}, cell "
          f"{atoms.info['cell']:.2f} A, genus {atoms.info['genus']}")
    print(f"  sp2         = {atoms.info['sp2']}")
    return 0


def _cmd_bamboo(args):
    atoms = build_bamboo_cnt(
        n=args.n, m=args.m, n_compartments=args.compartments,
        compartment_length=args.compartment_length,
        cup_pentagons=args.cup_pentagons, orientation=args.orientation,
        cup_clearance=args.cup_clearance, bond=args.bond, seed=args.seed,
    )
    _report_structure(atoms, *write_render_bundle(atoms, Path(args.out)))
    info = atoms.info
    print(f"  tube        = ({info['n']},{info['m']}), R "
          f"{info['tube_radius']:.2f} A, axial period "
          f"{info['axial_period']:.2f} A")
    # The lattice quantises the period, so the compartment is an output.
    print(f"  compartment = {info['compartment_length']:.2f} A achieved "
          f"for {info['compartment_length_requested']:.2f} asked "
          f"({info['n_compartments']} per cell)")
    print(f"  cups        = {info['n_cups']}, rim R "
          f"{info['cup_rim_radius']:.2f} A, {info['cup_orientation']}, "
          f"held at a van der Waals contact and NOT bonded to the wall")
    return 0


def _cmd_beads(args):
    atoms = build_bead_chain(
        layout=args.layout, count=args.count, bead_radius=args.bead_radius,
        neck_radius=args.neck_radius, spacing=args.spacing, arms=args.arms,
        zigzag_angle=args.zigzag_angle, zigzag_leg=args.zigzag_leg,
        blend=args.blend, bond=args.bond, roughness=args.roughness,
        seed=args.seed,
    )
    _report_structure(atoms, *write_render_bundle(atoms, Path(args.out)))
    info = atoms.info
    print(f"  beads       = {info['bead_count']} of R "
          f"{info['bead_radius']:.1f} A, {info['neck_count']} neck(s) of R "
          f"{info['neck_radius']:.1f} A at {info['spacing']:.1f} A spacing")
    # The graph fixes the budget before anything is meshed, so printing
    # both is printing a prediction beside its test.
    print(f"  rings       = sum(6-n) = {info['euler'] * 6:+d} measured "
          f"against {info['ring_budget']:+d} from the graph's topology "
          f"({'a tree, so sphere-like' if info['ring_budget'] else 'closed, so toroidal'})")
    return 0


def _cmd_supernetwork(args):
    atoms = build_supernetwork(
        graph=args.graph, scale=args.scale, tube_radius=args.tube_radius,
        blend=args.blend, bond=args.bond, grid_resolution=args.grid,
        remesh_iterations=args.remesh_iterations,
        anneal_sweeps=args.anneal_sweeps, roughness=args.roughness,
        seed=args.seed,
    )
    atoms = _maybe_dope(atoms, args)
    _report_structure(atoms, *write_render_bundle(atoms, Path(args.out)))
    info = atoms.info
    print(f"  net         = {info['network_kind']}, {info['n_nodes']} "
          f"vertex/vertices and {info['n_struts']} strut(s) per cell, "
          f"{info['node_coordination']}-coordinate")
    print(f"  tubes       = R {info['tube_radius']:.1f} A, struts "
          f"{info['strut_length']:.1f} A long")
    # The skeleton fixes the ring budget before anything is meshed, so
    # printing both is printing a prediction beside its test.
    print(f"  rings       = sum(6-n) = {info['euler'] * 6:+d} measured "
          f"against {info['ring_budget']:+d} from the graph's own topology")
    if info.get("note"):
        print(f"  note        = {info['note']}")
    return 0


def _cmd_schwarzite(args):
    atoms = build_schwarzite(
        kind=args.kind, cell=args.cell,
        thickness=args.thickness, bond=args.bond, grid_resolution=args.grid,
        remesh_iterations=args.remesh_iterations,
        anneal_sweeps=args.anneal_sweeps, roughness=args.roughness,
        seed=args.seed, goldberg=args.goldberg,
    )
    atoms = _maybe_dope(atoms, args)
    _report_structure(atoms, *write_render_bundle(atoms, Path(args.out)))
    return 0


def _cmd_mwcnt(args):
    atoms = build_multiwall_cnt(
        n_shells=args.shells, inner_freq=args.inner_freq,
        freq_step=args.freq_step, n_body_rings=args.rings,
        bond=args.bond, roughness=args.roughness, seed=args.seed,
    )
    atoms = _maybe_dope(atoms, args)
    _report_structure(atoms, *write_render_bundle(atoms, Path(args.out)))
    print(f"  shells      = {args.shells}, wall spacing "
          f"{atoms.info['wall_spacing']:.2f} A, closest approach "
          f"{atoms.info['geometry']['min_wall_separation']:.2f} A")
    return 0


def _cmd_bundle(args):
    atoms = build_bundle(
        n_rings_across=args.shells, freq=args.freq, n_body_rings=args.rings,
        gap=args.gap, bond=args.bond, roughness=args.roughness, seed=args.seed,
    )
    atoms = _maybe_dope(atoms, args)
    _report_structure(atoms, *write_render_bundle(atoms, Path(args.out)))
    print(f"  tubes       = {atoms.info['n_tubes']}, lattice "
          f"{atoms.info['lattice_constant']:.1f} A, closest approach "
          f"{atoms.info['geometry']['min_wall_separation']:.2f} A")
    return 0


def _cmd_coil_periodic(args):
    atoms = build_periodic_coil(
        coil_radius=args.coil_radius, pitch=args.pitch,
        tube_radius=args.tube_radius, bond=args.bond,
        sides=args.sides,
        handedness=-1 if args.handedness == "left" else 1,
        vacuum=args.vacuum, resolution=args.resolution,
        remesh_iterations=args.remesh_iterations,
        anneal_sweeps=args.anneal_sweeps, seed=args.seed,
    )
    atoms = _maybe_dope(atoms, args)
    _report_structure(atoms, *write_render_bundle(atoms, Path(args.out)))
    cell = atoms.cell
    print(f"periodic cell  {cell[0][0]:.1f} x {cell[1][1]:.1f} x "
          f"{cell[2][2]:.1f} A, periodic along z only")
    print(f"mesh genus     {atoms.info['mesh_genus']} (one turn is a torus)")
    info = atoms.info
    shape = (f"polygon, {info['sides']} sides" if info.get("sides")
             else "smooth helix")
    print(f"centreline     {shape}")
    # The one structural claim about a coil that can be checked on a
    # finished model without running anything: the surface is torus-like,
    # so Gaussian curvature is positive on the outer equator and negative
    # on the inner one -- pentagons belong outside, heptagons inside, and
    # both papers say it in those words. Recorded since the coil work and
    # never printed until now.
    check = info.get("curvature_check")
    if check:
        print(f"disclinations  {check['pentagons_outside']}/"
              f"{check['pentagons']} pentagon(s) on the outside, "
              f"{check['heptagons_inside']}/{check['heptagons']} "
              "heptagon(s) on the inside")
        wrong = ((check["pentagons"] - check["pentagons_outside"])
                 + (check["heptagons"] - check["heptagons_inside"]))
        if wrong:
            print(f"               {wrong} on the wrong side: defects of "
                  "the model, reported rather than rounded away")
    ratio = info.get("diameter_ratio")
    if ratio is not None:
        low, high = PERIODIC_COIL_RATIO
        verdict = ("in the single-wall band" if low <= ratio <= high
                   else "outside the single-wall band")
        print(f"D/d            {ratio:.2f} ({verdict} {low}-{high}; "
              "Popovic finds ~3.5 and Liu's Table 2 gives 3.53-3.88 for "
              "the (5,5) through (8,8))")
    return 0


def _cmd_coil(args):
    atoms = build_coil(
        coil_radius=args.coil_radius, pitch=args.pitch, turns=args.turns,
        tube_radius=args.tube_radius, bond=args.bond,
        handedness=-1 if args.handedness == "left" else 1, taper=args.taper,
        remesh_iterations=args.remesh_iterations,
        anneal_sweeps=args.anneal_sweeps, roughness=args.roughness,
        pin_ends=args.pin_ends, seed=args.seed,
    )
    atoms = _maybe_dope(atoms, args)
    _report_structure(atoms, *write_render_bundle(atoms, Path(args.out)))
    achieved_pitch = atoms.info["achieved_pitch"]
    # Pitch is only measurable above one full turn (see swept._measure_coil).
    pitch_text = (
        "n/a (needs more than one turn to measure)" if math.isnan(achieved_pitch)
        else f"{achieved_pitch:.1f} A"
    )
    print(f"  coil        = R {atoms.info['achieved_coil_radius']:.1f} A, pitch "
          f"{pitch_text} (asked R {args.coil_radius:.0f}, pitch {args.pitch:.0f})")
    return 0


def _cmd_fullerene(args):
    atoms = build_fullerene(
        freq=args.freq, family=args.family, bond=args.bond,
        roughness=args.roughness, seed=args.seed,
    )
    atoms = _maybe_dope(atoms, args)
    _report_structure(atoms, *write_render_bundle(atoms, Path(args.out)))
    print(f"  cage        = {atoms.info['formula']}, radius "
          f"{atoms.info['radius']:.2f} A")
    return 0


def _cmd_onion(args):
    atoms = build_nano_onion(
        n_shells=args.shells, inner_freq=args.inner_freq,
        freq_step=args.freq_step, family=args.family, bond=args.bond,
        roughness=args.roughness, seed=args.seed,
    )
    atoms = _maybe_dope(atoms, args)
    _report_structure(atoms, *write_render_bundle(atoms, Path(args.out)))
    g = atoms.info["geometry"]
    print(f"  onion       = {atoms.info['formula']}")
    print(f"  shells      = {atoms.info['n_shells']}, radii "
          f"{[round(r, 2) for r in atoms.info['shell_radii']]} A")
    print(f"  spacing     = {atoms.info['shell_spacing']:.2f} A "
          f"(closest approach {g['min_wall_separation']:.2f} A; graphite is 3.4)")
    return 0


def _report_cell(atoms) -> None:
    """Print the cell, and whether it is big enough to be trusted.

    The lattice alone does not answer the question a person is asking,
    which is "can I run this?". The nearest approach across vacuum does,
    so both are printed together.
    """
    report = cell_report(atoms)
    a, b, c = report["lengths"]
    alpha, beta, gamma = report["angles"]
    print(f"  cell        = {a:.3f} x {b:.3f} x {c:.3f} A, "
          f"angles {alpha:.1f}/{beta:.1f}/{gamma:.1f} deg")
    print(f"  periodicity = {report['periodicity']}, pbc {report['pbc']}, "
          f"volume {report['volume']:.0f} A^3")
    if report["density"] is not None:
        print(f"  density     = {report['density']:.3f} g/cm3")
    separation = report["image_separation"]
    if separation is None:
        print("  images      = no vacuum direction — a bulk crystal, so there "
              "is nothing to converge")
    else:
        limit = "" if report["converged"] else \
            f"  — below {MIN_IMAGE_SEPARATION:.0f} A, images will interact"
        shown = f">= {separation:.1f}" if separation >= 20.0 else f"{separation:.2f}"
        print(f"  images      = {shown} A apart across vacuum{limit}")
    if report["atoms_outside"]:
        print(f"  WARNING     : {report['atoms_outside']} atoms lie outside "
              "the cell")


def _cmd_unitcell(args):
    """Convert an existing structure file into a periodic unit cell."""
    atoms = ase_io.read(args.path)
    before = describe_periodicity(atoms)
    converted = to_unit_cell(atoms, vacuum=args.vacuum)
    out = Path(args.out)
    written = [write_cif(converted, out.with_suffix(".cif"))]
    if args.format in ("qe", "both"):
        write_qe_input(converted, out.parent / f"{out.name}_qe",
                       settings=QESettings(calculation=args.calculation),
                       force=args.force)
        written.append(out.parent / f"{out.name}_qe")
    if args.format in ("lammps", "both"):
        write_lammps(converted, out.parent / f"{out.name}_lammps",
                     force=args.force)
        written.append(out.parent / f"{out.name}_lammps")
    print(f"Read {args.path} ({before}) -> unit cell")
    for path in written:
        print(f"Wrote {path}")
    _report_cell(converted)
    return 0


def _parse_vary(raw: list[str] | None) -> dict:
    """Parse repeated ``--vary name=v1,v2,v3`` flags.

    Values are typed by trying int, then float, then leaving them as
    text -- so ``--vary freq=2,3`` sweeps integers and
    ``--vary kind=Y,X`` sweeps strings, without the user having to
    declare which is which.
    """
    out: dict[str, list] = {}
    for item in raw or []:
        if "=" not in item:
            raise SystemExit(
                f"--vary expects name=v1,v2,...; got {item!r}."
            )
        name, _, values = item.partition("=")
        parsed = []
        for piece in values.split(","):
            piece = piece.strip()
            if not piece:
                continue
            for cast in (int, float):
                try:
                    parsed.append(cast(piece))
                    break
                except ValueError:
                    continue
            else:
                parsed.append(piece)
        if not parsed:
            raise SystemExit(f"--vary {name} has no values.")
        out[name.strip()] = parsed
    return out


def _parse_fixed(raw: list[str] | None) -> dict:
    """Parse repeated ``--set name=value`` flags, typed the same way."""
    single = {}
    for item in raw or []:
        name, _, value = item.partition("=")
        parsed = _parse_vary([f"{name}={value}"])
        single[name.strip()] = parsed[name.strip()][0]
    return single


def _cmd_sweep(args):
    """Build a parameter sweep of any mode and write a dataset."""
    from ..workflows import describe_sweep, sweep_jobs, write_dataset
    from ..workflows.ml_dataset import write_ml_dataset

    vary = _parse_vary(args.vary)
    base = _parse_fixed(args.set)
    try:
        summary = describe_sweep(args.mode, base, vary)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None

    print(f"{summary['n_structures']} structures of mode {args.mode!r} "
          f"({summary['family']})")
    print(f"  atoms       = {summary['atoms_min']}–{summary['atoms_max']} each, "
          f"{summary['atoms_total']} in total")
    if args.dry_run:
        for name in summary["names"]:
            print(f"  {name}")
        print("Dry run: nothing built.")
        return 0

    jobs = sweep_jobs(
        args.mode, base, vary,
        dopant=args.dopant, dopant_conc=args.dopant_conc,
        dopant_site=args.dopant_site, seed=args.seed, export=args.format,
    )
    root = Path(args.out)
    if args.dataset:
        manifest = write_ml_dataset(jobs, root)
        print(f"Wrote {manifest} and {root / 'features.csv'}")
    else:
        metadata = write_dataset(jobs, root)
        print(f"Wrote {metadata}")
    return 0


def _cmd_analyse(args):
    """Report everything recoverable from a structure file.

    Deliberately more than `validate`, which answers only "would this
    export". This answers "what *is* this", which is the question a file
    from somewhere else actually raises -- and it keeps what the file
    recorded apart from what was measured and what was inferred, because
    "pentagons: 12" reads the same whether a builder placed them or a
    distance cutoff guessed them.
    """
    from ..analyse import analyse, format_report, read_structure

    try:
        atoms = read_structure(args.path, index=args.frame)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None

    result = analyse(atoms, tolerance=args.tolerance,
                     max_ring_size=args.max_ring)
    if args.json:
        target = Path(args.json)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=2, default=str))
        print(f"Wrote {target}")
    print(format_report(result, Path(args.path).name))
    _remember(atoms)
    return 0 if result["validation"]["ok"] else 1


def _item_for(items, token: str):
    """Resolve ``--translate``'s item selector to an :class:`scene.Item`.

    Either a label or a 1-based position on the command line, because
    both are what a person has in front of them -- the labels they just
    typed and the order they typed the files in. The *stored* item index
    is 0-based, since that is what ``--colour-by structure`` uses and
    what the sidecar records; the off-by-one is converted here rather
    than exposed, and the error message says which indices exist.
    """
    for item in items:
        if item.label == token:
            return item
    try:
        position = int(token)
    except ValueError:
        labels = ", ".join(item.label for item in items) or "(none)"
        raise SystemExit(
            f"--translate/--rotate/--scale: no item {token!r}. "
            f"Labels: {labels}; or a position 1-{len(items)}."
        ) from None
    if not 1 <= position <= len(items):
        raise SystemExit(
            f"--translate/--rotate/--scale: item {position} is out of range "
            f"1-{len(items)}."
        )
    return items[position - 1]


def _parse_item_spec(spec: str, count: int) -> tuple[str, list[float]]:
    """Split ``ITEM:V1,V2,...`` into its selector and its numbers."""
    if ":" not in spec:
        raise SystemExit(
            f"expected ITEM:{','.join('V' * 1 for _ in range(count))} "
            f"(e.g. 2:10,0,0), got {spec!r}."
        )
    token, _, values = spec.partition(":")
    try:
        numbers = [float(value) for value in values.split(",")]
    except ValueError:
        raise SystemExit(f"non-numeric value in {spec!r}.") from None
    if len(numbers) != count:
        raise SystemExit(
            f"{spec!r}: expected {count} number(s) after the colon, "
            f"got {len(numbers)}."
        )
    return token, numbers


def _cmd_scene(args):
    """Compose several finished structures into one illustration.

    Deliberately not a builder. What comes out is an **illustration, not
    a structure**: the items are placed where they look right, not where
    anything relaxed them to, so it is marked ``is_illustration`` and no
    validation, export or unit cell is offered for it. The bonds and
    rings are the items' own, re-indexed -- never re-guessed, which on
    two structures sitting 4 Å apart would invent bonds between them.
    """
    from .. import scene as scene_mod

    if args.list_layouts:
        for name, description in scene_mod.describe_layouts().items():
            print(f"{name:10s} {description}")
        return 0
    if not args.paths:
        raise SystemExit("scene: give at least one structure file.")
    if args.label and len(args.label) != len(args.paths):
        raise SystemExit(
            f"scene: {len(args.label)} --label(s) for {len(args.paths)} "
            "file(s); give one per file or none at all."
        )

    try:
        items = scene_mod.items_from_files(args.paths, labels=args.label)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None

    if args.layout != "none":
        items = scene_mod.arrange(items, layout=args.layout, gap=args.gap,
                                  axis=args.axis, columns=args.columns)

    # Applied after the layout, so a nudge is relative to the arrangement
    # rather than fighting it.
    for spec in args.translate or []:
        token, (dx, dy, dz) = _parse_item_spec(spec, 3)
        item = _item_for(items, token)
        tx, ty, tz = item.translation
        item.translation = (tx + dx, ty + dy, tz + dz)
    for spec in args.rotate or []:
        token, angles = _parse_item_spec(spec, 3)
        _item_for(items, token).rotation = tuple(angles)
    for spec in args.scale or []:
        token, (factor,) = _parse_item_spec(spec, 1)
        _item_for(items, token).scale = factor

    if not args.out:
        raise SystemExit("scene: --out is required (a path without an "
                         "extension).")
    atoms, report = scene_mod.compose(items, vacuum=args.vacuum)
    paths = scene_mod.write_scene(atoms, Path(args.out), report)
    for path in paths.values():
        print(f"Wrote {path}")
    print(f"  items       = {len(items)}")
    print(f"  n_atoms     = {len(atoms)}")
    print(f"  bonds/rings = {report.bonds} / {report.rings}")
    for a, b, distance in report.clearances:
        label_a = items[a].label or f"item {a + 1}"
        label_b = items[b].label or f"item {b + 1}"
        print(f"  clearance   = {distance:6.2f} A   {label_a} - {label_b}")
    for warning in report.warnings:
        print(f"  ! {warning}")
    # No _remember: a composition is not a structure, so --unit-cell on
    # one would write a cell around an arrangement nobody relaxed.
    return 0


def _cmd_render(args):
    """Hand a render bundle to Blender.

    The pipeline was reachable only from the GUI's button, which is the
    wrong place for it to live: a figure is usually wanted from the same
    script that built the structure, and a style is worth comparing
    across several structures in a loop.
    """
    from .. import render as render_support

    if args.list_effects:
        print(render_support.effect_catalogue().describe_effects())
        return 0
    if args.list_finishes:
        print(render_support.style_catalogue().describe_finishes())
        return 0
    if args.list_styles or args.list_colour_modes:
        # styles.py is package data rather than a subpackage -- its
        # siblings import bpy -- so it is reached by path. It imports no
        # bpy itself, which is what makes printing the catalogue possible
        # without Blender installed at all.
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))
        import styles as style_defs

        if args.list_styles:
            for name in style_defs.list_styles():
                style = style_defs.get_style(name)
                print(f"{name}")
                print(f"    {style.description}")
                carried = ", ".join(spec.kind for spec in style.effects)
                print(f"    background {style.background.kind}, "
                      f"colours by {style.default_colour_by}, "
                      f"{style.engine} at {style.samples} samples"
                      + (f", effects: {carried}" if carried else ""))
        if args.list_colour_modes:
            print("Colour modes (--colour-by):")
            for mode in style_defs.COLOUR_MODES:
                print(f"    {mode}")
            print("Backgrounds (--background):")
            for kind in style_defs.BACKGROUNDS:
                print(f"    {kind}")
        return 0

    if not args.xyz:
        raise SystemExit("render: give the .xyz of a render bundle.")
    xyz = Path(args.xyz)
    if not xyz.exists():
        raise SystemExit(f"render: {xyz} does not exist.")
    # The sidecar carries the real bonds, the ring sizes and, for a
    # composition, which item each atom came from. Without it bonds are
    # guessed from a distance cutoff, which on a composition would draw
    # bonds between separate structures -- so it is looked for beside the
    # .xyz rather than left to the caller to remember.
    sidecar = Path(args.json) if args.json else xyz.with_suffix(".json")
    if not sidecar.exists():
        print(f"note: no sidecar at {sidecar}; bonds will be guessed from "
              "distance and ring/structure colouring will be unavailable.")
        sidecar = None

    out = Path(args.out) if args.out else xyz.with_suffix(".png")
    try:
        cmd = render_support.render_command(
            xyz, out, json_path=sidecar, style=args.style, mode=args.mode,
            colour_by=args.colour_by, background=args.background,
            finish=args.finish, model=args.model, detail=args.detail,
            seams=args.seams,
            engine=args.engine,
            floor=args.floor,
            resolution=tuple(args.resolution), quality=args.quality,
            bond_finish=args.bond_finish, bond_colour=args.bond_colour,
            samples=args.samples, atom_scale=args.atom_scale,
            bond_scale=args.bond_scale,
            transparent=args.transparent_background,
            save_blend=args.save_blend, render=args.render,
            blender=args.blender, interactive=args.open,
            view=args.view, camera_fill=args.camera_fill, lens=args.lens,
            effects=args.effects, style_effects=args.style_effects,
        )
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from None

    if args.print_command:
        print(" ".join(cmd))
        return 0

    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"Running: {' '.join(cmd)}")
    # No timeout: a Cycles render at 512 samples legitimately takes
    # longer than any number that could be guessed here, and killing a
    # nearly-finished one would be the worst available outcome.
    completed = subprocess.run(cmd, check=False)
    if completed.returncode != 0:
        print("Blender exited non-zero; see its output above.",
              file=sys.stderr)
        return completed.returncode
    if args.render and not out.exists():
        print(f"Blender succeeded but {out} was not written.", file=sys.stderr)
        return 1
    return 0


def _cmd_validate(args):
    atoms = ase_io.read(args.path)
    report = run_basic_checks(atoms)
    print(report.summary())
    return 0 if report.ok else 1


def _format_relax_report(report: dict) -> str:
    """The before/after table `nanocarbon relax` prints.

    Bonds and angles side by side, because the point of this relaxation
    is that both move and only reading both says whether it worked: a
    structure can reach graphitic bond lengths while folding through
    itself, which is the failure the angle term exists to stop.
    """
    before, after = report["before"], report["after"]
    lines = [
        f"{report['bonds']} bonds ({report['bond_source']}), "
        f"{report['angles']} angles at {report['equilibrium']:.3f} Å",
        "",
        f"{'':<18}{'before':>22}{'after':>22}",
        f"{'bond length (Å)':<18}"
        f"{before['bond_min']:>7.3f}–{before['bond_max']:<7.3f}"
        f"{before['bond_mean']:>7.3f}"
        f"{after['bond_min']:>7.3f}–{after['bond_max']:<7.3f}"
        f"{after['bond_mean']:>7.3f}",
        f"{'angle (deg)':<18}"
        f"{before['angle_min']:>7.1f}–{before['angle_max']:<7.1f}"
        f"{before['angle_mean']:>7.1f}"
        f"{after['angle_min']:>7.1f}–{after['angle_max']:<7.1f}"
        f"{after['angle_mean']:>7.1f}",
        f"{'contacts < 2 Å':<18}{before['n_close_contacts']:>22d}"
        f"{after['n_close_contacts']:>22d}",
        "",
        f"largest single atom move: {report['largest_move']:.3f} Å",
    ]
    if report["angles_without_target"]:
        lines.append(
            f"{report['angles_without_target']} angles had no ideal target "
            "for their coordination and were left to the repulsion.")
    for warning in report["warnings"]:
        lines.append(f"WARNING: {warning}")
    return "\n".join(lines)


def _cmd_relax(args):
    """Clean an existing structure's geometry with the valence field."""
    from ..analyse import read_structure
    from ..relax import relax_structure

    try:
        atoms = read_structure(args.path)
    except (ValueError, OSError) as exc:
        print(f"Could not read {args.path}: {exc}", file=sys.stderr)
        return 1
    print(f"{args.path}: {len(atoms)} atoms")
    try:
        relax_structure(
            atoms,
            equilibrium=args.bond,
            k_bond=args.k_bond,
            k_angle=args.k_angle,
            k_repel=args.k_repel,
            repel_cutoff=args.repel_cutoff,
            outer_cycles=args.cycles,
            max_iterations=args.iterations,
            tolerance=args.tolerance,
        )
    except ValueError as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return 1
    print()
    print(_format_relax_report(atoms.info["valence_relax"]))
    out = Path(args.out) if args.out else Path(args.path).with_name(
        Path(args.path).stem + "_relaxed.xyz")
    out.parent.mkdir(parents=True, exist_ok=True)
    # The bond list is what made the relaxation meaningful and extxyz
    # cannot carry one of this size in its comment line -- it is what
    # breaks ASE's own reader. So the topology is dropped on the way out
    # and `relax` says so rather than writing a file that will not
    # reopen.
    written = dict(atoms.info)
    atoms.info.clear()
    ase_io.write(str(out), atoms)
    atoms.info.update(written)
    print(f"\nWrote {out}")
    if "bonds" in written:
        print("The bond list is NOT in that file: a list this long in an "
              "extxyz comment line is what breaks ASE's own reader. Rerun "
              "this command on the output and the bonds are guessed again "
              "from the distances, which on relaxed geometry is reliable.")
    return 0


def _cmd_relax_request(args):
    """Write a nanocarbon-dft/1 folder asking an external code to relax."""
    from ..analyse import read_structure
    from ..exports import write_relaxation_request

    try:
        atoms = read_structure(args.path)
    except (ValueError, OSError) as exc:
        print(f"Could not read {args.path}: {exc}", file=sys.stderr)
        return 1
    try:
        settings = json.loads(args.settings) if args.settings else None
    except json.JSONDecodeError as exc:
        print(f"--settings is not valid JSON: {exc}", file=sys.stderr)
        return 1
    try:
        folder = write_relaxation_request(
            atoms, args.folder, name=args.name, code=args.code,
            settings=settings, fmax=args.fmax, steps=args.steps,
            reason=args.reason,
        )
    except ValueError as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return 1
    print(f"{args.path}: {len(atoms)} atoms -> {folder}")
    print(f"Code: {args.code}, fmax {args.fmax} eV/Å, up to {args.steps} steps.")
    print("This writes the request only; run it with whatever drives the "
          "nanocarbon-dft/1 format on the machine that has the code.")
    return 0


def _cmd_groups(args):
    """Print the functional-group library and what each can become."""
    del args
    print("Groups are attached on top of a surface, not substituted into it,\n"
          "so they apply to carbon and to a dichalcogenide alike. On an MX2\n"
          "they go on the chalcogen: the metal is buried between the two\n"
          "chalcogen planes and nothing can reach it.\n")
    for name in sorted(GROUPS):
        print(describe(GROUPS[name], "C"))
        swaps = {element: viable_swaps(element)
                 for element in GROUPS[name].elements()}
        offered = ", ".join(f"{element} to {'/'.join(options)}"
                            for element, options in swaps.items() if options)
        if offered:
            print(f"      --graft-swap: {offered}")
        print()
    print("A swap rebuilds the bond lengths rather than reusing the old ones,\n"
          "which is why --graft hydroxyl --graft-swap O:S gives a real thiol\n"
          "with a 1.81 Å C-S bond and not a sulphur sitting at oxygen's 1.42.\n"
          "Only same-valence swaps are offered: an -OH whose oxygen became\n"
          "nitrogen would be a group with a missing bond, not a variant.")
    return 0


def _cmd_dopants(args):
    """Print the dopant table, grouped by how the lattice takes them."""
    del args
    print("Host is always carbon; these substitute into it.\n")
    print(f"Interface range: {MIN_DOPING_FRACTION:.0%}-{MAX_DOPING_FRACTION:.0%}. "
          "Per-element ceilings below are where the placement stops\n"
          "describing a real material — past them you get a warning, "
          "not a refusal.\n")
    headings = {
        "planar": "PLANAR — fits the sp2 lattice, sheet stays flat",
        "puckered": "PUCKERED — substitutes but pulls its site out of plane; "
                    "relax before use",
        "vacancy": "VACANCY — single-atom sites; belong in a vacancy, usually "
                   "with N around them",
    }
    for site, heading in headings.items():
        members = [c for c in DOPANT_CHEMISTRY.values() if c.site == site]
        if not members:
            continue
        print(heading)
        for chem in members:
            print(f"  {chem.symbol:<3s} up to {chem.max_fraction:>4.0%}  "
                  f"r={chem.radius:.2f} Å ({chem.size_mismatch:+.0%} vs C)")
            print(f"      {chem.note}")
        print()
    print("Placement: " + ", ".join(DOPANT_SITES) + ".")
    print("  A ring-selected site needs a builder that records rings, and")
    print("  counts its fraction against THAT ring's sites. Which size is")
    print("  the interesting one follows the sign of the curvature: a")
    print("  fullerene or a capped tube does its chemistry on the")
    print("  pentagons; a saddle -- schwarzite, junction, knee")
    print("  supernetwork -- has none at all, and does it on the heptagons.")
    return 0


def _add_lattice_edit_arguments(p):
    """The defect and corrugation flags the two lattice builders share.

    Same spelling as ``cnt-cap``'s, because they mean the same thing: the
    only difference is that a meshed builder edits its mesh and these edit
    the finished lattice.
    """
    p.add_argument(
        "--defect", action="append", default=[],
        help="Repeatable. 'stone_wales[:N]' (5-7-7-5 pairs) or "
             "'divacancy[:N]' (5-8-5 octagon), e.g. --defect stone_wales:2.",
    )
    p.add_argument("--roughness", type=float, default=0.0,
                   help="RMS out-of-plane corrugation (Å) for a CVD-grown "
                        "rather than ideal wall; 0.1-0.3 is realistic.")


def _add_common(p):
    p.add_argument("--out", required=True, help="Output directory.")
    p.add_argument("--format", choices=["qe", "lammps", "both"], default="qe")
    p.add_argument("--calculation", default="scf",
                   choices=["scf", "relax", "vc-relax", "nscf", "bands"])
    p.add_argument("--bond", type=float, default=1.42, help="C-C bond length (Å).")
    p.add_argument("--vacuum", type=float, default=15.0, help="Vacuum padding (Å).")
    _add_doping_arguments(p)
    p.add_argument("--vacancies", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true",
                   help="Export even if validation reports errors.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nanocarbon",
                                     description="Generate and export nanocarbon structures.")
    sub = parser.add_subparsers(dest="command", required=True)

    cnt = sub.add_parser("cnt", help="Build a single-wall CNT.")
    cnt.add_argument("--n", type=int, required=True)
    cnt.add_argument("--m", type=int, required=True)
    cnt.add_argument("--length", type=float, default=10.0, help="Target length (Å).")
    _add_lattice_edit_arguments(cnt)
    _add_common(cnt)
    cnt.set_defaults(func=_cmd_cnt)

    gr = sub.add_parser("graphene", help="Build a graphene supercell.")
    gr.add_argument("--nx", type=int, default=2)
    gr.add_argument("--ny", type=int, default=2)
    _add_common(gr)
    gr.set_defaults(func=_cmd_graphene)

    rb = sub.add_parser("ribbon", help="Build a graphene nanoribbon.")
    rb.add_argument("--width", type=int, required=True)
    rb.add_argument("--length", type=int, required=True)
    rb.add_argument("--edge", choices=["armchair", "zigzag"], default="zigzag")
    rb.add_argument("--passivate", action="store_true")
    rb.add_argument("--shape", default="straight",
                    choices=["straight", "arc", "s_curve", "zigzag", "helix",
                             "random"],
                    help="Sweep the ribbon onto a centreline. Anything but "
                         "'straight' makes it FINITE: a bent ribbon has no "
                         "translational period, so the periodicity is "
                         "dropped and the bonds recomputed rather than "
                         "carried across a seam that no longer exists.")
    rb.add_argument("--shape-turns", dest="shape_turns", type=float,
                    default=1.0,
                    help="Periods of a repeating shape ('zigzag', 'helix').")
    rb.add_argument("--waviness", type=float, default=1.0,
                    help="0-1 scale on the excursion.")
    rb.add_argument("--bend-plane", dest="bend_plane",
                    default="out_of_plane", choices=list(BEND_PLANES),
                    help="'out_of_plane' curls the sheet like paper, which "
                         "is an ISOMETRY: measured, bonds stay "
                         "1.4197-1.4200 A and no strain budget is applied "
                         "(that last 2 parts in 10,000 is the frame "
                         "interpolation, not strain), so the "
                         "fold is limited only by the sheet meeting itself "
                         "(3.4 A, the graphitic contact). 'in_plane' bends "
                         "it the hard way and is trimmed to --max-strain. "
                         "Same ribbon, same path: 15.6 A of Z out of plane "
                         "against 2.5 A in it.")
    rb.add_argument("--max-strain", dest="max_strain", type=float,
                    default=0.08,
                    help="Outer-edge strain budget, used only by "
                         "'in_plane'.")
    _add_lattice_edit_arguments(rb)
    _add_common(rb)
    rb.set_defaults(func=_cmd_ribbon)

    nc = sub.add_parser("nanocoil", help="Build a helical carbon nanocoil.")
    nc.add_argument("--n", type=int, default=6)
    nc.add_argument("--m", type=int, default=6)
    nc.add_argument("--coil-radius", type=float, default=25.0,
                    help="Helix radius in Å (default 25).")
    nc.add_argument("--pitch", type=float, default=12.0,
                    help="Vertical advance per turn in Å (default 12).")
    nc.add_argument("--turns", type=float, default=1.0,
                    help="Number of helical turns (default 1).")
    nc.add_argument("--sw-density", type=float, default=0.0,
                    help="Stone-Wales defect density on outer wall (0-0.02).")
    _add_common(nc)
    nc.set_defaults(func=_cmd_nanocoil)

    fm = sub.add_parser("foam", help="Build a 3D carbon foam.")
    fm.add_argument("--box", type=float, default=30.0)
    fm.add_argument("--flakes", type=int, default=20)
    fm.add_argument("--radius", type=float, default=4.0)
    fm.add_argument("--seed", type=int, default=0)
    fm.add_argument("--out", required=True)
    fm.add_argument("--format", choices=["qe", "lammps", "both"], default="lammps")
    fm.add_argument("--calculation", default="relax",
                    choices=["scf", "relax", "vc-relax"])
    fm.add_argument("--force", action="store_true")
    fm.set_defaults(func=_cmd_foam)

    cc = sub.add_parser(
        "cnt-cap",
        help="Build a fully capped/defected CNT; export XYZ + Blender render bundle.",
    )
    cc.add_argument("--rings", type=int, default=8,
                    help="Body lattice rings (controls length, default 8).")
    cc.add_argument("--freq", type=int, default=3,
                    help="Geodesic subdivision frequency; sets the diameter "
                         "(radius ~= 1.96 x freq A). Default 3.")
    cc.add_argument("--target-radius", type=float, default=None,
                    help="Pick --freq automatically for this radius (Å). The lattice "
                         "quantises the radius, so the value obtained may differ by ~1 Å.")
    cc.add_argument("--bond", type=float, default=1.42, help="C-C bond length (Å).")
    cc.add_argument("--bend-angle", type=float, default=0.0,
                    help="Total elastic bend of the body, in radians (0 = "
                         "straight). How far this tube can bend is set by its "
                         "wall strain, r_tube * angle / length, not by a fixed "
                         "cap: a long thin tube takes 150 deg, a short fat one "
                         "tears before 57.")
    cc.add_argument("--shape", default="straight",
                    choices=["straight", "arc", "s_curve", "zigzag", "helix",
                             "random"],
                    help="Centreline the tube is swept along (default "
                         "straight). 'zigzag' is a Z path, with "
                         "--helix-turns giving its periods; it is gentle by "
                         "necessity -- the strain budget caps a swept tube's "
                         "Z at a few per cent of its length, measured 8.2% "
                         "at one period and 1.8% at two.")
    cc.add_argument("--waviness", type=float, default=0.7,
                    help="0-1: how far the centreline wanders before the strain "
                         "budget trims it (default 0.7).")
    cc.add_argument("--max-strain", type=float, default=0.08,
                    help="Outer-wall strain budget (default 0.08 = physical). "
                         "Up to ~0.15 stays intact for artwork; beyond that bonds "
                         "stretch out of the sp2 range.")
    cc.add_argument("--shape-points", type=int, default=9,
                    help="Centreline control points: more = more wiggles (default 9).")
    cc.add_argument("--helix-turns", type=float, default=1.5,
                    help="Turns, for --shape helix (default 1.5).")
    cc.add_argument("--helix-radius", type=float, default=None,
                    help="Coil radius (Å) for --shape helix. Given explicitly, "
                         "the coil is built to this dimension and the tube is "
                         "made long enough to complete the turns; a tight coil "
                         "warns about strain rather than being silently trimmed.")
    cc.add_argument("--helix-pitch", type=float, default=None,
                    help="Axial rise per turn (Å) for --shape helix. Requires "
                         "--helix-radius.")
    cc.add_argument("--helix-handedness", choices=["right", "left"], default="right",
                    help="Coil chirality (default right).")
    cc.add_argument("--helix-taper", type=float, default=1.0,
                    help="Ratio of final to initial coil radius: 1.0 is a "
                         "cylindrical coil, <1 a conical spring (default 1.0).")
    cc.add_argument(
        "--defect", action="append", default=[],
        help="Repeatable. 'stone_wales[:N]' (5-7-7-5 pairs) or "
             "'divacancy[:N]' (5-8-5 octagon), e.g. --defect stone_wales:2.",
    )
    cc.add_argument("--relax-iterations", type=int, default=3000,
                    help="L-BFGS iterations per relaxation cycle.")
    cc.add_argument("--roughness", type=float, default=0.0,
                    help="RMS out-of-plane corrugation (Å) for a CVD-grown "
                         "rather than ideal wall; 0.1-0.3 is realistic.")
    _add_doping_arguments(
        cc, seed_help="RNG seed for defect placement, roughness and doping.")
    cc.add_argument("--out", required=True,
                    help="Output path without extension (.xyz and .json are appended).")
    cc.set_defaults(func=_cmd_cnt_cap)

    jn = sub.add_parser(
        "junction",
        help="Build a capped L/T/Y/X nanotube junction (XYZ + render bundle).",
    )
    jn.add_argument("--kind", default="Y", choices=["L", "T", "Y", "X", "cross3d"])
    jn.add_argument("--tube-radius", type=float, default=6.0, help="Arm radius (Å).")
    jn.add_argument("--arm-length", type=float, default=22.0,
                    help="Centre-to-tip length of each arm (Å).")
    jn.add_argument("--blend", type=float, default=4.0,
                    help="Smooth-union radius at the branch (Å); sets how flared "
                         "the neck is and how many heptagons it takes.")
    jn.add_argument("--bond", type=float, default=1.42)
    jn.add_argument("--grid", type=int, default=70, help="Marching-cubes resolution.")
    jn.add_argument("--remesh-iterations", type=int, default=25)
    jn.add_argument("--out", required=True, help="Output path without extension.")
    _add_surface_flags(jn)
    jn.set_defaults(func=_cmd_junction)

    phases = ["2H", "1T", "1T'"]
    stackings = ["2H", "3R", "AA"]

    td = sub.add_parser(
        "tmd",
        help="Build an MX2 monolayer, bilayer or few-layer slab (MoS2, WS2...).",
    )
    _add_material_argument(td)
    _add_tmd_chemistry_arguments(td)
    td.add_argument("--seed", type=int, default=0,
                    help="RNG seed for the MX2 chemistry flags; the same "
                         "seed always picks the same sites.")
    td.add_argument("--layers", type=int, default=1,
                    help="X-M-X sandwiches: 1 = monolayer, 2 = bilayer.")
    td.add_argument("--phase", default="2H", choices=phases,
                    help="Metal coordination inside a layer: 2H is trigonal "
                         "prismatic (semiconducting, the group-6 ground "
                         "state), 1T octahedral (metallic). No TMD has a "
                         "tetragonal phase — all three sit on a hexagonal "
                         "lattice.")
    td.add_argument("--stacking", default="2H", choices=stackings,
                    help="How layers stack: 2H (AA', alternating 180 deg), "
                         "3R (rhombohedral), AA (eclipsed). Ignored for one "
                         "layer.")
    td.add_argument("--nx", type=int, default=1)
    td.add_argument("--ny", type=int, default=1)
    td.add_argument("--vacuum", type=float, default=15.0)
    td.add_argument("--out", required=True, help="Output path without extension.")
    td.set_defaults(func=_cmd_tmd)

    tb = sub.add_parser("tmd-bulk", help="Build the bulk MX2 crystal.")
    _add_material_argument(tb)
    _add_tmd_chemistry_arguments(tb)
    tb.add_argument("--seed", type=int, default=0,
                    help="RNG seed for the MX2 chemistry flags; the same "
                         "seed always picks the same sites.")
    tb.add_argument("--phase", default="2H", choices=phases)
    tb.add_argument("--stacking", default="2H", choices=stackings,
                    help="Sets the repeat: 2H is two layers per cell, 3R "
                         "three, AA one.")
    tb.add_argument("--nx", type=int, default=1)
    tb.add_argument("--ny", type=int, default=1)
    tb.add_argument("--out", required=True, help="Output path without extension.")
    tb.set_defaults(func=_cmd_tmd_bulk)

    tr = sub.add_parser("tmd-ribbon", help="Build an MX2 nanoribbon.")
    _add_material_argument(tr)
    _add_tmd_chemistry_arguments(tr)
    tr.add_argument("--seed", type=int, default=0,
                    help="RNG seed for the MX2 chemistry flags; the same "
                         "seed always picks the same sites.")
    tr.add_argument("--width", type=int, default=6, help="Lattice rows across.")
    tr.add_argument("--length", type=int, default=1, help="Repeats along the axis.")
    tr.add_argument("--edge", default="zigzag", choices=["zigzag", "armchair"])
    tr.add_argument("--termination", default="mixed",
                    choices=["mixed", "metal", "chalcogen"],
                    help="Zigzag edges only. MX2's two zigzag edges are "
                         "chemically different — the metal-terminated one is "
                         "metallic and magnetic — so a plain cut ('mixed') "
                         "gives one of each.")
    tr.add_argument("--phase", default="2H", choices=phases)
    tr.add_argument("--out", required=True, help="Output path without extension.")
    tr.set_defaults(func=_cmd_tmd_ribbon)

    tt = sub.add_parser(
        "tmd-tube",
        help="Roll an MX2 monolayer into an (n, m) nanotube.",
    )
    _add_material_argument(tt)
    _add_tmd_chemistry_arguments(tt)
    tt.add_argument("--seed", type=int, default=0,
                    help="RNG seed for the MX2 chemistry flags; the same "
                         "seed always picks the same sites.")
    tt.add_argument("--n", type=int, default=30)
    tt.add_argument("--m", type=int, default=0,
                    help="(n,0) zigzag, (n,n) armchair, else chiral.")
    tt.add_argument("--length", type=int, default=1,
                    help="Translational periods along the axis.")
    tt.add_argument("--phase", default="2H", choices=phases)
    tt.add_argument("--out", required=True, help="Output path without extension.")
    tt.set_defaults(func=_cmd_tmd_tube)

    layers = list(available_layers())
    tw = sub.add_parser(
        "twist",
        help="Stack two hexagonal layers with a commensurate twist (moire).",
    )
    tw.add_argument("--layer", default="graphene", choices=layers,
                    help="Bottom layer.")
    tw.add_argument("--top-layer", default=None, choices=layers,
                    help="Different top layer, making it a heterostructure. "
                         "Its lattice is strained onto the bottom one's.")
    tw.add_argument("--angle", type=float, default=5.0,
                    help="Wanted twist in degrees. Snapped to the nearest "
                         "commensurate angle -- nothing periodic exists in "
                         "between -- and the achieved value is reported.")
    tw.add_argument("--max-index", type=int, default=40,
                    help="Largest m searched. Small angles need large "
                         "indices (the 1.08 deg magic angle is (31,30)) and "
                         "the cell grows as m^2+mn+n^2.")
    tw.add_argument("--gap", type=float, default=3.35,
                    help="Separation between the facing atomic planes (A).")
    tw.add_argument("--out", required=True, help="Output path without extension.")
    _add_unit_cell_flags(tw)
    tw.set_defaults(func=_cmd_twist)

    st = sub.add_parser(
        "stack",
        help="Stack aligned 2D layers with a van der Waals gap (no twist).",
    )
    st.add_argument("--layers", nargs="+", required=True, choices=layers,
                    help="Layers bottom to top, e.g. graphene hBN graphene.")
    st.add_argument("--gap", type=float, default=3.35)
    st.add_argument("--nx", type=int, default=1)
    st.add_argument("--ny", type=int, default=1)
    st.add_argument("--out", required=True, help="Output path without extension.")
    _add_unit_cell_flags(st)
    st.set_defaults(func=_cmd_stack)

    tj = sub.add_parser(
        "tmd-junction",
        help="Build a finite, closed MX2 tube junction (L, T, Y or X).",
    )
    _add_material_argument(tj)
    _add_tmd_chemistry_arguments(tj)
    tj.add_argument("--kind", default="Y", choices=["L", "T", "Y", "X"])
    tj.add_argument("--tube-radius", type=float, default=12.0,
                    help="Arm radius in A. MX2 needs a wide tube: the "
                         "sandwich is ~3 A thick.")
    tj.add_argument("--arm-length", type=float, default=26.0)
    tj.add_argument("--blend", type=float, default=5.0,
                    help="Smoothing radius where the arms meet.")
    tj.add_argument("--parity", default="split",
                    choices=["none", "flip", "split"],
                    help="A junction is genus 0, so 'split' reaches exactly "
                         "zero M-M and X-X bonds -- unlike a schwarzite, "
                         "where homology sometimes prevents it.")
    tj.add_argument("--phase", default="2H", choices=phases)
    tj.add_argument("--seed", type=int, default=0)
    tj.add_argument("--out", required=True, help="Output path without extension.")
    tj.set_defaults(func=_cmd_tmd_junction)

    ts = sub.add_parser(
        "tmd-schwarzite",
        help="Build a periodic MX2 schwarzite (negative-curvature MX2).",
    )
    _add_material_argument(ts)
    _add_tmd_chemistry_arguments(ts)
    ts.add_argument("--kind", default="primitive",
                    choices=["primitive", "diamond", "gyroid"])
    ts.add_argument("--cell", type=float, default=36.0,
                    help="Cubic cell length in A.")
    ts.add_argument("--parity", default="flip",
                    choices=["none", "flip", "split"],
                    help="How hard to push the net toward alternating M/X. "
                         "'none' keeps the best geometry, 'split' the best "
                         "chemistry (fewest M-M and X-X bonds), 'flip' is "
                         "between. The trade is real and monotone.")
    ts.add_argument("--phase", default="2H", choices=phases)
    ts.add_argument("--seed", type=int, default=0)
    ts.add_argument("--out", required=True, help="Output path without extension.")
    ts.set_defaults(func=_cmd_tmd_schwarzite)

    tc = sub.add_parser(
        "tmd-coil",
        help="Coil an MX2 nanotube onto a helix (elastic bend, no defects).",
    )
    _add_material_argument(tc)
    _add_tmd_chemistry_arguments(tc)
    tc.add_argument("--seed", type=int, default=0,
                    help="RNG seed for the MX2 chemistry flags; the same "
                         "seed always picks the same sites.")
    tc.add_argument("--n", type=int, default=30)
    tc.add_argument("--m", type=int, default=0,
                    help="(n,0) zigzag, (n,n) armchair, else chiral.")
    tc.add_argument("--coil-radius", type=float, default=220.0,
                    help="Helix radius in A. Bend strain is R_outer/this, so "
                         "a tight coil is a strained one.")
    tc.add_argument("--pitch", type=float, default=90.0,
                    help="Rise per turn in A.")
    tc.add_argument("--turns", type=float, default=0.5,
                    help="Turns of helix. The atom count scales with this "
                         "times the coil radius.")
    tc.add_argument("--phase", default="2H", choices=phases)
    tc.add_argument("--handedness", default="right", choices=["right", "left"])
    tc.add_argument("--out", required=True, help="Output path without extension.")
    tc.set_defaults(func=_cmd_tmd_coil)

    fu = sub.add_parser(
        "fullerene",
        help="Build a closed icosahedral fullerene cage (C60, C240, C540...).",
    )
    fu.add_argument("--family", default="C60", choices=["C60", "C20"],
                    help="'C60' is the class-II series GP(f,f) — C60, C240, "
                         "C540, radii stepping ~3.55 A. 'C20' is class-I "
                         "GP(f,0) — C20, C80, C180. C60 itself is not "
                         "reachable from the class-I seed at any frequency.")
    fu.add_argument("--freq", type=int, default=1,
                    help="Subdivision frequency; the cage has base*freq^2 "
                         "atoms (60, 240, 540... for --family C60).")
    fu.add_argument("--bond", type=float, default=1.42)
    fu.add_argument("--out", required=True, help="Output path without extension.")
    _add_surface_flags(fu, anneal=False)
    fu.set_defaults(func=_cmd_fullerene)

    on = sub.add_parser(
        "onion",
        help="Build a carbon nano-onion: concentric fullerene cages "
             "(C60@C240@C540).",
    )
    on.add_argument("--shells", type=int, default=3, help="Concentric cages.")
    on.add_argument("--inner-freq", type=int, default=1,
                    help="Frequency of the innermost cage (1 = C60).")
    on.add_argument("--freq-step", type=int, default=1,
                    help="Frequency step between shells; 1 gives ~3.5 A "
                         "spacing for the C60 family, the physical value.")
    on.add_argument("--family", default="C60", choices=["C60", "C20"])
    on.add_argument("--bond", type=float, default=1.42)
    on.add_argument("--out", required=True, help="Output path without extension.")
    _add_surface_flags(on, anneal=False)
    on.set_defaults(func=_cmd_onion)

    co = sub.add_parser(
        "coil",
        help="Build a nanocoil whose ring topology follows the curvature "
             "(implicit route; slower than 'cnt-cap --shape helix', but the "
             "bend is absorbed by pentagon-heptagon pairs instead of strain).",
    )
    co.add_argument("--coil-radius", type=float, default=30.0,
                    help="Helix radius (Å).")
    co.add_argument("--pitch", type=float, default=20.0,
                    help="Axial rise per turn (Å). Must clear two tube walls "
                         "plus a graphitic gap or the turns merge.")
    co.add_argument("--turns", type=float, default=1.5)
    co.add_argument("--tube-radius", type=float, default=6.0,
                    help="Radius of the tube itself (Å).")
    co.add_argument("--handedness", choices=["right", "left"], default="right")
    co.add_argument("--taper", type=float, default=1.0,
                    help="Ratio of final to initial coil radius (<1 = conical).")
    co.add_argument("--bond", type=float, default=1.42)
    co.add_argument("--remesh-iterations", type=int, default=25)
    co.add_argument("--pin-ends", action="store_true",
                    help="Restrain the end caps so the coil keeps its axial "
                         "length. Ring topology fixes curvature but not "
                         "torsion, so a free coil holds its radius and springs "
                         "open in pitch; pinning holds the pitch but strains "
                         "the network, so it is off by default.")
    co.add_argument("--out", required=True, help="Output path without extension.")
    _add_surface_flags(co)
    co.set_defaults(func=_cmd_coil)

    cp = sub.add_parser(
        "coil-periodic",
        help="Build ONE TURN of a coil as a periodic cell for DFT. A helix "
             "maps onto itself under a translation of one pitch, so the turn "
             "closed on the z-torus is a real unit cell rather than a "
             "fragment with two dangling ends.",
    )
    cp.add_argument("--coil-radius", type=float, default=15.0,
                    help="Helix radius (Å): axis to tube centre.")
    cp.add_argument("--pitch", type=float, default=9.6,
                    help="Axial rise per turn (Å). This is the cell length "
                         "along z. Must clear two tube walls plus a graphitic "
                         "gap or successive turns merge.")
    cp.add_argument("--tube-radius", type=float, default=3.0,
                    help="Radius of the tube itself (Å).")
    cp.add_argument("--sides", type=int, default=None,
                    help="Vertices per turn. Seen down the axis a real "
                         "single-wall coil is a POLYGON -- Liu et al. show "
                         "the (6,6) coil as a hexagonal torus and say it "
                         "matches what is observed, because the wall "
                         "relieves its strain at a few knees rather than "
                         "everywhere at once. Measured on the (5,5) "
                         "geometry, six sides give 8 pentagons and 8 "
                         "heptagons with EVERY pentagon on the outside, "
                         "against 11 and 11 with two of each on the wrong "
                         "side for the smooth helix. Omit for the smooth "
                         "helix; at least 3.")
    cp.add_argument("--handedness", choices=["right", "left"], default="right")
    cp.add_argument("--bond", type=float, default=1.42)
    cp.add_argument("--vacuum", type=float, default=10.0,
                    help="Padding (Å) to the cell walls in x and y, which are "
                         "not periodic.")
    cp.add_argument("--resolution", type=int, default=64,
                    help="Grid points across the longest cell axis. Too coarse "
                         "and the z seam does not weld, which is reported "
                         "rather than returned.")
    cp.add_argument("--remesh-iterations", type=int, default=25)
    cp.add_argument("--out", required=True, help="Output path without extension.")
    _add_surface_flags(cp)
    cp.set_defaults(func=_cmd_coil_periodic)

    hk = sub.add_parser(
        "haeckelite",
        help="Design a 2D carbon allotrope by patterning Stone-Wales "
             "rotations into graphene (pentagons and heptagons).",
    )
    hk.add_argument("--nx", type=int, default=4,
                    help="Repeats of graphene's 4-atom rectangular cell "
                         "along x; at least 3. The sheet holds 4*nx*ny atoms "
                         "whatever the pattern, since a rotation moves bonds "
                         "and not atoms.")
    hk.add_argument("--ny", type=int, default=4,
                    help="Repeats along y; at least 2.")
    hk.add_argument("--pattern", default="r57",
                    choices=list(HAECKELITE_PATTERNS),
                    help="Which bonds to rotate. 'r57' is the CATALOGUE "
                         "lattice: pentagons and heptagons only, no hexagons, "
                         "tiled from a solved block -- it needs --nx a "
                         "multiple of 4 and --ny a multiple of 4, and refuses "
                         "otherwise. 'none' returns graphene exactly, the "
                         "baseline every check here is calibrated against. "
                         "'sparse' is an isolated 5-7-7-5 superlattice and "
                         "'dense' the densest the generative route reaches on "
                         "its own, about 67%. A generative pattern is a "
                         "request and most candidates of a dense one are "
                         "turned down; the command reports how many.")
    hk.add_argument("--period", type=int, default=2,
                    help="Spacing, in cells, for 'stripes' and 'sparse'. "
                         "Larger means fewer, more isolated defects.")
    hk.add_argument("--density", type=float, default=0.15,
                    help="Fraction of eligible bonds for 'random', in (0, 1].")
    hk.add_argument("--bond", type=float, default=1.42)
    hk.add_argument("--vacuum", type=float, default=15.0,
                    help="Vacuum gap (Å) above and below the sheet.")
    hk.add_argument("--out", required=True, help="Output path without extension.")
    _add_doping_arguments(
        hk, seed_help="Seed for the 'random' pattern and for dopant placement.")
    hk.set_defaults(func=_cmd_haeckelite)

    ht = sub.add_parser(
        "haeckelite-tube",
        help="Roll a haeckelite sheet into a periodic nanotube. A cylinder "
             "is developable, so the roll is an isometry and the lattice's "
             "pentagons and heptagons carry over unchanged.",
    )
    ht.add_argument("--nx", type=int, default=8,
                    help="Repeats of graphene's 4-atom rectangular cell "
                         "along x. With --roll a this sets the "
                         "circumference, so it is what picks the radius.")
    ht.add_argument("--ny", type=int, default=4,
                    help="Repeats along y; with --roll a this is the axial "
                         "period.")
    ht.add_argument("--pattern", default="r57",
                    choices=list(HAECKELITE_PATTERNS),
                    help="The flat lattice to roll; see 'haeckelite'. "
                         "'none' gives an ordinary all-hexagon nanotube, "
                         "which is the control rather than a degenerate "
                         "case: same code path, so anything it gets wrong "
                         "is the rolling and not the pattern.")
    ht.add_argument("--roll", default="a", choices=("a", "b"),
                    help="Which cell edge wraps. These are different tubes "
                         "from the same lattice -- the pattern is not "
                         "isotropic -- and neither is a rotation of the "
                         "other.")
    ht.add_argument("--period", type=int, default=2,
                    help="Spacing, in cells, for 'stripes' and 'sparse'.")
    ht.add_argument("--density", type=float, default=0.15,
                    help="Fraction of eligible bonds for 'random'.")
    ht.add_argument("--bond", type=float, default=1.42)
    ht.add_argument("--vacuum", type=float, default=12.0,
                    help="Vacuum gap (Å) between the tube and its images.")
    ht.add_argument("--out", required=True,
                    help="Output path without extension.")
    _add_doping_arguments(
        ht, seed_help="Seed for the 'random' pattern and for dopant "
                      "placement.")
    ht.set_defaults(func=_cmd_haeckelite_tube)

    tr = sub.add_parser(
        "toroid",
        help="A nanotube bent until its ends meet. Genus 1, so sum(6-n) "
             "is exactly 0 and every pentagon is paired with a heptagon "
             "-- the cleanest test of the rule that pentagons sit in "
             "positive curvature and heptagons in negative.",
    )
    tr.add_argument("--major-radius", type=float, default=20.0,
                    help="Ring radius, centre to tube axis (A).")
    tr.add_argument("--minor-radius", type=float, default=5.0,
                    help="Tube radius (A). Free rather than quantised, the "
                         "wall being meshed rather than rolled. R/r below "
                         "2.5 is refused -- the hole closes and what comes "
                         "out is a dimpled sphere; the published toroidal "
                         "carbons sit at 3 to 6.")
    tr.add_argument("--bond", type=float, default=1.42)
    tr.add_argument("--vacuum", type=float, default=12.0)
    tr.add_argument("--remesh-iterations", type=int, default=25)
    tr.add_argument("--out", required=True,
                    help="Output path without extension.")
    _add_surface_flags(tr)
    tr.set_defaults(func=_cmd_toroid)

    nc = sub.add_parser(
        "nanocone",
        help="Cut a wedge of N*60 deg out of graphene and join the edges. "
             "A cone is developable, so the roll is an isometry: the wall "
             "stays all-hexagon and the apex angle is quantised by N.",
    )
    nc.add_argument("--pentagons", type=int, default=1, choices=(1, 2, 3),
                    help="The disclination in units of 60 deg, which IS "
                         "the apex angle: 1 -> 112.9 deg (a pentagon at "
                         "the apex, the only clean one), 2 -> 83.6 (a "
                         "square), 3 -> 60.0 (a triangle). 4 and 5 would "
                         "need a 2-gon and a 1-gon, so they cannot be a "
                         "single apex ring at all -- nature splits them "
                         "into separate pentagons, which is how the 19.2 "
                         "deg nanohorn works and is not a sector cut.")
    nc.add_argument("--radius", type=float, default=22.0,
                    help="Slant radius of the flat sector (A), which "
                         "becomes the cone's slant height.")
    nc.add_argument("--no-strict", action="store_true",
                    help="Build the 2- and 3-pentagon cones anyway. Their "
                         "square and triangular apex rings are sound "
                         "topology and poor chemistry -- 1.339 and 1.230 A "
                         "bonds, 90 and 60 deg angles.")
    nc.add_argument("--bond", type=float, default=1.42)
    nc.add_argument("--vacuum", type=float, default=12.0)
    nc.add_argument("--out", required=True,
                    help="Output path without extension.")
    _add_doping_arguments(
        nc, seed_help="Seed for dopant placement; the cone itself is exact.")
    nc.set_defaults(func=_cmd_nanocone)

    tp = sub.add_parser(
        "toroid-polyhex",
        help="A toroid built the other way: a finished (n,m) lattice bent "
             "until its ends meet, so the wall is ALL HEXAGONS with no "
             "disclinations. The price is size -- bending a polyhex can "
             "only stretch it.",
    )
    tp.add_argument("--n", type=int, default=5,
                    help="Chiral index n of the tube to bend.")
    tp.add_argument("--m", type=int, default=5, help="Chiral index m.")
    tp.add_argument("--periods", type=int, default=110,
                    help="Translational periods around the ring. This sets "
                         "the circumference, so it picks the radius and the "
                         "strain: a (5,5) needs about 110 periods (R = 43 A, "
                         "2200 atoms) to fit the 8% budget, and is refused "
                         "past 15% where the wall tears instead of loading.")
    tp.add_argument("--bond", type=float, default=1.42)
    tp.add_argument("--vacuum", type=float, default=12.0)
    tp.add_argument("--out", required=True,
                    help="Output path without extension.")
    _add_doping_arguments(
        tp, seed_help="Seed for dopant placement; the ring itself is exact.")
    tp.set_defaults(func=_cmd_toroid_polyhex)

    tk = sub.add_parser(
        "toroid-knees",
        help="A toroid built the third way: straight all-hexagon arms joined "
             "by mitred KNEES, each carrying a pentagon on the outer elbow "
             "and a heptagon on the inner one. Exact census, every "
             "disclination on the curvature side it belongs on and none of "
             "them touching.",
    )
    tk.add_argument("--knees", type=int, default=6,
                    help="Number of knees, so the bend per knee is 360/knees. "
                         "Each knee carries two pentagons and two heptagons, "
                         "and a torus's positive curvature is exactly twelve "
                         "60 deg disclinations whatever its radii -- so six "
                         "is the curvature-neutral count and more "
                         "over-correct.")
    tk.add_argument("--circumference", type=int, default=None,
                    help="Mesh vertices around the tube, which sets the tube "
                         "radius. Omitted, the builder picks one that gives "
                         "an exact census: the wedge a knee removes has to be "
                         "a whole number of lattice steps, so not every "
                         "combination closes cleanly.")
    tk.add_argument("--arm-rows", type=int, default=None, dest="arm_rows",
                    help="Rows of mesh per arm; must be ODD (the reflection "
                         "through a mitre plane sends row i to row "
                         "rows-1-i, and the rows alternate a half-step "
                         "stagger). Omitted, the builder picks the shape "
                         "closest to R/r 4.5.")
    tk.add_argument("--knee", choices=("pentagon", "octagon"),
                    default="pentagon",
                    help="What each knee carries. 'pentagon' turns the seam "
                         "one position and puts two pentagons on the outer "
                         "elbow and two heptagons on the inner one; "
                         "'octagon' turns it by none and puts a square "
                         "outside and an octagon inside. Both obey "
                         "sum(6-n) = 0; the square is poor sp2 carbon, which "
                         "is the only reason it is not the default.")
    tk.add_argument("--bond", type=float, default=1.42)
    tk.add_argument("--vacuum", type=float, default=12.0)
    tk.add_argument("--no-relax", action="store_true",
                    help="Skip the force field. The census is set by the "
                         "mesh, so this changes the geometry and nothing "
                         "else.")
    tk.add_argument("--out", required=True,
                    help="Output path without extension.")
    _add_doping_arguments(
        tk, seed_help="Seed for dopant placement; the ring itself is exact.")
    tk.set_defaults(func=_cmd_toroid_knees)

    ck = sub.add_parser(
        "coil-knees",
        help="A nanocoil built the third way: straight all-hexagon arms "
             "joined by mitred KNEES. The lattice route can only stretch, "
             "so it refuses a 25 A coil; here the disclinations absorb the "
             "bend and a 12 A one comes out inside the published "
             "single-wall band.",
    )
    ck.add_argument("--coil-radius", type=float, default=12.0,
                    dest="coil_radius", help="Helix radius (A).")
    ck.add_argument("--pitch", type=float, default=12.0,
                    help="Rise per turn (A). Must clear the tube, or "
                         "consecutive turns pass through each other.")
    ck.add_argument("--sides", type=int, default=8,
                    help="Knees per turn, so the axis turns 360/sides at "
                         "each one. This is the polygon a real coil shows "
                         "when seen down its axis.")
    ck.add_argument("--turns", type=int, default=2,
                    help="How many turns to wind.")
    ck.add_argument("--circumference", type=int, default=8,
                    help="Mesh vertices around the tube, which sets the "
                         "tube radius.")
    ck.add_argument("--arm", choices=("zigzag", "armchair"),
                    default="zigzag",
                    help="Tube lattice of the arms. Armchair is refused for "
                         "the finite coil (squares at the knees); use "
                         "coil-knees-periodic --arm armchair.")
    ck.add_argument("--knee", choices=("pentagon", "octagon"),
                    default="pentagon",
                    help="Two pentagons outside and two heptagons inside "
                         "each bend, or a square outside and an octagon "
                         "inside.")
    ck.add_argument("--bond", type=float, default=1.42)
    ck.add_argument("--vacuum", type=float, default=12.0)
    ck.add_argument("--no-relax", action="store_true",
                    help="Skip the force field. The census is set by the "
                         "mesh, so this changes the geometry and nothing "
                         "else.")
    ck.add_argument("--out", required=True,
                    help="Output path without extension.")
    _add_doping_arguments(
        ck, seed_help="Seed for dopant placement; the coil itself is exact.")
    ck.set_defaults(func=_cmd_coil_knees)

    gb = sub.add_parser(
        "goldberg",
        help="A superstructure from flat graphene patches on a coarse "
             "polyhedral map, the defects only at the map's vertices "
             "(Mackay & Terrones 1991; Koshino & Aoki 2016). Schwarz P is "
             "twelve octagons per cell and hexagons everywhere else.",
    )
    gb.add_argument("--kind", choices=sorted(GOLDBERG_MAPS),
                    default="primitive",
                    help="'primitive': Schwarz P as the muoctahedron, 12 "
                         "octagons per cell. 'super-square': a sheet of "
                         "fused truncated octahedra, 4 pentagons at the "
                         "poles and 8 octagons in the saddles. 'diamond': "
                         "Schwarz D from Vanderbilt & Tersoff's C168, 96 "
                         "heptagons per cubic cell; --m 1 --n 1 is C168 "
                         "itself, --m 1 --n 0 the all-heptagon cell.")
    gb.add_argument("--m", type=int, default=3,
                    help="Goldberg-Coxeter index: m rings between defects, "
                         "m^2 times the coarse map's faces.")
    gb.add_argument("--n", type=int, default=0,
                    help="Second index: 0 for (m,0), equal to --m for "
                         "class II, anything else for the chiral family "
                         "(GC(m,n) and GC(n,m) are mirror images).")
    gb.add_argument("--bond", type=float, default=1.42)
    gb.add_argument("--vacuum", type=float, default=12.0,
                    help="Vacuum above and below a sheet (Å).")
    gb.add_argument("--no-relax", action="store_true")
    gb.add_argument("--out", required=True,
                    help="Output path without extension.")
    _add_doping_arguments(
        gb, seed_help="Seed for dopant placement; the cell itself is exact.")
    gb.set_defaults(func=_cmd_goldberg)

    gd = sub.add_parser(
        "geodesic",
        help="A cage of tubes on geodesic-sphere nodes with antiprism arms: "
             "a deltahedral carrier refined into graphene. Pentagons sit on "
             "the convex outside of every node, heptagons in the necks, "
             "every one isolated; the Platonic cages and the C60 of tubes "
             "come out clean.",
    )
    gd.add_argument("--graph", choices=sorted(GEODESIC_CAGES),
                    default="super-icosahedron")
    gd.add_argument("--m", type=int, default=2,
                    help="Goldberg-Coxeter index: tube circumference 6m "
                         "rings.")
    gd.add_argument("--n", type=int, default=0,
                    help="Second Goldberg-Coxeter index; non-zero and not "
                         "--m gives the chiral family.")
    gd.add_argument("--freq", type=int, default=None,
                    help="Node sphere frequency; left out, the cage's own "
                         "(2, or 4 for the tetrahedron and octahedron).")
    gd.add_argument("--window-radius", type=int, default=1,
                    help="Rings of the node sphere each window takes; the "
                         "tube is 6*r*m rings round, so a larger window at a "
                         "smaller --m gives the same tube on a node that is "
                         "mostly mouth instead of mostly ball. 0 takes the "
                         "largest the arm angles allow.")
    gd.add_argument("--tolerance", type=float, default=None,
                    help="Degrees an arm may miss its window vertex; left "
                         "out, the graph's own.")
    gd.add_argument("--frame-seed", type=int, default=0,
                    help="Seed of the node-frame fit's random starts.")
    gd.add_argument("--mirror", action="store_true",
                    help="Write the exact enantiomer: the finished atoms "
                         "reflected, (m, n) becoming (n, m).")
    gd.add_argument("--double", action="store_true",
                    help="Add the copy in the surface's other labyrinth "
                         "(super-srs: double gyroid; super-diamond, "
                         "super-cubic). Refused if the two come within 3 A.")
    gd.add_argument("--rows", type=int, default=1,
                    help="Antiprism rows on the shortest arm.")
    gd.add_argument("--bond", type=float, default=1.42)
    gd.add_argument("--vacuum", type=float, default=12.0)
    gd.add_argument("--no-relax", action="store_true")
    gd.add_argument("--out", required=True,
                    help="Output path without extension.")
    _add_doping_arguments(
        gd, seed_help="Seed for dopant placement; the cage itself is exact.")
    gd.set_defaults(func=_cmd_geodesic)

    fr = sub.add_parser(
        "frame",
        help="A superstructure of truncated-octahedron nodes and prism "
             "arms along <100> and <111>, refined into graphene patches. "
             "The census is the minimum the graph allows, every defect "
             "isolated -- and it builds finite cages, which the knee route "
             "cannot.",
    )
    fr.add_argument("--kind", choices=sorted(FRAMES), default="cube cage")
    fr.add_argument("--m", type=int, default=3,
                    help="Goldberg-Coxeter index: tube circumference 4m "
                         "(square arms) or 6m (hexagonal) rings.")
    fr.add_argument("--rows", type=int, default=2,
                    help="Prism rows per arm before refinement; 0 fuses "
                         "the nodes.")
    fr.add_argument("--class-two", action="store_true", dest="class_two",
                    help="Refine by (m, m) instead of (m, 0).")
    fr.add_argument("--bond", type=float, default=1.42)
    fr.add_argument("--vacuum", type=float, default=12.0)
    fr.add_argument("--no-relax", action="store_true")
    fr.add_argument("--out", required=True,
                    help="Output path without extension.")
    _add_doping_arguments(
        fr, seed_help="Seed for dopant placement; the frame itself is exact.")
    fr.set_defaults(func=_cmd_frame)

    sk = sub.add_parser(
        "schwarzite-knees",
        help="A Schwarz P schwarzite built from a six-arm node: hexagons "
             "and exactly the heptagons its genus asks for, and NO "
             "pentagons -- a minimal "
             "surface has no positive curvature anywhere, so a pentagon on "
             "one is never right. The meshed route returns 33 of them.",
    )
    sk.add_argument("--kind", choices=sorted(SCHWARZITE_CELLS),
                    default="primitive",
                    help="A P cell is one six-arm node; a D cell is eight "
                         "tetrahedral nodes on the diamond lattice, genus 9 "
                         "and a budget of -96; a gyroid is eight PLANAR Y "
                         "nodes on the srs net, genus 5 and -48.")
    sk.add_argument("--circumference", type=int, default=None,
                    help="Mesh vertices around each arm. Left out, the shape "
                         "that measured best for this kind is used.")
    sk.add_argument("--arm-rows", type=int, default=None, dest="arm_rows",
                    help="Rows along each arm. With the circumference this "
                         "sets the cell. Not every pair closes cleanly; the "
                         "refusal names the ones that do.")
    sk.add_argument("--bond", type=float, default=1.42)
    sk.add_argument("--double", action="store_true",
                    help="Add the copy in the other labyrinth: double "
                         "gyroid, double diamond, double primitive. Refused "
                         "if the two come within 3 A (needs longer arms).")
    sk.add_argument("--no-relax", action="store_true",
                    help="Skip the force field. The census is set by the "
                         "mesh, so this changes the geometry and nothing "
                         "else.")
    sk.add_argument("--out", required=True,
                    help="Output path without extension.")
    _add_doping_arguments(
        sk, seed_help="Seed for dopant placement; the cell itself is exact.")
    sk.set_defaults(func=_cmd_schwarzite_knees)

    cp = sub.add_parser(
        "coil-knees-periodic",
        help="One turn of a knee coil welded to itself through the cell: "
             "periodic along the axis, no rims, and the census the law "
             "fixes -- a periodic coil cell is a torus, so the pentagons "
             "and heptagons come out equal, two pairs at each knee.",
    )
    cp.add_argument("--coil-radius", type=float, default=None,
                    dest="coil_radius",
                    help="Å. The radius is QUANTISED -- the wrap only pairs "
                         "up when the frame's holonomy lands on a lattice "
                         "step -- so a refusal names shapes that close.")
    cp.add_argument("--pitch", type=float, default=None,
                    help="Å along the axis; this is the cell.")
    cp.add_argument("--sides", type=int, default=None,
                    help="Knees in one turn.")
    cp.add_argument("--circumference", type=int, default=None,
                    help="Mesh vertices around the tube.")
    cp.add_argument("--arm", choices=("zigzag", "armchair"),
                    default="zigzag",
                    help="Tube lattice of the arms: zigzag (k,0), where "
                         "--circumference is k, or armchair (n,n), where it "
                         "is n and the seam puts a hexagon between the two "
                         "pentagons of a knee.")
    cp.add_argument("--knee", choices=("pentagon", "octagon"),
                    default="pentagon",
                    help="Which seam offset: a pentagon outside and a "
                         "heptagon inside, as the coil papers describe, or "
                         "an octagon.")
    cp.add_argument("--bond", type=float, default=1.42)
    cp.add_argument("--vacuum", type=float, default=12.0)
    cp.add_argument("--no-relax", action="store_true",
                    help="Skip the force field. The census is set by the "
                         "mesh, so this changes the geometry and nothing "
                         "else.")
    cp.add_argument("--out", required=True,
                    help="Output path without extension.")
    _add_doping_arguments(
        cp, seed_help="Seed for dopant placement; the coil itself is exact.")
    cp.set_defaults(func=_cmd_coil_knees_periodic)

    jk = sub.add_parser(
        "junction-knees",
        help="A nanotube junction built from a node of arms: hexagons and "
             "exactly the heptagons Gauss-Bonnet asks for -- six for a Y, "
             "twelve for a tetrahedral node -- and NO pentagons, a junction "
             "being a saddle everywhere. The meshed route returns fifty.",
    )
    jk.add_argument("--kind", choices=sorted(JUNCTION_AXES), default="y",
                    help="y: three arms at 120 deg in a plane, six "
                         "heptagons. tetrahedral: four at 109.47 deg, "
                         "twelve heptagons, the Schwarz D node. x: four at "
                         "90 deg in a plane -- the one node whose PENTAGONS "
                         "are right, four of them on the positively curved "
                         "poles plus sixteen heptagons in the crotches.")
    jk.add_argument("--circumference", type=int, default=14,
                    help="Mesh vertices around each arm, which sets the "
                         "tube radius.")
    jk.add_argument("--arm-rows", type=int, default=9, dest="arm_rows",
                    help="Rows along each arm. Not every pair closes "
                         "cleanly; the refusal names the ones that do.")
    jk.add_argument("--bond", type=float, default=1.42)
    jk.add_argument("--vacuum", type=float, default=12.0)
    jk.add_argument("--no-relax", action="store_true",
                    help="Skip the force field. The census is set by the "
                         "mesh, so this changes the geometry and nothing "
                         "else.")
    jk.add_argument("--out", required=True,
                    help="Output path without extension.")
    _add_doping_arguments(
        jk, seed_help="Seed for dopant placement; the node itself is exact.")
    jk.set_defaults(func=_cmd_junction_knees)

    nk = sub.add_parser(
        "supernetwork-knees",
        help="A periodic sheet of nanotubes with a knee node at every net "
             "vertex: hexagons and exactly the heptagons 12(V-E) asks for, "
             "and NO pentagons. super-graphene is a honeycomb of tubes, "
             "which is a periodic sheet of Y junctions.",
    )
    nk.add_argument("--net", choices=sorted(DEFAULT_SUPERNET_SHAPE),
                    default="super-graphene",
                    help="The skeletal net the sheet hangs on.")
    nk.add_argument("--circumference", type=int, default=None,
                    help="Mesh vertices around each strut. Left out, the "
                         "shape that measured best for this net.")
    nk.add_argument("--arm-rows", type=int, default=None, dest="arm_rows",
                    help="Rows along each arm; a strut is two of them.")
    nk.add_argument("--bond", type=float, default=1.42)
    nk.add_argument("--vacuum", type=float, default=15.0)
    nk.add_argument("--no-relax", action="store_true",
                    help="Skip the force field. The census is set by the "
                         "mesh, so this changes the geometry and nothing "
                         "else.")
    nk.add_argument("--out", required=True,
                    help="Output path without extension.")
    _add_doping_arguments(
        nk, seed_help="Seed for dopant placement; the sheet itself is exact.")
    nk.set_defaults(func=_cmd_supernetwork_knees)

    hp = sub.add_parser(
        "heptanene",
        help="A trivalent net of nothing but heptagons: prove which "
             "geometry admits it, then try to build the smallest one. "
             "Euclidean and elliptic are impossible; only hyperbolic "
             "works, and the smallest orientable member is the Klein "
             "quartic at genus 3.",
    )
    hp.add_argument("--bond", type=float, default=1.42)
    hp.add_argument("--no-strict", action="store_true",
                    help="Return the strained lattice instead of refusing "
                         "it. The refusal is the honest result -- no "
                         "cocycle reaches carbon's bond lengths -- but the "
                         "structure is a real answer about a real object "
                         "and this is the only way to look at it.")
    hp.add_argument("--out", default="out/heptanene",
                    help="Output path without extension; only used when "
                         "the build is not refused.")
    hp.set_defaults(func=_cmd_heptanene)

    bam = sub.add_parser(
        "bamboo",
        help="A nanotube divided into compartments by graphitic cups "
             "held inside it at a van der Waals contact.",
    )
    bam.add_argument("--n", type=int, default=16,
                     help="Chiral index n of the outer tube. A bamboo "
                          "tube has to be WIDE: a (10,10) leaves 3.38 A "
                          "inside a 3.40 A clearance and holds no cup.")
    bam.add_argument("--m", type=int, default=16, help="Chiral index m.")
    bam.add_argument("--compartments", type=int, default=3,
                     help="Compartments in the periodic cell, which "
                          "carries that many cups: the divider at the "
                          "far face is the one at the near face.")
    bam.add_argument("--compartment-length", dest="compartment_length",
                     type=float, default=20.0,
                     help="TARGET axial length of a compartment (Å). The "
                          "lattice quantises the period, so the achieved "
                          "value is reported beside the request.")
    bam.add_argument("--cup-pentagons", dest="cup_pentagons", type=int,
                     default=1,
                     help="Apex disclinations per cup. Only 1 is clean; "
                          "2 and 3 put a square or a triangle at the "
                          "apex and are refused.")
    bam.add_argument("--orientation", default="up",
                     choices=list(CUP_ORIENTATIONS),
                     help="Which way the cups point.")
    bam.add_argument("--cup-clearance", dest="cup_clearance", type=float,
                     default=3.4,
                     help="Van der Waals gap (Å) between a cup's rim and "
                          "the wall. This is a contact, not a bond.")
    bam.add_argument("--bond", type=float, default=1.42,
                     help="Target C-C bond length (Å).")
    bam.add_argument("--seed", type=int, default=0, help="Random seed.")
    bam.add_argument("--out", default="out/bamboo",
                     help="Output path without extension.")
    bam.set_defaults(func=_cmd_bamboo)

    bd = sub.add_parser(
        "beads",
        help="Graphitic spheres joined by necks into one closed surface: "
             "a chain, a closed ring or a cross of them.",
    )
    bd.add_argument("--layout", default="chain", choices=list(BEAD_LAYOUTS),
                    help="'chain' and 'cross' are trees, so the surface is "
                         "sphere-like and carries the fullerene's twelve "
                         "pentagons however many beads it has; 'ring' "
                         "closes, so it is a torus and its budget is zero.")
    bd.add_argument("--count", type=int, default=3,
                    help="Beads, or arm length in beads for 'cross'.")
    bd.add_argument("--bead-radius", dest="bead_radius", type=float,
                    default=7.0, help="Sphere radius (Å).")
    bd.add_argument("--neck-radius", dest="neck_radius", type=float,
                    default=3.0,
                    help="Neck radius (Å). Must stay well under the bead "
                         "or the union returns one lozenge.")
    bd.add_argument("--spacing", type=float, default=None,
                    help="Centre-to-centre distance (Å). Default is "
                         f"{DEFAULT_SPACING_FRACTION} x the bead radius; "
                         f"under {MIN_SPACING_FRACTION} x it the spheres "
                         "intersect and there is no waist to neck.")
    bd.add_argument("--arms", type=int, default=4,
                    help="Arms for the 'cross' layout.")
    bd.add_argument("--zigzag-angle", dest="zigzag_angle", type=float,
                    default=45.0,
                    help="For the 'zigzag' layout: the angle each leg makes "
                         "with the axis (deg). Free in a way a swept tube's "
                         "is not -- a bead chain is an implicit field, so a "
                         "corner is a smooth union rather than a bent "
                         "lattice and costs no strain. A sharp turn is "
                         "refused only when the beads either side of a "
                         "corner would intersect.")
    bd.add_argument("--zigzag-leg", dest="zigzag_leg", type=int, default=3,
                    help="Beads per leg before the path turns; 1 turns at "
                         "every bead.")
    bd.add_argument("--blend", type=float, default=3.0,
                    help="Smooth-union radius where a neck meets a bead "
                         "(Å): a flare rather than a crease, a crease "
                         "being untileable by a hexagonal net.")
    bd.add_argument("--bond", type=float, default=1.42,
                    help="Target C-C bond length (Å).")
    bd.add_argument("--roughness", type=float, default=0.0,
                    help="RMS out-of-plane corrugation (Å) after relaxing.")
    bd.add_argument("--seed", type=int, default=0, help="Random seed.")
    bd.add_argument("--out", default="out/beads",
                    help="Output path without extension.")
    bd.set_defaults(func=_cmd_beads)

    sn = sub.add_parser(
        "supernetwork",
        help="Hang a nanotube on every edge of a graph: 2D and 3D "
             "superlattices of tubes, and finite cages such as a C60 whose "
             "bonds are tubes.",
    )
    sn.add_argument("--graph", default="super-graphene",
                    choices=list(SUPERLATTICES) + list(CAGES),
                    help="Which net. 'super-graphene' joins three tubes at "
                         "120 deg, which is the angle an sp2 branch adopts "
                         "by itself and the most stable node here; "
                         "'super-square' four at 90 deg; 'super-cubic' six "
                         "along the axes; 'super-diamond' four at the "
                         "tetrahedral 109.47 deg; 'super-fcc' twelve, which "
                         "is reported rather than recommended. "
                         "'super-icosahedron' and 'superfullerene-C60' are "
                         "finite CAGES rather than crystals: twelve "
                         "vertices with five tubes each, and a C60 whose "
                         "ninety bonds are all tubes.")
    sn.add_argument("--scale", type=float, default=40.0,
                    help="For a periodic net, the cell edge (Å); for a cage, "
                         "the STRUT LENGTH (Å), a cage having no cell. Either "
                         "way it must leave a real tube between two vertices, "
                         "each of which eats about tube-radius + blend of "
                         "either end of a strut -- so a cage wants a much "
                         "larger number than looks necessary. Measured "
                         "clean: the icosahedron at 24 Å struts with "
                         "--tube-radius 4 --blend 3 (4318 atoms), the C60 at "
                         "14.2 Å with --tube-radius 3 --blend 2 (7518).")
    sn.add_argument("--tube-radius", type=float, default=5.0,
                    help="Radius of every tube (Å). Free rather than "
                         "quantised, the wall being meshed rather than "
                         "rolled.")
    sn.add_argument("--blend", type=float, default=4.0,
                    help="Smooth-union radius at the vertices (Å). Too "
                         "small leaves a crease no hexagonal net can tile; "
                         "too large rounds the vertex into a sphere and the "
                         "tubes stop being tubes.")
    sn.add_argument("--bond", type=float, default=1.42)
    sn.add_argument("--grid", type=int, default=72,
                    help="Grid points across the cell.")
    sn.add_argument("--remesh-iterations", type=int, default=25)
    sn.add_argument("--goldberg", type=int, default=1,
                    help="Remesh this many times coarser and fill each coarse "
                         "triangle with an exact graphene patch: far fewer "
                         "disclinations, each in crystalline wall. 1 is the "
                         "plain meshed route; the tube needs a radius above "
                         "about 2*goldberg Å.")
    sn.add_argument("--out", required=True,
                    help="Output path without extension.")
    _add_surface_flags(sn)
    sn.set_defaults(func=_cmd_supernetwork)

    sz = sub.add_parser(
        "schwarzite",
        help="Build a periodic negative-curvature schwarzite unit cell.",
    )
    sz.add_argument("--kind", default="primitive",
                    choices=["primitive", "diamond", "gyroid"])
    sz.add_argument("--cell", type=float, default=36.0,
                    help="Cubic unit-cell length (Å). Bigger cells curve more "
                         "gently and relax cleaner; minimum 30 (primitive), "
                         "36 (gyroid, diamond).")
    sz.add_argument("--thickness", type=float, default=0.0,
                    help="Level-set offset; thins or thickens the channels.")
    sz.add_argument("--bond", type=float, default=1.42)
    sz.add_argument("--grid", type=int, default=64,
                    help="Grid points across one period; 64+ for a clean weld.")
    sz.add_argument("--remesh-iterations", type=int, default=25)
    sz.add_argument("--goldberg", type=int, default=1,
                    help="Remesh this many times coarser and fill each coarse "
                         "triangle with an exact graphene patch: far fewer "
                         "disclinations, each in crystalline wall. 1 is the "
                         "plain meshed route; the tube needs a radius above "
                         "about 2*goldberg Å.")
    sz.add_argument("--out", required=True, help="Output path without extension.")
    _add_surface_flags(sz, anneal=0)
    sz.set_defaults(func=_cmd_schwarzite)

    nw = sub.add_parser(
        "network",
        help="Build a periodic 3D network of interconnected nanotubes.",
    )
    nw.add_argument("--kind", default="cubic", choices=["cubic", "diamond"],
                    help="'cubic' joins three tubes at 90 deg (6-coordinate "
                         "nodes, one per cell); 'diamond' joins four at "
                         "109.47 deg, the angle sp2 carbon wants at a branch "
                         "— gentler nodes, but eight per cell, so it needs a "
                         "much larger cell.")
    nw.add_argument("--cell", type=float, default=40.0,
                    help="Cubic unit-cell edge (Å). Must leave a real tube "
                         "between nodes; the builder says the floor.")
    nw.add_argument("--tube-radius", type=float, default=6.0,
                    help="Tube radius (Å). Free, not quantised: the wall is "
                         "meshed rather than wrapped from an (n,m) sheet.")
    nw.add_argument("--blend", type=float, default=5.0,
                    help="Smooth-union radius at the nodes.")
    nw.add_argument("--bond", type=float, default=1.42)
    nw.add_argument("--grid", type=int, default=72,
                    help="Grid points across the cell; higher than the "
                         "schwarzite default because thin necks between wide "
                         "tubes weld shut on a coarse grid.")
    nw.add_argument("--remesh-iterations", type=int, default=25)
    nw.add_argument("--out", required=True, help="Output path without extension.")
    _add_surface_flags(nw, anneal=0)
    nw.set_defaults(func=_cmd_network)

    mw = sub.add_parser("mwcnt", help="Build a multi-wall carbon nanotube.")
    mw.add_argument("--shells", type=int, default=2, help="Concentric walls.")
    mw.add_argument("--inner-freq", type=int, default=3,
                    help="Subdivision frequency of the innermost shell.")
    mw.add_argument("--freq-step", type=int, default=2,
                    help="Frequency step between shells; 2 gives ~3.9 Å walls, "
                         "the closest the lattice allows to graphite's 3.4 Å.")
    mw.add_argument("--rings", type=int, default=10, help="Body rings per shell.")
    mw.add_argument("--bond", type=float, default=1.42)
    mw.add_argument("--out", required=True, help="Output path without extension.")
    _add_surface_flags(mw)
    mw.set_defaults(func=_cmd_mwcnt)

    bd = sub.add_parser("bundle", help="Build a hexagonally packed rope of tubes.")
    bd.add_argument("--shells", type=int, default=1,
                    help="Hexagonal shells around the central tube "
                         "(0/1/2 -> 1/7/19 tubes).")
    bd.add_argument("--freq", type=int, default=3, help="Tube diameter control.")
    bd.add_argument("--rings", type=int, default=10, help="Body rings per tube.")
    bd.add_argument("--gap", type=float, default=3.4,
                    help="Wall-to-wall van der Waals gap (Å).")
    bd.add_argument("--bond", type=float, default=1.42)
    bd.add_argument("--out", required=True, help="Output path without extension.")
    _add_surface_flags(bd)
    bd.set_defaults(func=_cmd_bundle)

    an = sub.add_parser(
        "analyse",
        help="Describe a structure file: composition, shape, bonds, rings, "
             "coordination, validation and a verdict.")
    an.add_argument("path", help="Structure file readable by ASE.")
    an.add_argument("--frame", type=int, default=-1,
                    help="Which frame of a trajectory (default -1, the last, "
                         "which for a relaxation is the relaxed one).")
    an.add_argument("--tolerance", type=float, default=0.30,
                    help="Slack (Å) on the covalent-radii sum when inferring "
                         "bonds. This is the one assumption everything else "
                         "rests on, so it is adjustable and is reported back.")
    an.add_argument("--max-ring", type=int, default=None,
                    help="Largest ring to look for (default 10).")
    an.add_argument("--json", default=None,
                    help="Also write the full report as JSON, for scripting.")
    an.set_defaults(func=_cmd_analyse)

    np_ = sub.add_parser(
        "nanoparticle",
        help="Cut a nanoparticle out of an imported .cif and optionally "
             "wrap it in graphitic carbon.",
    )
    np_.add_argument("--cif", default=None,
                     help="The crystal to cut: a .cif, or anything else ASE "
                          "reads. It has to describe a PERIODIC crystal -- a "
                          "molecule has no lattice to repeat.")
    np_.add_argument("--shape", default="sphere",
                     help="Which shape to cut to. --list-shapes prints all "
                          "of them with their parameters.")
    np_.add_argument("--size", type=float, nargs="*", metavar="VALUE",
                     help="Size values in the shape's own parameter order "
                          "(see --list-shapes). Semi-axes and half-lengths "
                          "measured from the centre, in A, never diameters.")
    np_.add_argument("--set", action="append", metavar="NAME=VALUE",
                     help="Set one shape parameter by name, for when the "
                          "positional order is not obvious.")
    np_.add_argument("--hollow", type=float, default=0.0, metavar="THICKNESS",
                     help="Make the shape a hollow cage with this wall "
                          "thickness (A). Every habit has a hollow version "
                          "-- a cage, a box, a rattle -- and they are made "
                          "the same way.")
    np_.add_argument("--list-shapes", action="store_true",
                     help="Print the shape catalogue and exit.")
    np_.add_argument("--centre", default="cell",
                     help="Where the shape's origin lands in the lattice: "
                          "'cell' (on a lattice point), 'void' (the cell's "
                          "body centre) or 'atom:X' (on an atom of element "
                          "X). None is more correct than the others, and for "
                          "a compound this is what decides whether the "
                          "particle is cation- or anion-rich and therefore "
                          "its CHARGE.")
    np_.add_argument("--stoichiometric", action="store_true",
                     help="Trim the over-represented elements back to the "
                          "crystal's ratios, least-coordinated atoms first. "
                          "Off by default because it removes atoms the shape "
                          "asked for. It is the usual recipe and it is a "
                          "heuristic: least bound by neighbour count is not "
                          "least bound by energy.")
    np_.add_argument("--keep-loose", action="store_true",
                     help="Keep atoms the cut left with one bond or none. "
                          "They are artefacts of the cut -- no counterpart "
                          "on a real particle, and they dominate any later "
                          "relaxation -- so they are trimmed by default.")
    np_.add_argument("--max-block-atoms", type=int, default=4_000_000,
                     help="Guard on the crystal block built before cutting.")
    np_.add_argument("--shells", type=int, default=0,
                     help="Graphitic shells to wrap the particle in. 0 "
                          "leaves the bare core; more than one is a "
                          "nano-onion, which is what arc-discharge "
                          "encapsulation produces.")
    np_.add_argument("--gap", type=float, default=3.35,
                     help="Distance from the nearest core atom to the first "
                          "shell (A). 3.35 is graphite's interlayer spacing "
                          "and a van der Waals contact; the carbide formers "
                          "(Fe, Co, Ni, Ti, W...) chemisorb at about 2.1, "
                          "which is a different interface with a different "
                          "electronic answer.")
    np_.add_argument("--interlayer", type=float, default=3.35,
                     help="Spacing between consecutive shells (A).")
    np_.add_argument("--wall-anchor", type=float, default=0.7,
                     help="Stiffness holding each shell on its envelope. "
                          "0.7 is the stiffest value whose bonds stay inside "
                          "the sp2 window; free relaxation gives better "
                          "carbon sitting inside the metal.")
    np_.add_argument("--bond", type=float, default=1.42,
                     help="Target C-C bond length in the shell (A).")
    np_.add_argument("--grid", type=int, default=80,
                     help="Minimum marching-cubes grid points per axis.")
    np_.add_argument("--remesh-iterations", type=int, default=25)
    np_.add_argument("--vacuum", type=float, default=12.0,
                     help="Padding around the finished structure (A).")
    np_.add_argument("--out", default=None,
                     help="Output path without extension.")
    _add_surface_flags(np_, anneal=False)
    np_.set_defaults(func=_cmd_nanoparticle)

    ci = sub.add_parser(
        "crystal-info",
        help="Read a crystal file and report what is in it, without "
             "building anything.",
    )
    ci.add_argument("path", help="The .cif (or other ASE-readable file).")
    ci.add_argument("--family", action="append", metavar="H,K,L",
                    help="Also print the symmetry-equivalent faces of this "
                         "Miller family and its interplanar spacing. The "
                         "normals come from the RECIPROCAL lattice, so for "
                         "anything but a cubic cell they are not parallel to "
                         "the indices: in a calcite-like rhombohedral cell "
                         "the (104) normal is 15.5 deg away from what its "
                         "indices would suggest read as Cartesian "
                         "components. Repeatable.")
    ci.set_defaults(func=_cmd_crystal_info)

    sc = sub.add_parser(
        "scene",
        help="Compose two or more finished structures into one file for "
             "VESTA or Blender. An ILLUSTRATION, not a structure: the "
             "items are placed where they look right, and the bonds and "
             "rings are the items' own, re-indexed rather than "
             "re-guessed.",
    )
    sc.add_argument("paths", nargs="*",
                    help="Structure files, in the order they are laid out. "
                         "Anything ASE reads; a .xyz with its .json sidecar "
                         "beside it keeps the recorded bonds and rings.")
    sc.add_argument("--label", action="append", metavar="NAME",
                    help="A name for the next file, used in the clearance "
                         "report and in the sidecar. One per file or none; "
                         "left out, the filename stem is used.")
    sc.add_argument("--layout", default="row",
                    choices=("row", "stack", "grid", "circle", "none"),
                    help="How to space the items. 'none' leaves every item "
                         "at the origin, for placing them all by hand.")
    sc.add_argument("--gap", type=float, default=8.0,
                    help="Free space between neighbouring items (A), "
                         "measured between their bounding boxes rather than "
                         "their centres, so items of different sizes are "
                         "spaced the same.")
    sc.add_argument("--axis", default="x", choices=("x", "y", "z"),
                    help="Which way a row or a stack runs.")
    sc.add_argument("--columns", type=int, default=0,
                    help="Columns in a grid layout. 0 picks a near-square "
                         "arrangement.")
    sc.add_argument("--translate", action="append", metavar="ITEM:X,Y,Z",
                    help="Nudge one item, in A, on top of the layout. ITEM "
                         "is its label or its 1-based position. Repeatable.")
    sc.add_argument("--rotate", action="append", metavar="ITEM:RX,RY,RZ",
                    help="Rotate one item about its own centre, in degrees. "
                         "Repeatable.")
    sc.add_argument("--scale", action="append", metavar="ITEM:S",
                    help="Scale one item about its own centre. For "
                         "illustration only -- it changes every bond "
                         "length, so a scaled item is recorded as scaled "
                         "and warned about. Repeatable.")
    sc.add_argument("--vacuum", type=float, default=10.0,
                    help="Padding around the whole composition (A).")
    sc.add_argument("--out", default=None,
                    help="Output path without extension. Writes .xyz, "
                         ".json, .cif and a .txt of the report.")
    sc.add_argument("--list-layouts", action="store_true",
                    help="Describe the layouts and exit.")
    sc.set_defaults(func=_cmd_scene)

    rn = sub.add_parser(
        "render",
        help="Render a bundle (or a scene) through Blender. What the "
             "colour MEANS is --colour-by, independently of --style: ring "
             "size, element, which structure of a composition, or "
             "uniform.",
    )
    rn.add_argument("xyz", nargs="?", help="The .xyz of a render bundle.")
    rn.add_argument("--json", default=None,
                    help="The .json sidecar. Default: the .xyz's own name. "
                         "It carries the real bonds, so without it they are "
                         "guessed from distance -- which on a composition "
                         "invents bonds between separate structures.")
    rn.add_argument("--style", default="nature_dark",
                    help="A style from styles.py; --list-styles prints them "
                         "with their backgrounds and default colouring.")
    rn.add_argument("--mode", default="ballstick",
                    choices=("ballstick", "surface", "both"))
    rn.add_argument("--colour-by", "--color-by", dest="colour_by",
                    default=None,
                    help="ring | element | structure | uniform. Left out, "
                         "each style's own default applies -- a cover style "
                         "keeps ring colouring, a figure style takes "
                         "element.")
    rn.add_argument("--background", default=None,
                    help="gradient | solid | transparent | studio. "
                         "Overrides the style's own.")
    rn.add_argument("--floor", dest="floor", action="store_true",
                    default=None, help="Add a ground plane.")
    rn.add_argument("--no-floor", dest="floor", action="store_false",
                    help="Remove the plane a studio background adds.")
    rn.add_argument("--model", default=None,
                    choices=["ballstick", "spacefill", "auto", "licorice",
                             "wireframe"],
                    help="How the structure is drawn. ballstick for a "
                         "lattice, where the connectivity is the "
                         "subject; spacefill for a metal particle, which "
                         "has no pair bonds to draw; AUTO for both in "
                         "one picture -- metals solid, everything else "
                         "open, which is what a carbon-coated metal "
                         "particle actually is.")
    rn.add_argument("--seams", default=None,
                    choices=["stub", "drop", "keep"],
                    help="A periodic structure's bond list records the "
                         "pair and not the image, so a bond across a "
                         "cell face is drawn as a line as long as the "
                         "cell. stub draws a half-bond pointing the way "
                         "the structure continues (the default), drop "
                         "leaves them out, keep reproduces the defect.")
    rn.add_argument("--detail", default=None,
                    choices=["low", "normal", "high", "ultra"],
                    help="Mesh resolution per atom. Chosen from the atom "
                         "count when left out -- an icosphere is 80 "
                         "triangles at the lowest level and 5120 at the "
                         "highest, so a small molecule gets every one and "
                         "a 2000-atom net gets the level where an atom is "
                         "a few pixels across.")
    rn.add_argument("--quality", default=None,
                    choices=["draft", "preview", "print", "cover"],
                    help="Resolution and samples together: draft, "
                         "preview, print (2400 px, 300 dpi across a "
                         "journal column) or cover (4096 px, across a "
                         "page). Keeps --resolution's aspect ratio.")
    rn.add_argument("--bond-finish", default=None, dest="bond_finish",
                    help="A separate finish for the bonds; default is "
                         "the same as --finish.")
    rn.add_argument("--bond-colour", "--bond-color", default=None,
                    dest="bond_colour",
                    help="atoms | style | neutral | auto. Decides the "
                         "bonds' colour independently of the atoms'.")
    rn.add_argument("--finish", default=None,
                    help="Replace every material's character while "
                         "keeping its colour: glass, crystal, glow, neon, "
                         "metal, gold, brushed, chrome, plastic, ceramic, "
                         "clay, matte, wax, iridescent, toon. Works with "
                         "any style and any --colour-by. "
                         "--list-finishes describes them.")
    rn.add_argument("--engine", default=None, choices=["cycles", "eevee"],
                    help="Cycles (the default for every style) path "
                         "traces: real refraction and soft shadows, and "
                         "slow. EEVEE rasterises in seconds, for checking "
                         "a composition -- it needs a GPU context, and "
                         "without one the render falls back to Cycles and "
                         "says so.")
    rn.add_argument("--list-finishes", action="store_true",
                    dest="list_finishes",
                    help="Describe the finishes, and exit.")
    rn.add_argument("--view", default=None,
                    help="Which way to look from: 'auto' (measured -- the "
                         "angle whose silhouette shows the most "
                         "structure), or iso/hero/front/back/left/right/"
                         "top/bottom. Default: auto.")
    rn.add_argument("--camera-fill", type=float, default=None,
                    dest="camera_fill",
                    help="Fraction of the frame the subject fills.")
    rn.add_argument("--lens", type=float, default=None,
                    help="Focal length in mm, overriding the style's.")
    rn.add_argument("--effect", action="append", default=None,
                    dest="effects", metavar="NAME:K=V,...",
                    help="Add a scene effect: laser, arc, resonance, "
                         "orbit, halo, fog or glare. Repeatable. "
                         "--list-effects prints every parameter.")
    rn.add_argument("--no-style-effects", dest="style_effects",
                    action="store_false",
                    help="Drop the effects a cover style brings of its own.")
    rn.add_argument("--list-effects", action="store_true",
                    dest="list_effects",
                    help="Print the effects and their parameters, and exit.")
    rn.add_argument("--atom-scale", type=float, default=1.0,
                    dest="atom_scale")
    rn.add_argument("--bond-scale", type=float, default=1.0,
                    dest="bond_scale")
    rn.add_argument("--resolution", type=int, nargs=2, default=[1920, 1920])
    rn.add_argument("--samples", type=int, default=None,
                    help="Cycles samples; overrides the style's own.")
    rn.add_argument("--transparent-background", action="store_true",
                    dest="transparent_background")
    rn.add_argument("--out", default=None,
                    help="Output image. Default: the .xyz's name with .png.")
    rn.add_argument("--save-blend", default=None, dest="save_blend",
                    help="Also write the assembled scene to this .blend, so "
                         "it can be opened and adjusted by hand.")
    rn.add_argument("--no-render", dest="render", action="store_false",
                    help="Assemble the scene without rendering it. With "
                         "--save-blend or --open, that is the whole point.")
    rn.add_argument("--open", action="store_true",
                    help="Open Blender with the scene assembled instead of "
                         "rendering headless, to adjust it and render from "
                         "there. Needs the Blender application; the bpy "
                         "module has no window.")
    rn.add_argument("--blender", default=None,
                    help="Path to the Blender executable, overriding the "
                         "search (the BLENDER environment variable does the "
                         "same thing for every invocation).")
    rn.add_argument("--print-command", action="store_true",
                    dest="print_command",
                    help="Print the Blender command line and exit, without "
                         "running it.")
    rn.add_argument("--list-styles", action="store_true", dest="list_styles")
    rn.add_argument("--list-colour-modes", "--list-color-modes",
                    action="store_true", dest="list_colour_modes",
                    help="Print the colour modes and backgrounds and exit.")
    rn.set_defaults(func=_cmd_render)

    vl = sub.add_parser("validate",
                        help="Validate an existing structure file (CIF, XYZ, POSCAR…).")
    vl.add_argument("path", help="Path to a structure file readable by ASE.")
    vl.set_defaults(func=_cmd_validate)

    rx = sub.add_parser(
        "relax",
        help="Clean an existing structure's geometry with the valence force "
             "field (bond + angle + non-bonded repulsion). Seconds, not hours.",
        description="Relaxes a structure somebody else made, or one this "
                    "package built and then bent. The topology is FROZEN: the "
                    "bond list is held for the whole minimisation, so this "
                    "cannot change a ring census -- it only moves atoms. It "
                    "also cannot say which of two structures is more stable; "
                    "a valence field has one rest length and one angle per "
                    "coordination and no energy scale worth the name. For "
                    "that, use `relax-request`.",
    )
    rx.add_argument("path", help="Structure file readable by ASE.")
    rx.add_argument("--out", default=None,
                    help="Where to write the relaxed structure "
                         "(default: alongside the input, _relaxed.xyz).")
    rx.add_argument("--bond", type=float, default=1.42,
                    help="Rest bond length in Å (default 1.42, graphitic "
                         "carbon). The angle targets are carbon's whatever "
                         "this is set to, so a non-carbon structure needs an "
                         "external code instead.")
    rx.add_argument("--k-bond", type=float, default=40.0, dest="k_bond",
                    help="Bond force constant (default 40).")
    rx.add_argument("--k-angle", type=float, default=15.0, dest="k_angle",
                    help="Angle force constant (default 15). Must stay a "
                         "substantial fraction of --k-bond: too soft an angle "
                         "term is what lets a wall fold through itself.")
    rx.add_argument("--k-repel", type=float, default=25.0, dest="k_repel",
                    help="Non-bonded repulsion constant (default 25).")
    rx.add_argument("--repel-cutoff", type=float, default=2.2,
                    dest="repel_cutoff",
                    help="Non-bonded repulsion range in Å (default 2.2).")
    rx.add_argument("--cycles", type=int, default=3,
                    help="Neighbour-list rebuilds (default 3).")
    rx.add_argument("--iterations", type=int, default=3000,
                    help="L-BFGS iterations per rebuild (default 3000).")
    rx.add_argument("--tolerance", type=float, default=0.30,
                    help="Covalent-radius slack for guessing bonds, used only "
                         "when the file carries none (default 0.30).")
    rx.set_defaults(func=_cmd_relax)

    rr = sub.add_parser(
        "relax-request",
        help="Write a nanocarbon-dft/1 folder asking an external code to "
             "relax a structure.",
        description="For the question a valence force field cannot answer: "
                    "which geometry is lower in energy. Writes the request "
                    "folder and nothing else -- running it is the job of "
                    "whatever drives the format on the machine with the code.",
    )
    rr.add_argument("path", help="Structure file readable by ASE.")
    rr.add_argument("folder", help="Directory to create and fill.")
    rr.add_argument("--code", default="dftb+",
                    help="Which code to ask (default dftb+).")
    rr.add_argument("--name", default="",
                    help="Label for the job (default: taken from the "
                         "structure, else the folder name).")
    rr.add_argument("--fmax", type=float, default=0.05,
                    help="Force convergence in eV/Å (default 0.05).")
    rr.add_argument("--steps", type=int, default=300,
                    help="Iteration cap (default 300).")
    rr.add_argument("--settings", default=None,
                    help="JSON object merged into the code's settings block, "
                         "e.g. '{\"skf_dir\": \"/opt/skf/3ob\"}'. The "
                         "Slater-Koster path cannot be guessed here: those "
                         "files live wherever the job runs.")
    rr.add_argument("--reason", default="",
                    help="Free text recorded in the request. Say what the "
                         "valence field could not answer -- the folder "
                         "outlives the conversation.")
    rr.set_defaults(func=_cmd_relax_request)

    uc = sub.add_parser(
        "unitcell",
        help="Convert any structure file into a periodic unit cell (CIF + "
             "optionally QE/LAMMPS).",
    )
    uc.add_argument("path", help="Structure file readable by ASE.")
    uc.add_argument("--out", required=True,
                    help="Output path without extension.")
    uc.add_argument("--vacuum", type=float, default=None,
                    help="Padding (Å) per side of each non-periodic axis. "
                         "Defaults to 15 for a slab, 12 otherwise.")
    uc.add_argument("--format", choices=["cif", "qe", "lammps", "both"],
                    default="cif",
                    help="A CIF is always written; this adds simulation "
                         "inputs alongside it.")
    uc.add_argument("--calculation", default="scf",
                    choices=["scf", "relax", "vc-relax", "nscf", "bands"])
    uc.add_argument("--force", action="store_true",
                    help="Export even if validation reports errors.")
    uc.set_defaults(func=_cmd_unitcell)

    sw = sub.add_parser(
        "sweep",
        help="Build a parameter sweep of any mode and write a dataset.",
    )
    sw.add_argument("--mode", required=True, choices=list(MODES),
                    help="Which structure type to sweep.")
    sw.add_argument("--vary", action="append", metavar="NAME=V1,V2,...",
                    help="A parameter to sweep. Repeatable; the product of "
                         "all of them is built, first flag varying slowest.")
    sw.add_argument("--set", action="append", metavar="NAME=VALUE",
                    help="A parameter held fixed across the sweep. "
                         "Repeatable.")
    sw.add_argument("--out", required=True, help="Output directory.")
    sw.add_argument("--format", choices=["qe", "lammps", "both"], default="qe",
                    help="Simulation inputs written per structure.")
    sw.add_argument("--dataset", action="store_true",
                    help="Also write an ML-ready features.csv and a manifest "
                         "alongside per-structure XYZ files.")
    sw.add_argument("--dry-run", action="store_true",
                    help="Print the count, the predicted size and the names, "
                         "then stop. A sweep is where a small mistake becomes "
                         "an expensive one; this is the cheap check.")
    _add_doping_arguments(sw, seed_help="Base RNG seed; each structure gets "
                                        "its own derived seed, so a dataset "
                                        "does not repeat one defect pattern.")
    sw.set_defaults(func=_cmd_sweep)

    dp = sub.add_parser(
        "dopants",
        help="List the heteroatoms available for carbon, and what each does.")
    dp.set_defaults(func=_cmd_dopants)

    gp = sub.add_parser(
        "groups",
        help="List the functional groups, and which elements each can be "
             "rebuilt with.")
    gp.set_defaults(func=_cmd_groups)

    return parser



# ----------------------------------------------------------------------
# nanoparticles: a crystal from somebody else's file, cut to a shape
# ----------------------------------------------------------------------
def _shape_request(args) -> tuple[str, dict]:
    """Read the shape name and its parameters from ``--size`` and ``--set``.

    Two ways in, because the shapes do not share a parameter list. A
    sphere takes one number and a dumbbell takes four, so positional
    ``--size`` values are filled into the catalogue's own order --
    discoverable with ``--list-shapes``, which prints that order -- and
    ``--set name=value`` names them when the order is not obvious or only
    one of them is being changed.
    """
    from ..nanoparticle import shapes as shape_module

    spec = shape_module.SHAPES.get(args.shape)
    if spec is None:
        raise SystemExit(
            f"unknown shape {args.shape!r}; run with --list-shapes to see "
            f"the {len(shape_module.SHAPES)} there are."
        )
    order = list(spec["params"])
    params: dict = {}
    for name, value in zip(order, args.size or [], strict=False):
        params[name] = int(value) if name == "sides" else value
    for item in args.set or []:
        if "=" not in item:
            raise SystemExit(f"--set wants name=value, got {item!r}.")
        name, _, raw = item.partition("=")
        name = name.strip()
        if name not in order:
            raise SystemExit(
                f"shape {args.shape!r} has no parameter {name!r}; it takes "
                f"{', '.join(order)}."
            )
        text = raw.strip()
        if name == "sides":
            params[name] = int(text)
        elif name == "directions":
            params[name] = text
        else:
            params[name] = float(text)
    if len(args.size or []) > len(order):
        raise SystemExit(
            f"shape {args.shape!r} takes {len(order)} size value(s) "
            f"({', '.join(order)}); {len(args.size)} were given."
        )
    return args.shape, params


def _print_shape_catalogue() -> int:
    """Every shape, grouped, with its parameters in positional order."""
    from ..nanoparticle import shapes as shape_module

    titles = {
        "round": "Round cuts -- a shape in the laboratory frame, so the cut "
                 "exposes whatever facets it happens to",
        "block": "Blocks and prisms",
        "facetted": "Facetted habits -- the faces are lattice planes",
        "five-fold": "Five-fold envelopes -- a real particle of these is "
                     "TWINNED, and a single-crystal cut reproduces the "
                     "outline only",
        "composite": "Compositions -- unions and differences of the rest",
    }
    for group, names in shape_module.SHAPE_GROUPS.items():
        print(f"\n{titles[group]}:")
        for name in names:
            params = shape_module.SHAPES[name]["params"]
            listing = ", ".join(f"{key}={value!r}"
                                for key, value in params.items())
            print(f"  {name:22s} {listing}")
    print("\nSizes are semi-axes or half-lengths from the centre, in A, "
          "never diameters.")
    print("--size fills the parameters in the order shown; --set name=value "
          "names one.")
    print("--hollow THICKNESS turns any of them into a cage with that wall.")
    return 0


def _report_particle(atoms, carve_report, coat_report, xyz_path, json_path):
    """Summary printer for a carved particle, coated or not.

    Deliberately NOT ``_report_structure``: that one prints a ring
    census, a bond-angle window and an sp2 verdict, and a gold particle
    has none of those. The carbon numbers appear here only when there is
    carbon, and they describe the shell.
    """
    from ..nanoparticle.quality import particle_quality

    _remember(atoms)
    print(f"Wrote {xyz_path} and {json_path}")
    print(carve_report.summary())
    verdict, why = particle_quality(carve_report)
    print(f"  particle verdict = {verdict.upper()}: {why}")
    if coat_report is not None:
        print(coat_report.summary())
    print(f"  n_atoms     = {len(atoms)}")
    return 0


def _cmd_crystal_info(args):
    """Read a crystal file and say what is in it, without building."""
    from ..nanoparticle.crystal import (
        interplanar_spacing,
        miller_family,
        read_crystal,
    )

    crystal, report = read_crystal(args.path)
    print(report.summary())
    if args.family:
        print()
        for key in args.family:
            indices = tuple(int(value) for value in key.split(","))
            normals = miller_family(crystal.cell.array, indices)
            spacing = interplanar_spacing(crystal.cell.array, indices)
            print(f"  {{{' '.join(str(i) for i in indices)}}}: "
                  f"{len(normals)} symmetry-equivalent face(s), "
                  f"d = {spacing:.4f} A")
            for normal in normals:
                print("      n = ("
                      + " ".join(f"{value:+.4f}" for value in normal) + ")")
    return 0


def _cmd_nanoparticle(args):
    """Carve a nanoparticle out of an imported crystal, and coat it."""
    if args.list_shapes:
        return _print_shape_catalogue()
    if not args.cif:
        raise SystemExit("--cif is required (or use --list-shapes).")
    if not args.out:
        raise SystemExit("--out is required.")

    from ..nanoparticle.build import build_nanoparticle

    name, params = _shape_request(args)
    atoms, crystal_report, carve_report, coat_report = build_nanoparticle(
        args.cif, shape=name, shape_params=params, hollow=args.hollow,
        centre=args.centre, trim_loose=not args.keep_loose,
        stoichiometric=args.stoichiometric, shells=args.shells,
        gap=args.gap, interlayer=args.interlayer, dopant=args.dopant,
        dopant_conc=args.dopant_conc, dopant_site=args.dopant_site,
        codope_spec=(parse_codope_spec(args.codope) if args.codope else ()),
        codope_affinity=args.codope_affinity,
        graft=args.graft, graft_coverage=args.graft_coverage,
        graft_where=args.graft_where, seed=args.seed, vacuum=args.vacuum,
        max_atoms=args.max_block_atoms, bond=args.bond,
        grid_resolution=args.grid,
        remesh_iterations=args.remesh_iterations,
        wall_anchor=args.wall_anchor, roughness=args.roughness,
    )
    print(crystal_report.summary())
    print()
    if args.shells == 0 and (args.dopant or args.codope or args.graft):
        print("! --dopant, --codope and --graft apply to the graphitic "
              "shell, and --shells is 0, so there is nothing to apply them "
              "to. The core is never substituted: a nitrogen in place of a "
              "metal atom is a different compound, not a dopant.")

    xyz_path, json_path = write_render_bundle(atoms, Path(args.out))
    return _report_particle(atoms, carve_report, coat_report,
                            xyz_path, json_path)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _resolve_material(args)
    status = int(args.func(args))
    _maybe_unit_cell(args)
    return status


if __name__ == "__main__":
    sys.exit(main())

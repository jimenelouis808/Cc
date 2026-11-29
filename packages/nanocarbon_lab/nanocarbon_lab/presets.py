"""The catalogue of one-click structures, and how a knee mode reads it.

This is deliberately **not** in :mod:`nanocarbon_lab.gui.app`, where it
lived until a bug that no test could reach: the application read the
Blender representation box (``"ballstick"``) where it meant the
structure mode, so every knee kind kept whatever shape the boxes
happened to hold. A Y node wants circumference 14 and a tetrahedral one
18, so the diamond junction refused outright and the gyroid quietly
built a cell three times the size of the one its own entry documents.

The lesson is the reason for this module. A preset is **data**, and the
map from a preset to a builder's arguments is a **pure function**; only
the widgets need a display. Keeping them here lets the tests build every
preset and check its census against what its entry claims, which is the
check that was missing.

Keys are the parameter names the application registers with ``_var``, so
applying a preset stays a plain loop and the same format serves the
save/load file.
"""

from __future__ import annotations

from typing import Any

from .builders.knee import SOUND_PERIODIC_COIL, default_knee_shape

#: The knee modes whose arguments come from a node table.
KNEE_NODE_MODES = ("schwarzite (knees)", "junction (knees)",
                   "supernetwork (knees)")
#: The knee modes that size themselves from their own arguments.
KNEE_SHAPE_MODES = ("toroid (knees)", "coil (knees)",
                    "coil (knees, periodic)")
KNEE_MODES = KNEE_NODE_MODES + KNEE_SHAPE_MODES

_SIDES, _COIL_K, _PITCH, _RADIUS = SOUND_PERIODIC_COIL

#: Starting values for the boxes the knee modes own. The application
#: initialises its variables from this, so a default stated here is the
#: default the user sees.
KNEE_DEFAULTS: dict[str, float] = {
    "knee_k": 20.0,
    "knee_rows": 9.0,
    # Six knees is the curvature-exact count for a ring: a knee turns the
    # axis 60 degrees and a torus asks for 360.
    "kt_knees": 6.0,
    # Zero means "choose": the builder asks `clean_shapes` for the
    # smallest pair whose census is exact, which is not a number anyone
    # could have typed.
    "kt_k": 0.0,
    "kt_rows": 0.0,
    "kc_radius": float(_RADIUS),
    "kc_pitch": float(_PITCH),
    "kc_sides": float(_SIDES),
    "kc_k": float(_COIL_K),
    "kc_turns": 2.0,
}


def knee_params(mode: str, values: dict[str, Any]) -> dict[str, Any]:
    """Builder arguments for one knee mode, from the parameter values.

    `values` is the flat ``{name: number}`` mapping the application keeps
    and a preset writes into -- not widgets, so this runs without a
    display and the tests call exactly what the application calls.

    A node mode takes its shape from the kind's own table unless the
    values carry one, because the kinds do not share a shape: a Y node
    closes at circumference 14 and a tetrahedral one does not close there
    at all.
    """
    if mode not in KNEE_MODES:
        raise KeyError(f"{mode!r} is not a knee mode.")

    def number(name: str, cast=int):
        return cast(values.get(name, KNEE_DEFAULTS[name]))

    if mode in KNEE_NODE_MODES:
        if mode == "schwarzite (knees)":
            field, kind = "kind", values.get("knee_cell", "primitive")
        elif mode == "junction (knees)":
            field, kind = "kind", values.get("knee_node", "y")
        else:
            field, kind = "net", values.get("knee_net", "super-graphene")
        shape = default_knee_shape(mode, kind)
        circumference = int(values.get("knee_k", (shape or (20, 9))[0]))
        rows = int(values.get("knee_rows", (shape or (20, 9))[1]))
        params = {field: kind, "circumference": circumference,
                  "arm_rows": rows}
        if mode == "schwarzite (knees)" and values.get("knee_double"):
            # The copy in the surface's other labyrinth.
            params["double"] = True
        return params

    if mode == "toroid (knees)":
        return {
            "knees": number("kt_knees"),
            "circumference": number("kt_k") or None,
            "arm_rows": number("kt_rows") or None,
        }

    params = {
        "coil_radius": number("kc_radius", float),
        "pitch": number("kc_pitch", float),
        "sides_per_turn": number("kc_sides"),
        "circumference": number("kc_k"),
    }
    if mode == "coil (knees)":
        # The periodic cell IS one turn, closed on the z-torus, so it
        # takes no turn count.
        params["turns"] = number("kc_turns")
    # The arm lattice is a word, not a number, and only sent when it is
    # not the default -- presets written before it existed stay valid.
    arm = str(values.get("kc_arm", "zigzag"))
    if arm != "zigzag":
        params["arm"] = arm
    return params


# Structures worth having one click away. Keys are parameter names as
# registered with `_var`, so applying a preset is a plain loop and the
# same format serves the save/load file.
PRESETS: dict[str, dict[str, object]] = {
    # --- carbon cages
    "C60 buckyball": {
        "mode_kind": "fullerene", "cage_family": "C60", "cage_freq": 1},
    "C540 giant cage": {
        "mode_kind": "fullerene", "cage_family": "C60", "cage_freq": 3},
    "Nano-onion C60@C240@C540": {
        "mode_kind": "nano-onion", "cage_family": "C60", "cage_freq": 1,
        "onion_shells": 3},
    # --- carbon tubes
    "Capped nanotube": {
        "mode_kind": "capped tube", "rings": 10, "freq": 3, "shape": "straight",
        "roughness": 0.0, "n_sw": 0, "n_dv": 0},
    "N-doped nanotube": {
        "mode_kind": "capped tube", "rings": 10, "freq": 3,
        "dopant": "N", "dopant_conc": 0.03},
    "Double-wall nanotube": {
        "mode_kind": "multi-wall", "mw_shells": 2, "mw_inner": 3, "rings": 10},
    "Seven-tube rope": {
        "mode_kind": "bundle", "bundle_shells": 1, "freq": 3, "rings": 10},
    # The crystalline ring: no disclinations at all. 110 periods of a
    # (5,5) is the smallest that fits the 8% strain budget.
    "Carbon toroid (all hexagons)": {
        "mode_kind": "toroid (polyhex)", "tp_n": 5, "tp_m": 5,
        "tp_periods": 110},
    # The third ring, and the exact one: six knees of two pentagon-heptagon
    # pairs each. A pair turns the axis 30 deg and a torus asks for exactly
    # twelve, so six knees is the whole budget. 1032 atoms, {5: 12,
    # 6: 492, 7: 12}, every disclination alone in hexagons. The knee
    # count is editable and the two shape boxes take 0 for "choose",
    # which asks the builder for the smallest pair whose census is
    # exact -- a question no typed number can ask.
    "Carbon toroid (12 knees, exact)": {
        "mode_kind": "toroid (knees)", "kt_knees": 6, "kt_k": 0, "kt_rows": 0,
        "anneal": 0},
    # The same knee wound on a helix. `nanocoil` winds a finished lattice
    # and refuses a 25 A coil outright; this one is 12 A, D/d 3.73, inside
    # the band the single-wall coil papers report.
    "Nanocoil (knees, D/d 3.7)": {
        "mode_kind": "coil (knees)", "kc_radius": 12.0, "kc_pitch": 12.0,
        "kc_sides": 8, "kc_k": 8, "kc_turns": 2, "kc_arm": "zigzag",
        "anneal": 0},
    # 968 atoms, {6: 456, 7: 24}, sum(6-n) = -24 and not one pentagon --
    # which is what a minimal surface must look like. The meshed route
    # returns 33 pentagons at a comparable cell.
    # One turn of the same coil welded through the cell: periodic along
    # the axis, no rims, D/d 3.86 inside the published single-wall band.
    # 720 atoms, {5: 12, 6: 336, 7: 12} -- a periodic coil cell is a
    # TORUS, so sum(6-n) = 0 and the two come out equal -- and every
    # pentagon and heptagon ringed by hexagons. Until this radius it was
    # R 14.0, 672 atoms, whose two pentagons per knee shared a bond.
    "Nanocoil (knees, periodic, DFT-ready)": {
        "mode_kind": "coil (knees, periodic)", "kc_radius": 15.35,
        "kc_pitch": 15.0, "kc_sides": 6, "kc_k": 10, "kc_arm": "zigzag",
        "anneal": 0},
    # The same cell at a third the size, for calculations that pay per
    # atom. 204 atoms, {5: 12, 6: 78, 7: 12} -- the law's two pairs per
    # knee -- bonds 1.344-1.527 A and angles 105.9-127.9 deg, which is
    # inside the sp2 band the rest of this package judges a wall by.
    # Its D/d is 3.15 and the published single-wall coils sit at 3.5-3.9,
    # so the builder warns: this is a tighter coil than those papers
    # relaxed, not a broken one. Searched rather than guessed, and the
    # smallest shape found that closes AND measures sound -- inside the
    # 3.5-3.9 band the smallest is 300 atoms (10 sides, k = 7, R 11.05,
    # pitch 7.75) and it comes out strained, 1.19-1.66 A bonds, which
    # fails that same band. Fewer atoms is not the only axis.
    # The window is 7.75-8.55 A, so the radius has room to be nudged,
    # and it is worth nudging: the far end is 208 atoms at D/d 3.48,
    # four atoms more for the edge of the published band. This end is
    # the preset because its bonds keep more margin (1.344-1.527 A
    # against 1.333-1.547) on the 1.30-1.55 band.
    # Its pentagons are fused in pairs, and no (6,0) cell has them apart:
    # the smallest with every 5 and 7 isolated is the (7,0) one below.
    "Nanocoil (knees, periodic, smallest)": {
        "mode_kind": "coil (knees, periodic)", "kc_radius": 7.75,
        "kc_pitch": 15.0, "kc_sides": 6, "kc_k": 6, "kc_arm": "zigzag",
        "anneal": 0},
    # --- periodic knee coils with ISOLATED pentagons and heptagons: one
    # hexagon between the two pentagons of a knee, none of the 5s and 7s
    # touching, as in the coils generated separately. Found by measuring
    # the whole periodic family and kept only where the relaxed wall is
    # sp2 (bonds 1.30-1.55 A, angles 100-135 deg), the hole stays open
    # and the turns stay over 2.9 A apart. A series in tube (zigzag (k,0),
    # diameter k x 0.78 A), in pitch and in knees per turn; every one is
    # in MEASURED_PERIODIC_COILS with its numbers.
    "Nanocoil isolated 5/7: (7,0), 6 knees, p 14 (smallest)": {
        "mode_kind": "coil (knees, periodic)", "kc_radius": 8.95,
        "kc_pitch": 14.0, "kc_sides": 6, "kc_k": 7, "kc_arm": "zigzag",
        "anneal": 0},
    "Nanocoil isolated 5/7: (8,0), 6 knees, p 17": {
        "mode_kind": "coil (knees, periodic)", "kc_radius": 12.5,
        "kc_pitch": 17.0, "kc_sides": 6, "kc_k": 8, "kc_arm": "zigzag",
        "anneal": 0},
    "Nanocoil isolated 5/7: (9,0), 6 knees, p 16": {
        "mode_kind": "coil (knees, periodic)", "kc_radius": 12.6,
        "kc_pitch": 16.0, "kc_sides": 6, "kc_k": 9, "kc_arm": "zigzag",
        "anneal": 0},
    "Nanocoil isolated 5/7: (10,0), 6 knees, p 19": {
        "mode_kind": "coil (knees, periodic)", "kc_radius": 15.2,
        "kc_pitch": 19.0, "kc_sides": 6, "kc_k": 10, "kc_arm": "zigzag",
        "anneal": 0},
    "Nanocoil isolated 5/7: (11,0), 6 knees, p 16": {
        "mode_kind": "coil (knees, periodic)", "kc_radius": 15.9,
        "kc_pitch": 16.0, "kc_sides": 6, "kc_k": 11, "kc_arm": "zigzag",
        "anneal": 0},
    "Nanocoil isolated 5/7: (12,0), 6 knees, p 15": {
        "mode_kind": "coil (knees, periodic)", "kc_radius": 18.35,
        "kc_pitch": 15.0, "kc_sides": 6, "kc_k": 12, "kc_arm": "zigzag",
        "anneal": 0},
    "Nanocoil isolated 5/7: (8,0), 8 knees, p 16": {
        "mode_kind": "coil (knees, periodic)", "kc_radius": 11.9,
        "kc_pitch": 16.0, "kc_sides": 8, "kc_k": 8, "kc_arm": "zigzag",
        "anneal": 0},
    "Nanocoil isolated 5/7: (8,0), 8 knees, p 20": {
        "mode_kind": "coil (knees, periodic)", "kc_radius": 11.9,
        "kc_pitch": 20.0, "kc_sides": 8, "kc_k": 8, "kc_arm": "zigzag",
        "anneal": 0},
    "Nanocoil isolated 5/7: (12,0), 8 knees, p 17": {
        "mode_kind": "coil (knees, periodic)", "kc_radius": 16.95,
        "kc_pitch": 17.0, "kc_sides": 8, "kc_k": 12, "kc_arm": "zigzag",
        "anneal": 0},
    "Nanocoil isolated 5/7: (10,0), 10 knees, p 16": {
        "mode_kind": "coil (knees, periodic)", "kc_radius": 14.6,
        "kc_pitch": 16.0, "kc_sides": 10, "kc_k": 10, "kc_arm": "zigzag",
        "anneal": 0},
    "Nanocoil isolated 5/7: (11,0), 12 knees, p 19": {
        "mode_kind": "coil (knees, periodic)", "kc_radius": 16.85,
        "kc_pitch": 19.0, "kc_sides": 12, "kc_k": 11, "kc_arm": "zigzag",
        "anneal": 0},
    # Armchair arms, the lattice of the separately generated coils. Only
    # (5,5) at six knees has isolated windows, at 540 and 780 atoms; the
    # 540 opens at a 9-10 A pitch where the turns touch (2.2 A), so this
    # is the one: an open coil, D/d 5.3.
    "Nanocoil isolated 5/7: (5,5) armchair, 6 knees, p 13.5": {
        "mode_kind": "coil (knees, periodic)", "kc_radius": 18.3,
        "kc_pitch": 13.5, "kc_sides": 6, "kc_k": 5, "kc_arm": "armchair",
        "anneal": 0},
    "Schwarz P (knees, no pentagons)": {
        "mode_kind": "schwarzite (knees)", "knee_cell": "primitive",
        "knee_k": 20, "knee_rows": 9, "anneal": 0},
    # Eight of those tetrahedral nodes on the diamond lattice: 1440
    # atoms, {6: 608, 7: 96}, sum(6-n) = -96 = 6*chi at genus 9, and not
    # one pentagon. The D surface is what the schwarzite figures call
    # D216; this is its conventional cubic cell.
    "Schwarz D (knees, no pentagons)": {
        "mode_kind": "schwarzite (knees)", "knee_cell": "diamond",
        "knee_k": 18, "knee_rows": 5, "anneal": 0},
    # The third minimal surface, and its node is the SAME planar Y as the
    # junction preset below: srs is 3-coordinate, and three unit vectors
    # at 120 deg have no choice but to be coplanar. 1744 atoms,
    # {6: 816, 7: 48}, sum(6-n) = -48 at genus 5. It wants a fatter tube
    # than P or D -- its arms leave at 120 deg rather than 109.47, so the
    # saddle is tighter and every narrower cell relaxes to a broken wall.
    "Gyroid (knees, no pentagons)": {
        "mode_kind": "schwarzite (knees)", "knee_cell": "gyroid",
        "knee_k": 20, "knee_rows": 5, "anneal": 0},
    # Hexagonal diamond, the D surface's hexagonal polytype: the diamond
    # node in two mirror-related orientations, so each is built as the
    # diamond node and turned. 1440 atoms in a 21.2 x 36.7 x 34.6 A
    # orthohexagonal cell, {6: 608, 7: 96}, bonds 1.376-1.431 A, every
    # heptagon in negative curvature. The geodesic super-lonsdaleite is
    # 5760 atoms: this is the sphere-free version, a quarter of them.
    "Hexagonal D, lonsdaleite (knees, no spheres)": {
        "mode_kind": "schwarzite (knees)", "knee_cell": "lonsdaleite",
        "knee_k": 18, "knee_rows": 5, "anneal": 0},
    # The bcc net, the I-WP surface's labyrinth: eight arms per node, and
    # only a fat tube (36 round) leaves room between them. 3624 atoms,
    # {5: 48, 6: 1632, 7: 120}, 1.370-1.515 A; the pentagons are the
    # convex <100> poles, 100 % placed. Sphere-free but NOT smaller: the
    # geodesic super-bcc is 1440 atoms on a thinner tube.
    "I-WP, bcc net (knees, no spheres)": {
        "mode_kind": "schwarzite (knees)", "knee_cell": "bcc",
        "knee_k": 36, "knee_rows": 13, "anneal": 0},
    # Two networks woven through each other, one in each labyrinth of the
    # surface, never bonded (assemblies.interpenetrate). Double diamond:
    # the second net at (1/2, 1/2, 1/2), seven-row arms so two tubes pass
    # -- 7488 atoms, 4.39 A between the networks (graphite: 3.35), each
    # network clean, 1.417-1.492 A. Five rows fuse them (0.65 A).
    "Double diamond (knees, interpenetrated)": {
        "mode_kind": "schwarzite (knees)", "knee_cell": "diamond",
        "knee_k": 18, "knee_rows": 7, "knee_double": True, "anneal": 0},
    # Double gyroid: the second srs net is the inversion of the first, the
    # other hand, so the pair is achiral. The knee gyroid only clears at
    # nine-row arms, which leaves a wide 26.8 A between the networks:
    # 11168 atoms. The geodesic double gyroid below is the compact one.
    "Double gyroid (knees, interpenetrated)": {
        "mode_kind": "schwarzite (knees)", "knee_cell": "gyroid",
        "knee_k": 20, "knee_rows": 9, "knee_double": True, "anneal": 0},
    # The compact super-srs (m=1, freq 4, window 3) and its inversion:
    # 5696 atoms, 5.05 A between the networks, each clean 1.370-1.466 A.
    # Double primitive: super-cubic and its copy at the body centre, both
    # P labyrinths. 1216 atoms in a 24.9 A cell, 3.74 A between the
    # networks, each clean 1.366-1.469 A. The knee P cannot do it: with
    # arms long enough to clear 3 A its wall breaks (1.56 A bonds).
    "Double primitive (geodesic, interpenetrated)": {
        "mode_kind": "superstructure (geodesic)", "gd_n": 0, "gd_wr": 1,
        "gd_graph": "super-cubic", "gd_m": 2, "gd_freq": 2, "gd_rows": 2,
        "gd_double": True, "anneal": 0},
    "Double gyroid (geodesic, interpenetrated)": {
        "mode_kind": "superstructure (geodesic)", "gd_n": 0, "gd_wr": 3,
        "gd_graph": "super-srs", "gd_m": 1, "gd_freq": 4, "gd_rows": 1,
        "gd_double": True, "anneal": 0},
    # The same Y node repeated on a honeycomb instead of standing
    # alone: 920 atoms, {6: 432, 7: 24}, sum(6-n) = -24 = 12(V-E), and
    # bonds 1.408-1.436 A -- the tightest of anything this route builds.
    "Super-graphene (knees, tubes on a honeycomb)": {
        "mode_kind": "supernetwork (knees)", "knee_net": "super-graphene",
        "knee_k": 22, "knee_rows": 5, "anneal": 0},
    # A sheet of planar crossings. 180 atoms, {5: 4, 6: 68, 7: 16} --
    # the pentagons are the poles of each crossing and belong there.
    # The Goldberg-Coxeter route (builders/goldberg.py): flat graphene
    # patches on a coarse polyhedral map, defects only at its vertices --
    # the construction of Mackay & Terrones (1991) and Koshino & Aoki
    # (2016). Measured: P at m=4 is 768 atoms, {6: 368, 8: 12}, bonds
    # 1.405-1.423 A, clean, every octagon in negative curvature -- the
    # knee P at a comparable size is strained (1.417-1.540). The
    # super-square at m=3 is 468 atoms, {5: 4, 6: 220, 8: 8}, bonds
    # 1.404-1.436, clean -- against the knee super-square's 1.374-1.505,
    # strained. Both have zero-length arms: the crossings are fused
    # truncated octahedra, not nodes joined by tubes.
    "Schwarz P (Goldberg, 12 octagons)": {
        "mode_kind": "superstructure (Goldberg)", "gb_n": 0, "gb_kind": "primitive",
        "gb_m": 4, "gb_class2": False, "anneal": 0},
    "Schwarz P (Goldberg, small, DFT-ready)": {
        "mode_kind": "superstructure (Goldberg)", "gb_n": 0, "gb_kind": "primitive",
        "gb_m": 2, "gb_class2": False, "anneal": 0},
    # Schwarz D from Vanderbilt & Tersoff's C168 (PRL 68, 511, 1992),
    # rebuilt from their Table I and used as a coarse Klein {3,7} map:
    # 96 heptagons per cubic cell and nothing else. GC(1,1) IS C168
    # (672 atoms, bonds 1.406-1.455 A); GC(2,0) is 896 atoms, clean.
    # GC(1,0) is the all-heptagon cell -- see "heptanene" in CLAUDE.md.
    "Schwarz D (Goldberg, C168 family)": {
        "mode_kind": "superstructure (Goldberg)", "gb_n": 0, "gb_kind": "diamond",
        "gb_m": 1, "gb_class2": True, "anneal": 0},
    "Schwarz D (Goldberg, 896 atoms)": {
        "mode_kind": "superstructure (Goldberg)", "gb_n": 0, "gb_kind": "diamond",
        "gb_m": 2, "gb_class2": False, "anneal": 0},
    # GC(2,0) of the D map relaxes to a = 24.74 A, faujasite's cubic cell.
    # Commensurate, NOT a validated ZTC model: it carries 112 C per
    # supercage against the 63-72 measured, and the ZTC literature
    # disputes that real ZTCs are schwarzites at all. See CLAUDE.md.
    "FAU-commensurate D wall (Goldberg GC(2,0), a = 24.74 A)": {
        "mode_kind": "superstructure (Goldberg)", "gb_n": 0,
        "gb_kind": "diamond", "gb_m": 2, "gb_class2": False, "anneal": 0},
    # Chiral GC (goldberg.chiral_subdivide); (m, n) and (n, m) are mirror
    # images. Measured clean: P (3,1) 624 atoms 1.417-1.432 A, the
    # tightest P cell here; D (2,1) 1568 atoms 1.407-1.468 A.
    "Schwarz P chiral (Goldberg GC(3,1))": {
        "mode_kind": "superstructure (Goldberg)", "gb_kind": "primitive",
        "gb_m": 3, "gb_n": 1, "gb_class2": False, "anneal": 0},
    "Schwarz D chiral (Goldberg GC(2,1))": {
        "mode_kind": "superstructure (Goldberg)", "gb_kind": "diamond",
        "gb_m": 2, "gb_n": 1, "gb_class2": False, "anneal": 0},
    "Heptanene on Schwarz D (all heptagons)": {
        "mode_kind": "superstructure (Goldberg)", "gb_n": 0, "gb_kind": "diamond",
        "gb_m": 1, "gb_class2": False, "anneal": 0},
    # Octahedral frames (builders/frame.py): truncated-octahedron nodes,
    # prism arms, refined into graphene. Measured: every defect isolated
    # and on its own side of the curvature, the census the minimum each
    # node allows. The cube cage is the one cage the knee route cannot
    # build at all (a convex corner never balances): here each corner
    # carries six pentagons outside and twelve heptagons in its necks.
    #   cube cage       m=3 rows=2  5616 atoms  1.343-1.517 A  clean
    #   adamantane cage m=2 rows=1  2400 atoms  1.350-1.486 A  clean
    #   super-cubic     m=4 rows=2  1536 atoms  1.343-1.470 A  clean
    #   super-diamond   m=3 rows=1  4320 atoms  1.367-1.497 A  clean
    # Geodesic-sphere nodes and antiprism arms (builders/geodesic.py), the
    # deltahedral carrier: every coarse triangle near-equilateral, so the
    # graphene between defects is unsheared. Measured, m=2, rows=1, all
    # clean and 100 % placed (pentagons on the nodes' convex outside,
    # heptagons in the necks):
    #   icosahedron   freq 2   5280 atoms  1.376-1.463 A
    #   cube          freq 2   3136        1.391-1.444
    #   dodecahedron  freq 2   7840        1.394-1.442
    #   tetrahedron   freq 4   5120        1.371-1.494
    #   octahedron    freq 4   7680        1.361-1.498
    #   C60 of tubes  freq 2  23520        1.391-1.465
    **{label: {"mode_kind": "superstructure (geodesic)", "gd_n": 0, "gd_wr": 1, "gd_graph": graph,
               "gd_m": 2, "gd_freq": freq, "gd_rows": 1, "anneal": 0}
       for label, graph, freq in (
           ("Icosahedral cage (geodesic, clean)", "super-icosahedron", 2),
           ("Cubic cage (geodesic, clean)", "super-cube", 2),
           ("Dodecahedral cage (geodesic, clean)", "super-dodecahedron", 2),
           ("Tetrahedral cage (geodesic, clean)", "super-tetrahedron", 4),
           ("Octahedral cage (geodesic, clean)", "super-octahedron", 4),
           ("Superfullerene C60 (geodesic, clean)", "superfullerene-C60", 2),
       )},
    # The projected tesseract, one sphere frame per node, frequency 6,
    # two antiprism rows: 14784 atoms, {5: 192, 7: 384}, 1.403-1.439 A,
    # clean and 100 % placed. The octahedral frame was broken at every size.
    "Hypercube cage (geodesic, clean)": {
        "mode_kind": "superstructure (geodesic)", "gd_n": 0, "gd_wr": 1,
        "gd_graph": "super-hypercube", "gd_m": 1, "gd_freq": 6,
        "gd_rows": 2, "anneal": 0},
    # The Archimedean audit, every one clean and 100 % placed:
    #   icosidodecahedron      freq 2, m=2, 1 row   12480  1.393-1.449 A
    #   truncated tetrahedron  freq 4, m=1, 2 rows   4056  1.336-1.500
    #   truncated octahedron   freq 4, m=1, 2 rows   8112  1.346-1.512
    **{label: {"mode_kind": "superstructure (geodesic)", "gd_n": 0, "gd_wr": 1,
               "gd_graph": graph, "gd_m": m, "gd_freq": freq,
               "gd_rows": rows, "anneal": 0}
       for label, graph, m, freq, rows in (
           ("Icosidodecahedral cage (geodesic, clean)",
            "super-icosidodecahedron", 2, 2, 1),
           ("Truncated-tetrahedral cage (geodesic, clean)",
            "super-truncated-tetrahedron", 1, 4, 2),
           ("Truncated-octahedral cage (geodesic, clean)",
            "super-truncated-octahedron", 1, 4, 2),
           ("Rhombicuboctahedral cage (geodesic, clean)",
            "super-rhombicuboctahedron", 1, 6, 2),
           # Generated by Wythoff's kaleidoscope (builders/wythoff.py);
           # no other catalogue here has these four. Clean, 100 %:
           #   truncated icosidodecahedron  m=1  11760  1.361-1.450 A
           #   truncated cuboctahedron  m=1 2 rows  16224  1.375-1.457
           #   rhombicosidodecahedron  m=2  24960  1.387-1.458
           #   truncated dodecahedron  m=2  23520  1.393-1.451
           ("Truncated-icosidodecahedral cage (Wythoff, clean)",
            "wythoff-truncated-icosidodecahedron", 1, 2, 1),
           ("Truncated-cuboctahedral cage (Wythoff, clean)",
            "wythoff-truncated-cuboctahedron", 1, 4, 2),
           ("Rhombicosidodecahedral cage (Wythoff, clean)",
            "wythoff-rhombicosidodecahedron", 2, 2, 1),
           ("Truncated-dodecahedral cage (Wythoff, clean)",
            "wythoff-truncated-dodecahedron", 2, 2, 1),
       )},
    # Nets only the geodesic carrier builds (geodesic.GEODESIC_NETS), and
    # the supertube. Measured clean, 100 % placed:
    #   super-bcc       freq 3, m=2, 1 row    1440  1.341-1.496 A   75 s
    #   super-kagome    freq 2, m=2, 1 row    2496  1.388-1.450      7 min
    #   super-srs       freq 2, m=2, 1 row    3136  1.367-1.475     12 min
    # Supertubes, measured over TWO axial periods (the geodesic route now
    # takes one, half these atoms; see GEODESIC_NETS):
    #   supertube-(4,4) freq 4, m=1, 2 rows  10816  1.358-1.483     45 min
    #   supertube-(5,5) freq 4, m=1, 2 rows  13520  1.381-1.448    1.7 h
    #   supertube-(6,6) freq 4, m=1, 2 rows  16224  1.346-1.505    2.6 h
    #   supertube-(8,0) freq 4, m=1, 2 rows  21632  1.334-1.503    2.4 h
    #   supertube-(6,0) freq 6, m=1, 2 rows  35424  1.345-1.478      4 h
    #   supertube-(8,8) freq 6, m=1, 2 rows  47232  1.345-1.487    6.8 h
    # and over ONE period, which is what the presets build now:
    #   supertube-(8,0) freq 4, m=1, 2 rows  10816  1.337-1.503     42 min
    #   supertube-(4,4) freq 4, m=1, 2 rows   5408  1.353-1.506     24 min
    #   supertube-(5,5) freq 4, m=1, 2 rows   6760  1.382-1.448     17 min
    #   supertube-(6,6) freq 4, m=1, 2 rows   8112  1.338-1.492
    #   supertube-(8,8) freq 6, m=1, 2 rows  23616  1.349-1.481    3.8 h
    #   supertube-(10,0) freq 6, m=1, 2 rows 29520  1.343-1.499    5.6 h
    #   supertorus-(4,0) freq 4, m=1, 2 rows 48272  1.348-1.508     42 min
    #   supertube-(6,0) freq 2, m=1, 1 row    2352  1.372-1.472      4 min
    #     (94 % placed; at freq 2 two rows are strained, 2784 atoms)
    **{label: {"mode_kind": "superstructure (geodesic)", "gd_n": 0, "gd_wr": 1,
               "gd_graph": graph, "gd_m": m, "gd_freq": freq,
               "gd_rows": rows, "anneal": 0}
       for label, graph, m, freq, rows in (
           ("Super-bcc (geodesic, clean)", "super-bcc", 2, 3, 1),
           ("Super-kagome (geodesic, clean)", "super-kagome", 2, 2, 1),
           ("Super-srs, gyroid net (geodesic, clean)", "super-srs", 2, 2, 1),
           ("Supertube (4,4) (geodesic, clean, slow)", "supertube-(4,4)",
            1, 4, 2),
           ("Supertube (5,5) (geodesic, clean, slow)", "supertube-(5,5)",
            1, 4, 2),
           ("Supertube (6,6) (geodesic, clean, slow)", "supertube-(6,6)",
            1, 4, 2),
           ("Supertube (8,0) (geodesic, clean, slow)", "supertube-(8,0)",
            1, 4, 2),
           ("Supertube (6,0) (geodesic, clean)", "supertube-(6,0)",
            1, 2, 1),
           ("Supertube (8,8) (geodesic, clean, slow)", "supertube-(8,8)",
            1, 6, 2),
           ("Supertube (10,0) (geodesic, clean, slow)", "supertube-(10,0)",
            1, 6, 2),
           ("Supertorus (4,0) (geodesic, clean, slow)", "supertorus-(4,0)",
            1, 4, 2),
           ("Super-lonsdaleite (geodesic, clean, slow)",
            "super-lonsdaleite", 2, 3, 1),
       )},
    # Compact nodes: the largest window the arm angles allow, at m=1, so
    # the node is about the tube's size (node/tube radius ratio ~0.86 f/r).
    # Measured clean:
    #   super-graphene  f6 r5  3048 atoms  ratio 1.03  1.363-1.481 A  100 %
    #   super-srs       f4 r3  2848        1.15        1.370-1.466    100 %
    #   cube cage       f6 r4  5616        1.29        1.390-1.457    100 %
    #   dodecahedron    f6 r4 14040        1.29        1.400-1.465    100 %
    #   super-cubic     f6 r4   684        1.29        1.394-1.437    100 %
    #   super-square    f6 r4   696        1.29        1.380-1.457    100 %
    #   tetrahedron     f8 r3  4902        2.29        1.374-1.464     99 %
    #   octahedron      f8 r3  7244        2.29        1.354-1.478     99 %
    #   hypercube       f6 r2 16704        2.58        1.377-1.456    100 %
    **{label: {"mode_kind": "superstructure (geodesic)", "gd_n": 0,
               "gd_wr": wr, "gd_graph": graph, "gd_m": 1, "gd_freq": freq,
               "gd_rows": 1, "anneal": 0}
       for label, graph, freq, wr in (
           ("Super-graphene (geodesic, compact)", "super-graphene", 6, 5),
           ("Super-srs (geodesic, compact)", "super-srs", 4, 3),
           ("Cubic cage (geodesic, compact)", "super-cube", 6, 4),
           ("Dodecahedral cage (geodesic, compact)", "super-dodecahedron",
            6, 4),
           ("Super-cubic (geodesic, compact)", "super-cubic", 6, 4),
           ("Super-square (geodesic, compact)", "super-square", 6, 4),
           ("Tetrahedral cage (geodesic, compact)", "super-tetrahedron", 8, 3),
           ("Octahedral cage (geodesic, compact)", "super-octahedron", 8, 3),
           ("Hypercube cage (geodesic, compact)", "super-hypercube", 6, 2),
       )},
    # m=1, two rows: 4128 atoms, {5: 96, 7: 240}, 1.345-1.504 A, clean.
    # One row measured clean once (1.355-1.483) and strained (1.325-1.523)
    # after the frame fit's starts changed: at one row the verdict
    # depends on the fit, at two it does not.
    "Cuboctahedral cage (geodesic, clean)": {
        "mode_kind": "superstructure (geodesic)", "gd_n": 0, "gd_wr": 1,
        "gd_graph": "super-cuboctahedron", "gd_m": 1, "gd_freq": 4,
        "gd_rows": 2, "anneal": 0},
    # The same carrier in a periodic cell, scanned. m=2, rows=1, measured
    # clean and 100 % placed:
    #   super-square   freq 2   416 atoms  1.367-1.473 A  {5:4, 7:16}
    #   super-cubic    freq 2   464        1.401-1.442    {7:24}
    #   super-graphene freq 2  1568        1.342-1.506    {5:24, 7:48}
    #   super-diamond  freq 3  5760        1.341-1.511    18 min
    #   super-fcc      freq 4  5120        1.340-1.505    13 min
    **{label: {"mode_kind": "superstructure (geodesic)", "gd_n": 0, "gd_wr": 1, "gd_graph": graph,
               "gd_m": 2, "gd_freq": freq, "gd_rows": 1, "anneal": 0}
       for label, graph, freq in (
           ("Super-cubic (geodesic, clean)", "super-cubic", 2),
           ("Super-square (geodesic, clean)", "super-square", 2),
           ("Super-diamond (geodesic, clean, slow)", "super-diamond", 3),
           ("Super-fcc (geodesic, clean, slow)", "super-fcc", 4),
       )},
    "Cube cage (frame, exact corners)": {
        "mode_kind": "superstructure (frame)", "fr_kind": "cube cage",
        "fr_m": 3, "fr_rows": 2, "fr_class2": False, "anneal": 0},
    "Adamantane cage (frame)": {
        "mode_kind": "superstructure (frame)", "fr_kind": "adamantane cage",
        "fr_m": 2, "fr_rows": 1, "fr_class2": False, "anneal": 0},
    "Super-cubic (frame, square tubes)": {
        "mode_kind": "superstructure (frame)", "fr_kind": "super-cubic",
        "fr_m": 4, "fr_rows": 2, "fr_class2": False, "anneal": 0},
    "Super-diamond (frame, hexagonal tubes)": {
        "mode_kind": "superstructure (frame)", "fr_kind": "super-diamond",
        "fr_m": 3, "fr_rows": 1, "fr_class2": False, "anneal": 0},
    "Super-square (Goldberg, octagons)": {
        "mode_kind": "superstructure (Goldberg)", "gb_n": 0, "gb_kind": "super-square",
        "gb_m": 3, "gb_class2": False, "anneal": 0},
    "Super-square (knees, tubes on a square net)": {
        "mode_kind": "supernetwork (knees)", "knee_net": "super-square",
        "knee_k": 12, "knee_rows": 5, "anneal": 0},
    # --- the same two nets shaped for ADSORPTION rather than for the
    # bond spread. See `builders.knee.ADSORPTION_SHAPE_TABLES` for the
    # measurements and for why only these two gain anything: for
    # Schwarz D and super-graphene the bond-spread shape already is
    # the best uptake measured, so they have no second entry.
    #
    # Schwarz P with a 7-row arm instead of 9: the cell drops from
    # 31.9 to 22.4 A and the free channel from 14.61 to 9.17, which
    # takes H2 uptake at 77 K from 352 to 1037 mol/kg/MPa. 488 atoms,
    # {6: 216, 7: 24}, the same -24 the genus fixes. Still the weakest
    # of the crystalline family, and worth having because it is the
    # crystalline super-cubic -- the meshed catalogue's name for this
    # exact object.
    "Schwarz P (knees, for adsorption)": {
        "mode_kind": "schwarzite (knees)", "knee_cell": "primitive",
        "knee_k": 20, "knee_rows": 7, "anneal": 0},
    # The square net's default is too TIGHT, not too wide: 4.74 A of
    # channel against sigma = 3.18 A for H2 on carbon. A 7-row arm
    # opens it to 10.49 and takes uptake from 3137 to 4496. 372 atoms,
    # {5: 4, 6: 164, 7: 16} -- four pentagons at the crossing poles,
    # where they belong, and -12 as its V-E fixes.
    "Super-square (knees, for adsorption)": {
        "mode_kind": "supernetwork (knees)", "knee_net": "super-square",
        "knee_k": 12, "knee_rows": 7, "anneal": 0},
    # 536 atoms, {6: 240, 7: 6} and not one pentagon -- exactly the six
    # heptagons Gauss-Bonnet asks of a three-arm node, where the meshed
    # route returns fifty pentagons and thirty-eight heptagons. Bonds
    # 1.410-1.431 A, the tightest of any junction here.
    "Y junction (knees, six heptagons)": {
        "mode_kind": "junction (knees)", "knee_node": "y", "knee_k": 14,
        "knee_rows": 9, "anneal": 0},
    # The one node here whose PENTAGONS are right: a four-way planar
    # crossing has a pillow above and below the crossing point that is
    # genuinely positively curved. 780 atoms, {5: 4, 6: 328, 7: 16},
    # sum(6-n) = -12, and all twenty disclinations on the correct side.
    "X junction (knees, four poles + sixteen crotches)": {
        "mode_kind": "junction (knees)", "knee_node": "x", "knee_k": 20,
        "knee_rows": 9, "anneal": 0},
    # The Schwarz D node standing alone rather than tiled: four arms at
    # 109.47 deg, twelve heptagons, no pentagon.
    "Diamond junction (knees, twelve heptagons)": {
        "mode_kind": "junction (knees)", "knee_node": "tetrahedral",
        "knee_k": 18, "knee_rows": 9, "anneal": 0},
    "Carbon toroid (R/r = 4)": {
        "mode_kind": "toroid", "tor_major": 20.0, "tor_minor": 5.0,
        "anneal": 0},
    # The only disclination the sector cut places cleanly: one apex
    # pentagon, 210 hexagons, bonds 1.391–1.420 Å.
    "Nanocone (112.9°, one pentagon)": {
        "mode_kind": "nanocone", "nc_pent": 1, "nc_radius": 22.0,
        "nc_strict": True},
    # --- 2D carbon allotropes
    # Pentagons and heptagons only, no hexagons: the lattice published as
    # pentaheptite. The catalogue entry is an exact cover, so its census
    # is exact rather than whatever the rules let through.
    "Haeckelite R5,7 sheet": {
        "mode_kind": "haeckelite", "hk_pattern": "r57", "hk_nx": 4,
        "hk_ny": 4},
    "Haeckelite R5,7 tube": {
        "mode_kind": "haeckelite tube", "ht_pattern": "r57", "ht_nx": 12,
        "ht_ny": 4, "ht_roll": "a"},
    # A trivalent net of nothing but heptagons: the one entry here whose
    # answer is a proof rather than a structure. `hp_strict` is False on
    # purpose. Applying a preset BUILDS immediately, and under strict the
    # builder refuses by design -- so selecting this preset fired its
    # refusal as an error dialog before the window had drawn anything,
    # which is the worst possible way to deliver a result. Unticked, it
    # returns the strained lattice to look at, and the panel's own text
    # plus `sp2 verdict` carry the finding. Tick the box to see the
    # refusal in full.
    "Heptanene (Klein quartic, genus 3)": {
        "mode_kind": "heptanene", "hp_strict": False},
    # --- coils. Two routes, and they are not interchangeable, so the
    # names say which. One preset each; the old menu carried three
    # meshed coils differing only in radius and turn count, which is a
    # parameter sweep rather than three structures.
    #
    # The **rolled lattice** winds a real (n, m) nanotube: every ring is
    # a hexagon and the wall is graphitic. Bending a finished lattice can
    # only stretch it, so the coil has to be wide -- which is why real
    # carbon nanocoils are tens to hundreds of Å across.
    "Nanocoil (graphitic, rolled lattice)": {
        "mode_kind": "nanocoil", "cnt_shape": "helix", "cnt_n": 5, "cnt_m": 5,
        "coil_radius": 45.0, "coil_pitch": 12.0, "coil_turns": 2.0,
        "n_sw": 0, "n_dv": 0, "roughness": 0.0},
    # The **meshed wall** route fits a surface to the helix and tiles it,
    # so it reaches any radius -- but what it tiles with is an amorphous
    # CVD-like network, not a rolled lattice. `anneal` is 0 and must
    # stay 0: on a curved surface the 5-7 pairs ARE how the net covers
    # its curvature, and annealing them away leaves the survivors to
    # carry all of it. Measured on this Y junction, 80 sweeps widen the
    # bond spread from 0.0136 to 0.0175 Å.
    "Nanocoil (meshed wall)": {
        "mode_kind": "coil (relaxed)", "coil_radius": 18.0, "coil_pitch": 13.0,
        "coil_turns": 2.0, "coil_tube_radius": 4.5, "anneal": 0,
        "roughness": 0.0, "n_sw": 0, "n_dv": 0},
    # The one that goes into a plane-wave code: one turn closed on the
    # z-torus, so it is a cell and not a fragment with two dangling ends.
    # Six sides, because seen down its axis a real single-wall coil is a
    # POLYGON -- Liu et al. show the (6,6) as a hexagonal torus -- and at
    # D/d = 3.92 the hexagon puts 85% of its disclinations on the correct
    # side against the smooth helix's 68%.
    "Nanocoil (periodic cell, DFT)": {
        "mode_kind": "coil (periodic, DFT)", "coil_radius": 8.75,
        "coil_pitch": 9.6, "coil_tube_radius": 3.0, "coil_sides": 6,
        "roughness": 0.0, "n_sw": 0, "n_dv": 0},
    # --- junctions and periodic 3D carbon
    "Y junction": {
        "mode_kind": "junction", "j_kind": "Y", "j_radius": 6.0,
        "j_arm": 22.0, "j_blend": 4.0, "anneal": 0},
    "Gyroid schwarzite": {
        "mode_kind": "schwarzite", "s_kind": "gyroid", "s_cell": 36.0,
        "anneal": 0},
    "Schwarz P schwarzite": {
        "mode_kind": "schwarzite", "s_kind": "primitive", "s_cell": 36.0,
        "anneal": 0},
    "Nanotube network (cubic)": {
        "mode_kind": "network", "net_kind": "cubic", "net_cell": 40.0,
        "net_radius": 6.0, "net_blend": 5.0, "anneal": 0},
    # --- superlattices of nanotubes
    "Super-graphene (tubes at 120°)": {
        "mode_kind": "supernetwork", "sn_graph": "super-graphene",
        "sn_scale": 34.0, "sn_radius": 5.0, "sn_blend": 4.0, "anneal": 0},
    # The same net remeshed twice as coarse and filled with exact
    # graphene patches: non-hexagonal rings 18 % -> 6 %, every one of
    # them on the right side of the curvature (94 % -> 100 %). Needs the
    # radius: at 5 A a refinement of 3 tears the neck.
    "Super-graphene (meshed, Goldberg 2)": {
        "mode_kind": "supernetwork", "sn_graph": "super-graphene",
        "sn_scale": 34.0, "sn_radius": 5.0, "sn_blend": 4.0,
        "sn_goldberg": 2, "anneal": 0},
    "Super-diamond (tubes at 109.47°)": {
        "mode_kind": "supernetwork", "sn_graph": "super-diamond",
        "sn_scale": 60.0, "sn_radius": 5.0, "sn_blend": 4.0, "anneal": 0},
    # Each of the 4-cube's 32 edges a nanotube. The struts are
    # deliberately unequal -- that is what a 4D object looks like in 3D.
    "Hypercube of tubes (4-cube)": {
        "mode_kind": "supernetwork", "sn_graph": "super-hypercube",
        "sn_scale": 20.0, "sn_radius": 3.5, "sn_blend": 2.5, "anneal": 0},
    # Super-graphene rolled: a nanotube whose every bond is a nanotube.
    "Supertube (6,6) of super-graphene": {
        "mode_kind": "supernetwork", "sn_graph": "supertube-(6,6)",
        "sn_scale": 14.0, "sn_radius": 3.0, "sn_blend": 2.0, "anneal": 0},
    # The five Platonic cages. `sn_scale` is the STRUT LENGTH here, not a
    # cell edge, and each vertex eats about tube_radius + blend of either
    # end of every edge it touches -- so 24 Å leaves about 10 Å of real
    # tube at these radii. Measured, all five meet 12(V-E) exactly with no
    # close contacts: -24, -48, -72, -120, -216.
    #
    # Their walls are meshed and therefore amorphous, and that is not a
    # choice: a cage of exact KNEE nodes cannot exist, because a node's
    # census comes out clean only when its arms sum to zero and a convex
    # polyhedron's vertex lies on its own hull.
    "Tetrahedral cage of tubes": {
        "mode_kind": "supernetwork", "sn_graph": "super-tetrahedron",
        "sn_scale": 24.0, "sn_radius": 3.0, "sn_blend": 2.0, "anneal": 0},
    "Cubic cage of tubes": {
        "mode_kind": "supernetwork", "sn_graph": "super-cube",
        "sn_scale": 24.0, "sn_radius": 3.0, "sn_blend": 2.0, "anneal": 0},
    "Octahedral cage of tubes": {
        "mode_kind": "supernetwork", "sn_graph": "super-octahedron",
        "sn_scale": 24.0, "sn_radius": 3.0, "sn_blend": 2.0, "anneal": 0},
    "Dodecahedral cage of tubes": {
        "mode_kind": "supernetwork", "sn_graph": "super-dodecahedron",
        "sn_scale": 24.0, "sn_radius": 3.0, "sn_blend": 2.0, "anneal": 0},
    "Icosahedral cage of tubes": {
        "mode_kind": "supernetwork", "sn_graph": "super-icosahedron",
        "sn_scale": 24.0, "sn_radius": 4.0, "sn_blend": 3.0, "anneal": 0},
    "Superfullerene (C60 of tubes)": {
        "mode_kind": "supernetwork", "sn_graph": "superfullerene-C60",
        "sn_scale": 14.2, "sn_radius": 3.0, "sn_blend": 2.0, "anneal": 0},
    # The six Archimedean cages. A Platonic cage gives one node geometry
    # per solid -- and the tetrahedron, cube and dodecahedron all give
    # the SAME one, three arms -- so what these add is the arrangement
    # and the density: the truncated tetrahedron is the smallest
    # three-arm cage after the tetrahedron itself, and the
    # icosidodecahedron puts thirty four-arm nodes on one shell. That
    # node count and arm count are what decide how much of a cage's wall
    # is curved, which is the axis that matters for putting hydrogen on
    # one (`analyse/curvature.py`, `analyse/hybridisation.py`).
    #
    # Every number here is measured. All six meet 12(V-E) EXACTLY with
    # zero close contacts at 30/4.0/3.0:
    #
    #   cage                       atoms   budget   bonds (Å)      time
    #   truncated tetrahedron       4344     -72    1.326-1.535     37 s
    #   cuboctahedron               5250    -144    1.338-1.523     57 s
    #   truncated cube              8684    -144    1.328-1.548    162 s
    #   truncated octahedron        8940    -144    1.332-1.526    113 s
    #   rhombicuboctahedron        10608    -288    1.332-1.530    101 s
    #   icosidodecahedron          13108    -360    1.335-1.540    165 s
    #
    # The strut is 30 and not the Platonic presets' 24 for a measured
    # reason: at 24/3.0/2.0 the cuboctahedron comes back BROKEN
    # (1.311-1.589 Å, census {5:117, 6:1181, 7:214, 8:19, 9:3}) while
    # meeting its budget and reporting no contact. Four arms at a vertex
    # on a sphere is a tighter node than four on a cube's diagonal, and
    # it is the cage with the worst vertex imbalance here (2.00 against
    # the truncated octahedron's 1.00). The truncated tetrahedron does
    # build at 24/3/2 -- 2564 atoms, strained, budget exact -- and takes
    # the roomier shape anyway so the family reads as one family.
    "Truncated-tetrahedral cage of tubes": {
        "mode_kind": "supernetwork",
        "sn_graph": "super-truncated-tetrahedron",
        "sn_scale": 30.0, "sn_radius": 4.0, "sn_blend": 3.0, "anneal": 0},
    "Cuboctahedral cage of tubes": {
        "mode_kind": "supernetwork", "sn_graph": "super-cuboctahedron",
        "sn_scale": 30.0, "sn_radius": 4.0, "sn_blend": 3.0, "anneal": 0},
    "Truncated-cubic cage of tubes": {
        "mode_kind": "supernetwork", "sn_graph": "super-truncated-cube",
        "sn_scale": 30.0, "sn_radius": 4.0, "sn_blend": 3.0, "anneal": 0},
    "Truncated-octahedral cage of tubes": {
        "mode_kind": "supernetwork", "sn_graph": "super-truncated-octahedron",
        "sn_scale": 30.0, "sn_radius": 4.0, "sn_blend": 3.0, "anneal": 0},
    "Rhombicuboctahedral cage of tubes": {
        "mode_kind": "supernetwork", "sn_graph": "super-rhombicuboctahedron",
        "sn_scale": 30.0, "sn_radius": 4.0, "sn_blend": 3.0, "anneal": 0},
    "Icosidodecahedral cage of tubes": {
        "mode_kind": "supernetwork", "sn_graph": "super-icosidodecahedron",
        "sn_scale": 30.0, "sn_radius": 4.0, "sn_blend": 3.0, "anneal": 0},
    # Rolled super-graphene, zigzag. `(n,n)` is an ARMCHAIR roll and
    # `(n,0)` a zigzag one -- the same distinction a real nanotube's
    # indices make, one level of scale up, because the super-graphene net
    # IS a honeycomb. They are two structures and not two names for one:
    # the (6,6) and the (6,0) share 48 vertices and 72 struts and have
    # axial periods of 69.3 and 120.0 Å at a 20 Å strut.
    #
    # A chiral roll is reachable from `supertube_graph` and is not in the
    # catalogue, on cost rather than doubt: (6,3) needs 168 vertices over
    # two periods in a 317 Å cell and (9,3) 312 in 433 Å, against 48 for
    # the (6,6), which is already minutes.
    "Supertube (6,0) of super-graphene": {
        "mode_kind": "supernetwork", "sn_graph": "supertube-(6,0)",
        "sn_scale": 14.0, "sn_radius": 3.0, "sn_blend": 2.0, "anneal": 0},
    # The three periodic nets that had no preset. Without one the Net
    # box is the only way to reach them, and picking a net there leaves
    # the cell, radius and blend at whatever the LAST preset set -- which
    # is how super-fcc got built at super-diamond's scale=60, radius=5
    # and ran for ninety minutes. Every number below is measured: fcc is
    # sound at 334.0 deg in 413 s at 40/3.0/2.0, and at 60/5/4 it asks
    # for 32_000 A^2 of wall instead of 12_800.
    "Super-square (tubes at 90°)": {
        "mode_kind": "supernetwork", "sn_graph": "super-square",
        "sn_scale": 34.0, "sn_radius": 5.0, "sn_blend": 4.0, "anneal": 0},
    "Super-cubic (tubes along the axes)": {
        "mode_kind": "supernetwork", "sn_graph": "super-cubic",
        "sn_scale": 34.0, "sn_radius": 5.0, "sn_blend": 4.0, "anneal": 0},
    "Super-fcc (twelve tubes per node)": {
        "mode_kind": "supernetwork", "sn_graph": "super-fcc",
        "sn_scale": 40.0, "sn_radius": 3.0, "sn_blend": 2.0, "anneal": 0},
    # --- dichalcogenides
    "MoS2 monolayer (2H)": {
        "mode_kind": "TMD layers", "tmd_material": "MoS2", "tmd_phase": "2H",
        "tmd_layers": 1, "tmd_nx": 1, "tmd_ny": 1},
    "MoS2 bilayer (2H)": {
        "mode_kind": "TMD layers", "tmd_material": "MoS2", "tmd_phase": "2H",
        "tmd_layers": 2, "tmd_stacking": "2H"},
    "MoS2 monolayer (1T)": {
        "mode_kind": "TMD layers", "tmd_material": "MoS2", "tmd_phase": "1T",
        "tmd_layers": 1},
    "MoS2 bulk crystal": {
        "mode_kind": "TMD bulk", "tmd_material": "MoS2", "tmd_stacking": "2H"},
    "MoS2 zigzag ribbon": {
        "mode_kind": "TMD ribbon", "tmd_material": "MoS2", "tmd_width": 8,
        "tmd_length": 2, "tmd_edge": "zigzag", "tmd_termination": "mixed"},
    "MoS2 nanotube (40,0)": {
        "mode_kind": "TMD nanotube", "tmd_material": "MoS2", "tmd_n": 40,
        "tmd_m": 0},
    "WSe2 monolayer": {
        "mode_kind": "TMD layers", "tmd_material": "WSe2", "tmd_phase": "2H",
        "tmd_layers": 1},
    "MoS2 Y junction": {
        "mode_kind": "TMD junction", "tmd_material": "MoS2",
        "tmd_j_kind": "Y", "tmd_j_radius": 12.0, "tmd_j_arm": 26.0,
        "tmd_j_parity": "split"},
    "MoS2 schwarzite (Schwarz P)": {
        "mode_kind": "TMD schwarzite", "tmd_material": "MoS2",
        "tmd_sw_kind": "primitive", "tmd_sw_cell": 36.0,
        "tmd_sw_parity": "flip"},
    "MoS2 coil (quarter turn)": {
        "mode_kind": "TMD coil", "tmd_material": "MoS2", "tmd_n": 30,
        "tmd_m": 0, "tmd_coil_radius": 220.0, "tmd_coil_pitch": 90.0,
        "tmd_coil_turns": 0.25, "tmd_coil_hand": "right"},
    # --- graphitic spheres joined by necks, and bamboo tubes
    # Measured, all three, because a bead chain's whole claim is its ring
    # budget and the budget comes from the GRAPH rather than from the
    # mesh: chi = 2(V - E), so sum(6 - n) = 12(V - E).
    # 664 atoms, {5: 27, 6: 293, 7: 13, 8: 1}: 27 - 13 - 2 = +12, the
    # fullerene's twelve pentagons. A tree of beads is still sphere-like
    # however many beads it has, which is the point of stating the
    # budget as a graph identity.
    "Graphitic beads on a string": {
        "mode_kind": "bead chain", "bd_layout": "chain", "bd_count": 3,
        "bd_bead": 7.0, "bd_neck": 3.0, "bd_spacing": 0.0},
    # The same tree folded onto a Z path, and the reason it may fold
    # sharply where a swept tube may not: a bead chain is an implicit
    # field, so a corner is a smooth union of two necks, not a bent
    # lattice with strain to pay. 830 atoms, 37 - 21 - 4 = +12, bonds
    # 1.362-1.480 A, and the Z swings 21.8 A across a 50.3 A length --
    # 43%, against the few per cent a swept tube can manage.
    "Graphitic beads, Z path": {
        "mode_kind": "bead chain", "bd_layout": "zigzag", "bd_count": 5,
        "bd_bead": 6.0, "bd_neck": 2.6, "bd_spacing": 0.0,
        "bd_zig_angle": 45.0, "bd_zig_leg": 1},
    # Closing the chain closes the surface: V = E, budget 0, a TORUS.
    # 1354 atoms, 39 - 29 - 10 = 0. The same statement the knee toroid
    # makes, arrived at from the other direction. The hole is checked up
    # front, because beads too close together close the middle and the
    # surface comes out a SPHERE -- sound carbon, correct bonds, not the
    # ring that was asked for.
    "Graphitic beads, closed ring": {
        "mode_kind": "bead chain", "bd_layout": "ring", "bd_count": 6,
        "bd_bead": 7.0, "bd_neck": 3.0, "bd_spacing": 0.0},
    # Bamboo: the cups are SEPARATE graphitic pieces, held against the
    # wall by van der Waals. Not a modelling shortcut -- a sealed septum
    # is not a manifold surface, so no closed carbon network has one.
    # 1840 atoms, {5: 3, 6: 890}: three pentagons for three cups, one
    # apex disclination each, and the tube itself all hexagons. Bonds
    # 1.391-1.420 A under minimum image, because the tube stays periodic
    # along its axis and its bond list names pairs across that seam.
    # (16,16) is the default because a bamboo tube has to be WIDE: a
    # (10,10) leaves 3.38 A inside a 3.40 A graphitic clearance and
    # cannot hold a cup at all.
    "Bamboo nanotube (16,16)": {
        "mode_kind": "bamboo tube", "bam_n": 16, "bam_m": 16,
        "bam_comp": 3, "bam_len": 20.0, "bam_orient": "up"},
    # Wider, four compartments, and the cups alternating -- which some
    # samples show where growth reversed. 3000 atoms, {5: 4, 6: 1440}.
    # The achieved compartment length is 18.45 A against the 18.0
    # requested: the lattice quantises the axial period, so that number
    # is an OUTPUT and is reported as such.
    "Bamboo nanotube (20,20, alternating)": {
        "mode_kind": "bamboo tube", "bam_n": 20, "bam_m": 20,
        "bam_comp": 4, "bam_len": 18.0, "bam_orient": "alternate"},
    # --- heterostructures
    # A quarter turn keeps the MX2 coil near 11k atoms. A full turn at a
    # radius loose enough to be unstrained runs to six figures, which is
    # the physics rather than a timid default.
    "Twisted bilayer graphene 21.8°": {
        "mode_kind": "twisted bilayer", "het_bottom": "graphene",
        "het_top": "same", "het_angle": 21.79, "het_max_index": 40},
    "Magic-angle bilayer 1.08°": {
        "mode_kind": "twisted bilayer", "het_bottom": "graphene",
        "het_top": "same", "het_angle": 1.08, "het_max_index": 40},
    "Graphene on hBN": {
        "mode_kind": "twisted bilayer", "het_bottom": "graphene",
        "het_top": "hBN", "het_angle": 7.34, "het_max_index": 40},
    "MoS2/WS2 stack": {
        "mode_kind": "vdW stack", "het_bottom": "MoS2", "het_top": "WS2",
        "het_third": "none", "het_nx": 2, "het_ny": 2},
}

# Periodic Wythoff nets (builders/wythoff.py), each at its most compact
# clean build, m = 1 (measured; every one 100 % placed unless noted):
#   triangular 3^6        f2 r1  1 row    232 atoms  1.367-1.439 A
#   4.8.8                 f4 r2  1 row   1272        1.363-1.476
#   3.12.12               f4 r1  2 rows  4056        1.352-1.493
#   4.6.12                f4 r1  2 rows  8112        1.359-1.482
#   truncated cubic       f4 r1  2 rows  2100        1.341-1.502
#   rectified cubic       f6 r2  1 row   2148        1.347-1.491  (99 %)
#   bitruncated (SOD)     f4 r2  1 row   3792        1.353-1.493
#   cantitruncated cubic  f4 r2  1 row   7680        1.377-1.464  (96 %)
#   omnitruncated cubic   f4 r2  1 row  15360        1.356-1.488  (95 %)
#   3.4.6.4               f6 r2  1 row   8616        1.377-1.465
#   runcitruncated cubic  f6 r2  1 row  17280        1.361-1.481
#   cantellated cubic     f6 r2  1 row   8640        1.373-1.460  (4.5 deg)
PRESETS.update({
    label: {"mode_kind": "superstructure (geodesic)", "gd_n": 0,
            "gd_wr": wr, "gd_graph": graph, "gd_m": 1, "gd_freq": freq,
            "gd_rows": rows, "anneal": 0}
    for label, graph, freq, wr, rows in (
        ("Super-triangular sheet (Wythoff, clean)",
         "wythoff-triangular", 2, 1, 1),
        ("Super-4.8.8 sheet (Wythoff, clean)",
         "wythoff-truncated-square", 4, 2, 1),
        ("Super-3.12.12 sheet (Wythoff, clean)",
         "wythoff-truncated-hexagonal", 4, 1, 2),
        ("Super-4.6.12 sheet (Wythoff, clean, slow)",
         "wythoff-truncated-trihexagonal", 4, 1, 2),
        ("Truncated-cubic honeycomb (Wythoff, clean)",
         "wythoff-truncated-cubic", 4, 1, 2),
        ("Rectified-cubic honeycomb (Wythoff, clean)",
         "wythoff-rectified-cubic", 6, 2, 1),
        ("Sodalite net, bitruncated cubic (Wythoff, clean)",
         "wythoff-bitruncated-cubic", 4, 2, 1),
        ("Cantitruncated-cubic honeycomb (Wythoff, clean, slow)",
         "wythoff-cantitruncated-cubic", 4, 2, 1),
        ("Omnitruncated-cubic honeycomb (Wythoff, clean, slow)",
         "wythoff-omnitruncated-cubic", 4, 2, 1),
        ("Super-3.4.6.4 sheet (Wythoff, clean, slow)",
         "wythoff-rhombitrihexagonal", 6, 2, 1),
        ("Runcitruncated-cubic honeycomb (Wythoff, clean, slow)",
         "wythoff-runcitruncated-cubic", 6, 2, 1),
        ("Cantellated-cubic honeycomb (Wythoff, clean, slow)",
         "wythoff-cantellated-cubic", 6, 2, 1),
    )
})

# A geodesic preset names the structure, not the last enantiomer or frame
# seed someone picked: without these the window would carry a ticked
# mirror box from one preset into the next.
for _values in PRESETS.values():
    if _values.get("mode_kind") == "superstructure (geodesic)":
        _values.setdefault("gd_seed", 0)
        _values.setdefault("gd_mirror", False)

"""Tkinter GUI for building, inspecting and exporting nanocarbon structures.

Launch with ``nanocarbon-gui`` (installed entry point) or
``python -m nanocarbon_lab.gui``.

Three columns: parameters on the left, a live 3D preview in the middle,
and structure readout, history and export/render actions on the right.

Four things about the design are deliberate and worth knowing before
changing them.

**Every number is typeable.** A slider is convenient and imprecise; the
entry box beside it takes an exact value and accepts figures outside the
slider's comfortable range, up to the builder's real limit. A coil radius
of 37.5 Å is a perfectly good request that no slider detent will land on.

**Builds run in a killable subprocess**, not a thread -- see
:mod:`nanocarbon_lab.gui.worker`. A coil spends minutes inside numpy with
nothing checking a cancel flag, and Python cannot safely interrupt a
thread, so Cancel means terminating a process.

**What a build will cost is shown before you start it.** The same button
produces either a 60-atom cage in a tenth of a second or a 3000-atom coil
in six minutes, and :func:`nanocarbon_lab.jobs.estimate_cost` can tell
the difference without building anything.

**Failures never open a modal dialog.** Errors go to a panel that can be
read, copied and ignored. A modal blocks the event loop, which on a
headless run wedges the app entirely, and even for a human it throws away
the parameters they were about to fix.

Only the standard library's :mod:`tkinter` plus :mod:`matplotlib` are
used. ``tkinter`` ships with the python.org installers on Windows and
macOS; on Linux it is usually a separate package (``apt install
python3-tk``, ``dnf install python3-tkinter``).
"""

from __future__ import annotations

import json
import math
import multiprocessing
import os
import subprocess
import threading
import time
import traceback
from pathlib import Path

import numpy as np

from . import TKINTER_HELP

try:
    import tkinter as tk
    from tkinter import filedialog, ttk
except ImportError as exc:  # pragma: no cover - environment dependent
    # ImportError and not SystemExit: this is a module import, and pytest
    # cannot catch SystemExit while collecting, so raising one here took
    # the whole suite down on a machine without python3-tk. The friendly
    # advice reaches the user from ``nanocarbon_lab.gui.main`` instead.
    raise ImportError(TKINTER_HELP) from exc

# Deliberately no matplotlib.use("TkAgg") here. The canvas below is built
# by wrapping a bare Figure in FigureCanvasTkAgg, which is the embedding
# pattern -- it needs the Tk canvas class, not the global backend. Calling
# use() would reconfigure matplotlib for the whole process as a side effect
# of importing this module, and any later headless savefig would then fail
# with "cannot load backend 'TkAgg' ... 'headless' is currently running".
from matplotlib.backends.backend_tkagg import (
    FigureCanvasTkAgg,
)
from matplotlib.figure import Figure

from .. import __version__
from .. import render as render_support
from .. import scene as scene_mod
from ..builders import fullerene_mesh as fm
from ..builders.bamboo import CUP_ORIENTATIONS
from ..builders.beads import BEAD_LAYOUTS
from ..builders.capped_cnt import MIN_CAP_FREQ
from ..builders.frame import FRAMES
from ..builders.geodesic import GEODESIC_CAGES
from ..builders.goldberg import GOLDBERG_MAPS
from ..builders.haeckelite import CATALOGUE as haeckelite_catalogue
from ..builders.haeckelite import PATTERNS as haeckelite_patterns
from ..builders.knee import (
    COIL_SEARCH_SPAN,
    DEFAULT_SUPERNET_SHAPE,
    JUNCTION_AXES,
    MEASURED_PERIODIC_COILS,
    MESH_EDGE,
    SCHWARZITE_CELLS,
    default_knee_shape,
)
from ..builders.nanoribbon import BEND_PLANES
from ..builders.supernetwork import CAGES as supercages
from ..builders.supernetwork import SUPERLATTICES as superlattices
from ..cell import (
    MIN_IMAGE_SEPARATION,
    cell_report,
    describe_periodicity,
    supercell,
    to_unit_cell,
)
from ..dopants import DOPANT_ELEMENTS, get_chemistry
from ..dopants.codoping import AFFINITIES
from ..exports.xyz import write_cif, write_render_bundle
from ..functionalize import (
    GROUPS,
    describe,
    get_group,
    substitute,
    viable_swaps,
)
from ..jobs import (
    DOPANT_RING_SIZES,
    DOPANT_SITES,
    FAMILIES,
    MODES,
    NANOPARTICLE_MODES,
    TMD_EDITS,
    Job,
    estimate_atoms,
    estimate_cost,
    parse_codope_spec,
    parse_swaps,
    to_cli,
)
from ..presets import KNEE_DEFAULTS, KNEE_MODES, PRESETS, knee_params
from ..tmd import MATERIALS as TMD_MATERIALS
from ..tmd.materials import (
    available_chalcogens,
    available_metals,
    chalcogens_for,
    material_for,
)
from ..tmd.quality import geometry_report as tmd_geometry_report
from ..tmd.quality import tmd_quality
from ..utils.constants import MAX_DOPING_FRACTION, MIN_DOPING_FRACTION
from ..validation.quality import sp2_quality
from ..viz import ELEMENT_COLOURS
from .worker import WORKER_DIED, BuildWorker

# Ring-type colours, shared with the Blender presets' intent: hexagons are
# the neutral body, everything else marks curvature or a defect.
RING_COLOURS = {5: "#e4572e", 6: "#5b6472", 7: "#2e86ab", 8: "#f2c14e"}

#: Filled rings drawn before thinning. Faces are far heavier to render
#: than the bonds, so this sits below PREVIEW_BOND_LIMIT.
PREVIEW_RING_FACE_LIMIT = 4000


def _to_rgb(colour: str) -> tuple[float, float, float]:
    """`#rrggbb` to a 0-1 triple, without importing matplotlib here."""
    value = colour.lstrip("#")
    return tuple(int(value[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
#: For an element with no entry in the palette, and for the "plain" mode
#: where the point is to see shape rather than composition.
UNKNOWN_ELEMENT_COLOUR = "#888888"
PLAIN_ATOM_COLOUR = "#5b6472"
RING_LABELS = {
    5: "pentagon (convex / cap)",
    6: "hexagon (body)",
    7: "heptagon (concave / saddle)",
    8: "octagon (divacancy)",
}

#: What the chemistry controls go back to when the structure type
#: changes. Dopants, dichalcogenide edits and grafted groups are all
#: chosen *for a material*: 3% pyridinic nitrogen means nothing once the
#: structure is a MoS2 ribbon, and a hydroxyl chosen for a nanotube would
#: otherwise still be there, still applied, on a schwarzite three clicks
#: later. The panels were already hidden on a change of mode; the values
#: behind them were not, so they went on reaching the builder unseen.
NEUTRAL_CHEMISTRY: dict[str, object] = {
    "dopant": "none", "dopant_conc": 0.03, "dopant_site": "random",
    "codope": "", "codope_affinity": "random",
    "tmd_edit": "none", "tmd_edit_element": "Se", "tmd_edit_amount": 0.5,
    "graft": "none", "graft_swap": "", "graft_coverage": 0.10,
    "graft_where": "all", "graft_face": "outer",
}

def _clock(seconds: float) -> str:
    """Elapsed time as a reader of a stopwatch expects it.

    Seconds below a minute, m:ss above -- because "143 s" makes someone
    divide and "2:23" does not.
    """
    if seconds < 60.0:
        return f"{seconds:.0f} s"
    minutes, rest = divmod(int(seconds), 60)
    return f"{minutes}:{rest:02d}"


SHAPES = ["straight", "arc", "s_curve", "zigzag", "helix", "random"]
#: "none" first and selected by default: the host is carbon, and a
#: structure is pure carbon unless the user says otherwise.
DOPANTS = ["none", *DOPANT_ELEMENTS]
JUNCTION_KINDS = ["L", "T", "Y", "X", "cross3d"]
#: Zigzag first: it is the cheaper of the two at the same width and the
#: one whose edge states people usually come to a ribbon for.
RIBBON_EDGES = ["zigzag", "armchair"]
#: What an open tube can be made into. Only two, because only two are
#: real: a straight tube is exact crystallography and a wound one bends
#: that same lattice along a helix. The arc, S-curve and meander of the
#: capped tube need caps to anchor their relaxation and have no
#: counterpart here.
TUBE_SHAPES = ["straight", "helix"]
#: Modes whose atoms go straight onto the graphene lattice rather than
#: onto a meshed surface. They take defects and corrugation like the
#: meshed ones, but there is no mesh for the annealing slider to act on.
LATTICE_MODES = ("nanotube (open)", "nanoribbon")
#: Modes built by meshing a curved surface, where the pentagon-heptagon
#: pairs are how a hexagonal net takes up Gaussian curvature. Annealing
#: them away leaves the survivors carrying all of it and buckles the
#: wall, so all of these ask for zero sweeps -- measured on four junction
#: kinds out of four, and long established for the schwarzite.
CURVED_SURFACE_MODES = ("junction", "schwarzite", "network",
                        "coil (relaxed)")
SCHWARZITE_KINDS = ["primitive", "diamond", "gyroid"]

#: The haeckelite design patterns and catalogue, from the builder rather
#: than retyped -- the hint quotes each entry's own block and note.
HAECKELITE_PATTERNS = haeckelite_patterns
HAECKELITE_CATALOGUE = haeckelite_catalogue

#: The supernetwork catalogue, from the builder rather than a
#: copy: a net the window offers and the builder does not know
#: is a dead menu entry.
SUPERLATTICES = superlattices

#: The finite cages, offered beside the periodic nets. A cage
#: reads `scale` as its strut length rather than a cell edge,
#: which the hint says before the build.
SUPERCAGES = supercages
NETWORK_KINDS = ["cubic", "diamond"]
CAGE_FAMILIES = ["C60", "C20"]

# Dichalcogenide choices. The phase list is short on purpose: 2H and 1T
# are the two that matter, and 1T' is the distorted variant. There is no
# tetragonal TMD -- all of them are hexagonal, and what differs is the
# coordination polyhedron around the metal.
TMD_PHASES = ["2H", "1T", "1T'"]
TMD_STACKINGS = ["2H", "3R", "AA"]
TMD_EDGES = ["zigzag", "armchair"]
TMD_TERMINATIONS = ["mixed", "metal", "chalcogen"]

# Read from blender/styles.py rather than written out here. This was a
# hardcoded list of five names, and it had been wrong since the sixth
# style was added: the window silently offered half the catalogue, with
# nothing to show that the rest existed. The styles module imports no
# bpy, so reading it costs nothing on a machine with no Blender.
_STYLE_DEFS = render_support.style_catalogue()
BLENDER_STYLES = _STYLE_DEFS.list_styles()
#: Which style a fresh window starts on. Named rather than "the first
#: one", the list being alphabetical.
DEFAULT_BLENDER_STYLE = "nature_dark"
#: Shown in the colour-by menu for "whatever this style says". A figure
#: style defaults to element and a cover style to ring; a menu that sent
#: a concrete value because that is what it happened to display would
#: override every style's own choice without anybody asking it to.
STYLE_DEFAULT_LABEL = "(style default)"
_EFFECT_DEFS = render_support.effect_catalogue()
_CAMERA_DEFS = render_support.camera_module()
#: Camera angles. "auto" is measured rather than tabulated: the
#: direction whose silhouette shows the most structure.
RENDER_VIEWS = ["auto", *sorted(_CAMERA_DEFS.NAMED_VIEWS)]
#: Scene effects, in the order the catalogue lists them.
RENDER_EFFECTS = list(_EFFECT_DEFS.EFFECTS)
RENDER_COLOUR_MODES = [STYLE_DEFAULT_LABEL, *_STYLE_DEFS.COLOUR_MODES]
#: Surface finishes. "style" is first because leaving a style's own
#: character alone is the default and the common case.
RENDER_FINISHES = list(_STYLE_DEFS.FINISHES)
#: Renderers. Cycles is every style's own; EEVEE is the fast preview and
#: needs a GPU context, which the render script checks for.
RENDER_ENGINES = ["cycles", "eevee"]
#: Bond colouring, independent of the atoms'.
RENDER_BOND_COLOURS = list(_STYLE_DEFS.BOND_COLOURS)
#: Representations. "style" leaves the style's own default alone, which
#: matters because a model-kit look is ball-and-stick by definition and
#: a metal product shot is space-filling.
RENDER_MODELS = ["style", *_STYLE_DEFS.MODELS]
#: Mesh resolution. "auto" follows the atom count, which is the right
#: answer far more often than any fixed level.
RENDER_DETAILS = ["auto", *_STYLE_DEFS.DETAIL_LEVELS]
#: What to do with a bond that leaves a periodic cell. Drawn as
#: recorded it is a line as long as the cell, which on a superstructure
#: is most of what ends up on screen.
RENDER_SEAMS = ["stub", "drop", "keep"]
#: One line of help per choice, so the window can say what a control
#: does instead of making the user guess from its name.
HELP_LINES = {
    **{f"model:{k}": v for k, v in _STYLE_DEFS.MODEL_HELP.items()},
    **{f"colour:{k}": v for k, v in _STYLE_DEFS.COLOUR_HELP.items()},
    **{f"background:{k}": v for k, v in _STYLE_DEFS.BACKGROUND_HELP.items()},
}
#: Resolution and samples as one choice; "custom" uses the boxes below.
RENDER_QUALITIES = ["custom", *_STYLE_DEFS.QUALITY_PRESETS]
RENDER_BACKGROUNDS = [STYLE_DEFAULT_LABEL, *_STYLE_DEFS.BACKGROUNDS]
#: What a colour mode means, for the hint under the menu.
COLOUR_MODE_HELP = {
    "ring": "ring size — where the curvature and the defects are. Says "
            "nothing about chemistry, and on a closed cage every atom is "
            "on a pentagon, so it says little there either.",
    "element": "the chemical element — what a doped shell, a "
               "functionalised surface or a metal core needs.",
    "structure": "which item of a composition the atom came from. "
                 "Meaningless for a single structure.",
    "uniform": "one colour throughout, for a silhouette.",
}

OK_GREEN = "#2e7d32"
WARN_AMBER = "#b26a00"
BAD_RED = "#b3261e"
MUTED = "#777777"

# Above this many atoms the preview subsamples bonds. Matplotlib draws a
# Line3DCollection as one artist, but assembling a quarter of a million
# segments still costs seconds per redraw, and no one can see individual
# bonds at that density anyway.
PREVIEW_BOND_LIMIT = 20000

# Starting widths of the two side columns, in pixels. Wide enough for the
# longest label at the default font -- the old 268 clipped "Subdivision
# freq (diameter)" and the radius hint beneath it. They are a starting
# point, not a constraint: the dividers drag.
PARAM_COLUMN_WIDTH = 310
ACTION_COLUMN_WIDTH = 330



# Blender discovery and the render command line live in
# :mod:`nanocarbon_lab.render`, not here. They are not widgets, and while
# they sat in this module the whole render pipeline was GUI-only: this
# file needs tkinter, so ``nanocarbon render`` could not reach any of it
# and none of the command construction was testable headless. Re-exported
# under their old names because that is how they are imported elsewhere.
has_bpy = render_support.has_bpy
find_blender = render_support.find_blender


class ScrollableColumn(ttk.Frame):
    """A vertically scrollable container for the parameter panels.

    With eight structure types the parameter column is taller than a
    laptop screen, and without scrolling the Build button simply falls off
    the bottom where it cannot be reached -- the panel is packed, so
    nothing clips it or tells you it is there.
    """

    def __init__(self, parent: tk.Widget,
                 width: int = PARAM_COLUMN_WIDTH) -> None:
        super().__init__(parent)
        self._canvas = tk.Canvas(self, width=width, highlightthickness=0,
                                 background=parent.winfo_toplevel().cget("background"))
        bar = ttk.Scrollbar(self, orient="vertical", command=self._canvas.yview)
        self._canvas.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self._canvas.pack(side="left", fill="both", expand=True)

        self.interior = ttk.Frame(self._canvas)
        self._window = self._canvas.create_window(
            (0, 0), window=self.interior, anchor="nw", width=width
        )
        self.interior.bind("<Configure>", self._on_interior_resize)
        self._canvas.bind("<Configure>", self._on_canvas_resize)
        # Wheel events go to the widget under the pointer, so bind on enter
        # and release on leave rather than grabbing them globally -- a
        # global binding would scroll this column while the pointer is over
        # the 3D preview, where the wheel means zoom.
        self.interior.bind("<Enter>", lambda _e: self._bind_wheel())
        self.interior.bind("<Leave>", lambda _e: self._unbind_wheel())

    def _on_interior_resize(self, _event: tk.Event) -> None:
        self._canvas.configure(scrollregion=self._canvas.bbox("all"))

    def _on_canvas_resize(self, event: tk.Event) -> None:
        self._canvas.itemconfigure(self._window, width=event.width)
        self._rewrap(event.width)

    def _rewrap(self, width: int) -> None:
        """Re-wrap the explanatory labels to the column's current width.

        Every hint in this app was written with a ``wraplength`` in
        pixels, and two dozen of them were tuned to a column that no
        longer has a fixed width. A hardcoded wrap is wrong twice over:
        it clips when the font is larger than the author's, and it keeps
        wrapping at the old width after the divider is dragged wider,
        leaving a ragged column beside empty space.

        A label that wraps has a non-zero ``wraplength`` and an ordinary
        one has zero, so that flag is the selector -- no registry to keep
        in step, and hints added later are picked up for free.
        """
        target = max(120, width - 22)
        stack = [self.interior]
        while stack:
            widget = stack.pop()
            stack.extend(widget.winfo_children())
            try:
                if int(widget.cget("wraplength")) > 0:
                    widget.configure(wraplength=target)
            except (tk.TclError, ValueError):
                continue  # not a label, or no such option

    def _bind_wheel(self) -> None:
        self._canvas.bind_all("<MouseWheel>", self._on_wheel)
        self._canvas.bind_all("<Button-4>", self._on_wheel)
        self._canvas.bind_all("<Button-5>", self._on_wheel)

    def _unbind_wheel(self) -> None:
        for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self._canvas.unbind_all(sequence)

    def _on_wheel(self, event: tk.Event) -> None:
        if getattr(event, "num", None) == 4:
            delta = -1
        elif getattr(event, "num", None) == 5:
            delta = 1
        else:  # Windows and macOS report a signed delta instead
            delta = -1 if event.delta > 0 else 1
        self._canvas.yview_scroll(delta, "units")


class NanocarbonGUI:
    """Main application window."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        # The version goes in the title deliberately. A report of "the
        # bug is still there" is impossible to act on without knowing
        # which build is running, and an editable install left pointing
        # at an older extraction looks exactly like a fix that did not
        # work.
        self.root.title(
            f"nanocarbon_lab {__version__} — carbon nanostructure builder")
        self.root.geometry("1400x860")
        self.root.minsize(1120, 700)

        self.atoms = None
        self.last_saved_stem: Path | None = None
        #: Which cell each bond's far atom sits in, and the structure it
        #: was computed for. See :meth:`_bond_shifts`.
        self._shifts = np.zeros((0, 3), dtype=int)
        self._shifts_for = None
        self.blender_exe: str | None = None
        self._busy = False
        #: What the worker is doing: "build" or "relax". The poll handler
        #: cannot tell from the result -- both come back as an `Atoms`
        #: under kind "done" -- and reporting a relaxation as "Build
        #: complete" would wipe the before/after numbers that are the
        #: only reason to have pressed the button.
        self._task = "build"
        self._estimate_job: str | None = None
        # Registry of every parameter variable, keyed by a short name.
        # Presets, the save/load file and the estimate traces all iterate
        # this rather than naming each variable three times over.
        self._params: dict[str, tk.Variable] = {}
        #: True while a preset or a settings file is being applied. Those
        #: write `mode_kind` like a user does, and must not have the
        #: chemistry they just asked for reset out from under them.
        self._applying_values = False
        #: The mode the chemistry currently belongs to.
        self._chemistry_mode: str | None = None
        #: When the running build started, or None when idle.
        self._build_started: float | None = None
        #: Pending `after` id for the clock, so it can be cancelled.
        self._clock_job: str | None = None
        #: mode -> (atoms, seconds) for the last build of that mode in
        #: this session. A measurement beats an estimate, and the
        #: estimator here is a hand-written bucket ("a minute or two"),
        #: so once a mode has actually been built its own timing is
        #: shown alongside.
        self._measured: dict[str, tuple[int, float]] = {}
        # Built structures, most recent last, so a promising result is not
        # lost the moment the next parameter is nudged.
        self._history: list[tuple[str, object]] = []

        self.worker = BuildWorker()

        self._build_widgets()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self._poll_worker()
        self.on_build()  # start with something on screen

    # ---------------------------------------------------------------- layout
    def _build_widgets(self) -> None:
        """Three columns with draggable dividers.

        Packed at fixed widths this clipped its own labels: "Subdivision
        freq (diameter)" and the derived-radius hint under it both ran off
        the end of a 268 px column, and there was no way to widen it. A
        fixed pixel width cannot be right anyway -- it depends on the
        font, the theme and the platform, none of which this knows.

        A PanedWindow costs nothing and fixes the class of bug rather
        than the instance: the columns start wide enough for the longest
        label at the default font, and anyone whose font is bigger, or
        who wants the preview larger, drags the divider.
        """
        outer = ttk.PanedWindow(self.root, orient="horizontal")
        outer.pack(fill="both", expand=True, padx=8, pady=8)

        left = ScrollableColumn(outer)
        centre = ttk.Frame(outer)
        right = ScrollableColumn(outer, width=ACTION_COLUMN_WIDTH)
        # weight=0 on the two side columns: growing the window makes the
        # 3D preview bigger, which is what the extra space is for, rather
        # than stretching two columns of labels.
        outer.add(left, weight=0)
        outer.add(centre, weight=1)
        outer.add(right, weight=0)

        self._build_params(left.interior)
        self._build_preview(centre)
        self._build_actions(right.interior)

    # ------------------------------------------------------------ parameters
    def _var(self, name: str, var: tk.Variable) -> tk.Variable:
        """Register a parameter variable under a short, stable name."""
        self._params[name] = var
        return var

    def _param(self, parent, label, var, lo, hi, row, *, integer=False,
               resolution=None, command=None, hard_lo=None, hard_hi=None
               ) -> tuple[ttk.Label, ttk.Entry, ttk.Scale]:
        """A labelled parameter: exact entry box plus a slider.

        The slider covers the range that is comfortable to explore; the
        entry accepts anything between ``hard_lo`` and ``hard_hi``, which
        default to a wider window. That split is the point -- a slider
        cannot express 37.5 when its detent is 5, and clamping typed input
        to the slider's range would make the box pointless.

        Bad input is reverted rather than raising: a half-typed number is
        a normal intermediate state, not an error worth a dialog.
        """
        step = resolution or (1 if integer else 0.01)
        hard_lo = lo if hard_lo is None else hard_lo
        hard_hi = hi if hard_hi is None else hard_hi

        caption = ttk.Label(parent, text=label)
        caption.grid(row=row, column=0, sticky="w")
        text = tk.StringVar()
        entry = ttk.Entry(parent, textvariable=text, width=8, justify="right")
        entry.grid(row=row, column=1, sticky="e")

        def render() -> None:
            text.set(str(var.get()) if integer else f"{float(var.get()):g}")

        def quantise(value: float) -> float:
            value = max(hard_lo, min(hard_hi, value))
            if integer:
                return round(value)
            return round(round(value / step) * step, 6)

        def commit(_event=None) -> None:
            try:
                wanted = quantise(float(text.get()))
            except (TypeError, ValueError):
                render()  # unparseable: put the live value back
                return
            if wanted != var.get():
                var.set(wanted)
            render()
            if command:
                command()

        entry.bind("<Return>", commit)
        entry.bind("<FocusOut>", commit)

        def follow(*_args) -> None:
            # Keep the box in step with the variable however it changed --
            # slider, preset, loaded file, or a mode switch forcing a
            # value. Without this the entry silently shows a stale number,
            # which is worse than showing none: it is the field you would
            # trust. `command` runs here too, not only on the two
            # interactive paths: it is what refreshes the derived hints,
            # and a preset that set the value without firing it left them
            # describing the previous structure.
            render()
            if command:
                command()

        var.trace_add("write", follow)

        def on_slide(_value=None) -> None:
            wanted = quantise(var.get())
            if wanted != var.get():
                var.set(wanted)
            render()
            if command:
                command()

        scale = ttk.Scale(parent, from_=lo, to=hi, variable=var,
                          orient="horizontal", command=lambda _v: on_slide())
        scale.grid(row=row + 1, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        parent.columnconfigure(0, weight=1)
        render()
        # Returned so a mode that the parameter does not apply to can
        # `grid_remove` the three of them together, rather than leaving a
        # live-looking control that feeds nothing.
        return caption, entry, scale

    def _build_params(self, parent: ttk.Frame) -> None:
        self.var_mode_kind = self._var("mode_kind", tk.StringVar(value=MODES[0]))
        mode_box = ttk.LabelFrame(parent, text="Structure type", padding=8)
        mode_box.pack(fill="x", pady=(0, 8))

        # Material family first, structure type second. Carbon and the
        # dichalcogenides share no parameters at all -- there is no bond
        # length, ring count or chirality that means the same thing in
        # both -- so mixing them in one list would offer every user a
        # dropdown that is mostly irrelevant to them.
        ttk.Label(mode_box, text="Material").pack(anchor="w")
        self.var_family = tk.StringVar(value="carbon")
        ttk.Combobox(mode_box, textvariable=self.var_family,
                     values=list(FAMILIES), state="readonly").pack(fill="x",
                                                                   pady=(0, 6))
        self.var_family.trace_add("write", lambda *_: self._on_family_change())

        ttk.Label(mode_box, text="Structure").pack(anchor="w")
        self.cmb_mode = ttk.Combobox(mode_box, textvariable=self.var_mode_kind,
                                     values=list(FAMILIES["carbon"]),
                                     state="readonly")
        self.cmb_mode.pack(fill="x")
        self.var_mode_kind.trace_add("write", lambda *_: self._on_mode_written())

        preset_row = ttk.Frame(mode_box)
        preset_row.pack(fill="x", pady=(6, 0))
        ttk.Label(preset_row, text="Preset").pack(side="left")
        self.var_preset = tk.StringVar(value="")
        preset_box = ttk.Combobox(preset_row, textvariable=self.var_preset,
                                  values=sorted(PRESETS), state="readonly", width=22)
        preset_box.pack(side="right")
        preset_box.bind("<<ComboboxSelected>>",
                        lambda _e: self.apply_preset(self.var_preset.get()))

        # --- tube geometry
        box = ttk.LabelFrame(parent, text="Geometry", padding=8)
        box.pack(fill="x")
        self.frame_tube = box

        # The open tube is indexed rather than subdivided: a (n, m) and a
        # length, which is how nanotubes are named in every paper. The
        # capped tube cannot use them -- a cap is built by subdividing a
        # capsule, so its size is rings and frequency -- which is why the
        # two modes need separate controls rather than a shared panel.
        self.var_cnt_n = self._var("cnt_n", tk.IntVar(value=6))
        self.var_cnt_m = self._var("cnt_m", tk.IntVar(value=6))
        self.var_cnt_length = self._var("cnt_length", tk.DoubleVar(value=20.0))
        self.var_cnt_vacuum = self._var("cnt_vacuum", tk.DoubleVar(value=12.0))
        # Straight or wound. The two are different builders -- a straight
        # tube is exact crystallography, a wound one bends that lattice
        # along a helix -- so picking "helix" switches the mode rather
        # than quietly changing what "nanotube (open)" means.
        self.var_cnt_shape = self._var("cnt_shape", tk.StringVar(value="straight"))
        # The ribbon is indexed the same way ASE indexes it: a width in
        # rows and a length in repeat units, both counts rather than Å,
        # because the lattice quantises them and a length in Å would be
        # rounded to one of these anyway.
        self.var_rib_width = self._var("rib_width", tk.IntVar(value=6))
        self.var_rib_length = self._var("rib_length", tk.IntVar(value=8))
        self.var_rib_edge = self._var("rib_edge", tk.StringVar(value="zigzag"))
        self.var_rib_passivate = self._var("rib_passivate", tk.BooleanVar(value=False))
        self.var_rib_vacuum = self._var("rib_vacuum", tk.DoubleVar(value=15.0))
        self.var_rib_bend = self._var("rib_bend",
                                      tk.StringVar(value="out_of_plane"))
        self.var_rings = self._var("rings", tk.IntVar(value=8))
        self.var_freq = self._var("freq", tk.IntVar(value=3))
        self.var_bond = self._var("bond", tk.DoubleVar(value=1.42))
        # Degrees, not radians. The key changed with the unit so a
        # parameter file written when this held radians is ignored rather
        # than read as 0.5 degrees where it meant 0.5 rad.
        self.var_bend = self._var("bend_deg", tk.DoubleVar(value=0.0))
        self.var_seed = self._var("seed", tk.IntVar(value=0))
        self.var_shape = self._var("shape", tk.StringVar(value="straight"))
        self.var_waviness = self._var("waviness", tk.DoubleVar(value=0.7))
        self.var_max_strain = self._var("max_strain", tk.DoubleVar(value=0.08))
        self.var_shape_points = self._var("shape_points", tk.IntVar(value=9))
        self.var_coil_radius = self._var("coil_radius", tk.DoubleVar(value=22.0))
        self.var_coil_pitch = self._var("coil_pitch", tk.DoubleVar(value=14.0))
        self.var_coil_turns = self._var("coil_turns", tk.DoubleVar(value=3.0))
        self.var_coil_hand = self._var("coil_hand", tk.StringVar(value="right"))
        self.var_coil_taper = self._var("coil_taper", tk.DoubleVar(value=1.0))
        # 0 = smooth helix. A real coil is a polygon seen down the axis:
        # Liu et al. show the (6,6) coil's top view as a hexagonal torus
        # and say it matches what is observed, and concentrating the
        # curvature at a few knees measurably improves where the
        # pentagons and heptagons land.
        self.var_coil_sides = self._var("coil_sides", tk.IntVar(value=0))
        self.var_coil_tube_radius = self._var(
            "coil_tube_radius", tk.DoubleVar(value=5.0))
        self.var_pin_ends = self._var("pin_ends", tk.BooleanVar(value=False))
        self.var_anneal = self._var("anneal", tk.IntVar(value=80))
        self.var_roughness = self._var("roughness", tk.DoubleVar(value=0.0))
        self.var_place = self._var("place", tk.BooleanVar(value=False))
        self.var_anchor = self._var("anchor", tk.BooleanVar(value=False))
        self.var_dopant = self._var("dopant", tk.StringVar(value="none"))
        self.var_dopant_conc = self._var("dopant_conc", tk.DoubleVar(value=0.03))
        self.var_dopant_site = self._var("dopant_site", tk.StringVar(value="random"))
        self.var_codope = self._var("codope", tk.StringVar(value=""))
        self.var_codope_affinity = self._var("codope_affinity",
                                             tk.StringVar(value="random"))
        # The MX2 counterpart of the carbon dopant vars. Separate because
        # the chemistry is: there is no "substitute a heteroatom for a
        # carbon" in a dichalcogenide, and no Janus face in graphene.
        self.var_tmd_edit = self._var("tmd_edit", tk.StringVar(value="none"))
        self.var_tmd_edit_element = self._var("tmd_edit_element",
                                              tk.StringVar(value="Se"))
        self.var_tmd_edit_amount = self._var("tmd_edit_amount",
                                             tk.DoubleVar(value=0.5))
        # Grafting is a third chemistry axis, not an alternative to the
        # other two: a dopant *replaces* a host atom and so belongs to one
        # family, while a group is *added on top of* a surface, which
        # carbon, MX2 and a vdW stack all have.
        self.var_graft = self._var("graft", tk.StringVar(value="none"))
        self.var_graft_swap = self._var("graft_swap", tk.StringVar(value=""))
        self.var_graft_coverage = self._var("graft_coverage",
                                            tk.DoubleVar(value=0.10))
        self.var_graft_where = self._var("graft_where",
                                         tk.StringVar(value="all"))
        self.var_graft_face = self._var("graft_face",
                                        tk.StringVar(value="outer"))
        self.var_n_sw = self._var("n_sw", tk.IntVar(value=0))
        self.var_n_dv = self._var("n_dv", tk.IntVar(value=0))
        self.var_mw_shells = self._var("mw_shells", tk.IntVar(value=2))
        self.var_mw_inner = self._var("mw_inner", tk.IntVar(value=3))
        self.var_mw_step = self._var("mw_step", tk.IntVar(value=2))
        self.var_bundle_shells = self._var("bundle_shells", tk.IntVar(value=1))
        self.var_bundle_gap = self._var("bundle_gap", tk.DoubleVar(value=3.4))
        self.var_cage_family = self._var("cage_family", tk.StringVar(value="C60"))
        self.var_cage_freq = self._var("cage_freq", tk.IntVar(value=1))
        self.var_onion_shells = self._var("onion_shells", tk.IntVar(value=3))
        self.var_j_kind = self._var("j_kind", tk.StringVar(value="Y"))
        # The knee route's own cell and node kinds. They are separate
        # vars from `j_kind`: that one names an implicit-route junction
        # (L/T/Y/X) and these name a lattice node, and a preset writing
        # one into the other would build something nobody asked for.
        self.var_knee_cell = self._var(
            "knee_cell", tk.StringVar(value="primitive"))
        self.var_knee_node = self._var(
            "knee_node", tk.StringVar(value="y"))
        self.var_knee_net = self._var(
            "knee_net", tk.StringVar(value="super-graphene"))
        # The shape. A preset picks the kind and these follow it, but they
        # stay editable: the exact census holds over a whole family of
        # sizes, so the preset is a starting point rather than the only
        # thing the mode can build.
        self.var_knee_k = self._var(
            "knee_k", tk.DoubleVar(value=KNEE_DEFAULTS["knee_k"]))
        self.var_knee_rows = self._var(
            "knee_rows", tk.DoubleVar(value=KNEE_DEFAULTS["knee_rows"]))
        self.var_knee_double = self._var("knee_double",
                                         tk.BooleanVar(value=False))
        # The toroid and the coils size themselves from their own
        # arguments rather than from a node's table, so they get their
        # own boxes. Zero means "let the builder choose": it asks
        # `clean_shapes` for the smallest pair whose census is exact,
        # which is a different question from any number the user could
        # type and is worth being able to ask.
        # Spelled out one per line on purpose: `test_gui_static` reads the
        # `_var("name")` literals out of this source to check that every
        # preset key names a variable that exists, and a loop over a
        # tuple would hide all eight from it.
        self.var_kt_knees = self._var(
            "kt_knees", tk.DoubleVar(value=KNEE_DEFAULTS["kt_knees"]))
        self.var_kt_k = self._var(
            "kt_k", tk.DoubleVar(value=KNEE_DEFAULTS["kt_k"]))
        self.var_kt_rows = self._var(
            "kt_rows", tk.DoubleVar(value=KNEE_DEFAULTS["kt_rows"]))
        self.var_kc_radius = self._var(
            "kc_radius", tk.DoubleVar(value=KNEE_DEFAULTS["kc_radius"]))
        self.var_kc_pitch = self._var(
            "kc_pitch", tk.DoubleVar(value=KNEE_DEFAULTS["kc_pitch"]))
        self.var_kc_sides = self._var(
            "kc_sides", tk.DoubleVar(value=KNEE_DEFAULTS["kc_sides"]))
        self.var_kc_k = self._var(
            "kc_k", tk.DoubleVar(value=KNEE_DEFAULTS["kc_k"]))
        self.var_kc_turns = self._var(
            "kc_turns", tk.DoubleVar(value=KNEE_DEFAULTS["kc_turns"]))
        # The arms' tube lattice. Registered, so a preset can choose it;
        # zigzag is every shape measured before armchair existed.
        self.var_kc_arm = self._var("kc_arm", tk.StringVar(value="zigzag"))
        # Deliberately NOT registered: picking a measured shape sets the
        # four real parameters and is then done with. Registering it would
        # put a menu caption into saved settings and into presets, where
        # it means nothing.
        self.var_kc_pick = tk.StringVar(value="")
        self.var_j_radius = self._var("j_radius", tk.DoubleVar(value=6.0))
        self.var_j_arm = self._var("j_arm", tk.DoubleVar(value=22.0))
        self.var_j_blend = self._var("j_blend", tk.DoubleVar(value=4.0))
        self.var_hk_pattern = self._var("hk_pattern",
                                        tk.StringVar(value="sparse"))
        self.var_hk_nx = self._var("hk_nx", tk.IntVar(value=4))
        self.var_hk_ny = self._var("hk_ny", tk.IntVar(value=4))
        self.var_hk_period = self._var("hk_period", tk.IntVar(value=2))
        self.var_hk_density = self._var("hk_density", tk.DoubleVar(value=0.15))
        self.var_s_kind = self._var("s_kind", tk.StringVar(value="primitive"))
        self.var_s_cell = self._var("s_cell", tk.DoubleVar(value=36.0))
        self.var_s_thickness = self._var("s_thickness", tk.DoubleVar(value=0.0))
        self.var_s_goldberg = self._var("s_goldberg", tk.IntVar(value=1))
        self.var_gd_graph = self._var("gd_graph",
                                      tk.StringVar(value="super-icosahedron"))
        self.var_gd_m = self._var("gd_m", tk.IntVar(value=2))
        self.var_gd_freq = self._var("gd_freq", tk.IntVar(value=2))
        self.var_gd_rows = self._var("gd_rows", tk.IntVar(value=1))
        self.var_gd_wr = self._var("gd_wr", tk.IntVar(value=1))
        self.var_fr_kind = self._var("fr_kind",
                                     tk.StringVar(value="cube cage"))
        self.var_fr_m = self._var("fr_m", tk.IntVar(value=3))
        self.var_fr_rows = self._var("fr_rows", tk.IntVar(value=2))
        self.var_fr_class2 = self._var("fr_class2",
                                       tk.BooleanVar(value=False))
        self.var_gb_kind = self._var("gb_kind",
                                     tk.StringVar(value="primitive"))
        self.var_gb_m = self._var("gb_m", tk.IntVar(value=4))
        self.var_gb_class2 = self._var("gb_class2",
                                       tk.BooleanVar(value=False))
        self.var_gb_n = self._var("gb_n", tk.IntVar(value=0))
        self.var_gd_n = self._var("gd_n", tk.IntVar(value=0))
        self.var_gd_tol = self._var("gd_tol", tk.DoubleVar(value=0.5))
        self.var_gd_seed = self._var("gd_seed", tk.IntVar(value=0))
        self.var_gd_mirror = self._var("gd_mirror",
                                       tk.BooleanVar(value=False))
        self.var_gd_double = self._var("gd_double",
                                       tk.BooleanVar(value=False))
        self.var_nc_pent = self._var("nc_pent", tk.IntVar(value=1))
        self.var_nc_radius = self._var("nc_radius",
                                       tk.DoubleVar(value=22.0))
        self.var_nc_strict = self._var("nc_strict",
                                       tk.BooleanVar(value=True))
        self.var_tp_n = self._var("tp_n", tk.IntVar(value=5))
        self.var_tp_m = self._var("tp_m", tk.IntVar(value=5))
        self.var_tp_periods = self._var("tp_periods",
                                        tk.IntVar(value=110))
        self.var_tor_major = self._var("tor_major",
                                       tk.DoubleVar(value=20.0))
        self.var_tor_minor = self._var("tor_minor",
                                       tk.DoubleVar(value=5.0))
        self.var_hp_strict = self._var("hp_strict",
                                       tk.BooleanVar(value=True))
        self.var_ht_pattern = self._var("ht_pattern",
                                        tk.StringVar(value="r57"))
        self.var_ht_nx = self._var("ht_nx", tk.IntVar(value=12))
        self.var_ht_ny = self._var("ht_ny", tk.IntVar(value=4))
        self.var_ht_roll = self._var("ht_roll", tk.StringVar(value="a"))
        self.var_bam_n = self._var("bam_n", tk.IntVar(value=16))
        self.var_bam_m = self._var("bam_m", tk.IntVar(value=16))
        self.var_bam_comp = self._var("bam_comp", tk.IntVar(value=3))
        self.var_bam_len = self._var("bam_len", tk.DoubleVar(value=20.0))
        self.var_bam_orient = self._var("bam_orient",
                                        tk.StringVar(value="up"))
        self.var_bd_layout = self._var("bd_layout",
                                       tk.StringVar(value="chain"))
        self.var_bd_count = self._var("bd_count", tk.IntVar(value=3))
        self.var_bd_bead = self._var("bd_bead", tk.DoubleVar(value=7.0))
        self.var_bd_neck = self._var("bd_neck", tk.DoubleVar(value=3.0))
        self.var_bd_spacing = self._var("bd_spacing",
                                        tk.DoubleVar(value=0.0))
        self.var_bd_arms = self._var("bd_arms", tk.IntVar(value=4))
        self.var_bd_zig_angle = self._var("bd_zig_angle",
                                          tk.DoubleVar(value=45.0))
        self.var_bd_zig_leg = self._var("bd_zig_leg", tk.IntVar(value=3))
        self.var_sn_graph = self._var("sn_graph",
                                      tk.StringVar(value="super-graphene"))
        self.var_sn_scale = self._var("sn_scale", tk.DoubleVar(value=40.0))
        self.var_sn_radius = self._var("sn_radius", tk.DoubleVar(value=5.0))
        self.var_sn_blend = self._var("sn_blend", tk.DoubleVar(value=4.0))
        self.var_sn_goldberg = self._var("sn_goldberg", tk.IntVar(value=1))
        self.var_net_kind = self._var("net_kind", tk.StringVar(value="cubic"))
        self.var_net_cell = self._var("net_cell", tk.DoubleVar(value=40.0))
        self.var_net_radius = self._var("net_radius", tk.DoubleVar(value=6.0))
        self.var_net_blend = self._var("net_blend", tk.DoubleVar(value=5.0))
        # The formula stays the single value the job is built from; the
        # metal and chalcogen pickers below drive it. Keeping the formula
        # authoritative means the presets, which name a compound, need no
        # special case.
        self.var_tmd_material = self._var("tmd_material",
                                          tk.StringVar(value="MoS2"))
        self.var_tmd_metal = tk.StringVar(value="Mo")
        self.var_tmd_chalcogen = tk.StringVar(value="S")
        self._syncing_material = False
        self.var_tmd_phase = self._var("tmd_phase", tk.StringVar(value="2H"))
        self.var_tmd_stacking = self._var("tmd_stacking", tk.StringVar(value="2H"))
        self.var_tmd_layers = self._var("tmd_layers", tk.IntVar(value=1))
        self.var_tmd_nx = self._var("tmd_nx", tk.IntVar(value=1))
        self.var_tmd_ny = self._var("tmd_ny", tk.IntVar(value=1))
        self.var_tmd_width = self._var("tmd_width", tk.IntVar(value=8))
        self.var_tmd_length = self._var("tmd_length", tk.IntVar(value=2))
        self.var_tmd_edge = self._var("tmd_edge", tk.StringVar(value="zigzag"))
        self.var_tmd_termination = self._var("tmd_termination",
                                             tk.StringVar(value="mixed"))
        self.var_tmd_n = self._var("tmd_n", tk.IntVar(value=40))
        self.var_tmd_m = self._var("tmd_m", tk.IntVar(value=0))
        self.var_tmd_coil_radius = self._var("tmd_coil_radius",
                                             tk.DoubleVar(value=220.0))
        self.var_tmd_coil_pitch = self._var("tmd_coil_pitch",
                                            tk.DoubleVar(value=90.0))
        self.var_tmd_coil_turns = self._var("tmd_coil_turns",
                                            tk.DoubleVar(value=0.25))
        self.var_tmd_coil_hand = self._var("tmd_coil_hand",
                                           tk.StringVar(value="right"))
        self.var_tmd_sw_kind = self._var("tmd_sw_kind",
                                         tk.StringVar(value="primitive"))
        self.var_tmd_sw_cell = self._var("tmd_sw_cell",
                                         tk.DoubleVar(value=36.0))
        self.var_tmd_sw_parity = self._var("tmd_sw_parity",
                                           tk.StringVar(value="flip"))
        self.var_tmd_j_kind = self._var("tmd_j_kind", tk.StringVar(value="Y"))
        self.var_tmd_j_radius = self._var("tmd_j_radius",
                                          tk.DoubleVar(value=12.0))
        self.var_tmd_j_arm = self._var("tmd_j_arm", tk.DoubleVar(value=26.0))
        self.var_tmd_j_blend = self._var("tmd_j_blend", tk.DoubleVar(value=5.0))
        self.var_tmd_j_parity = self._var("tmd_j_parity",
                                          tk.StringVar(value="split"))
        self.var_het_bottom = self._var("het_bottom",
                                        tk.StringVar(value="graphene"))
        self.var_het_top = self._var("het_top", tk.StringVar(value="same"))
        self.var_het_angle = self._var("het_angle", tk.DoubleVar(value=7.34))
        self.var_het_max_index = self._var("het_max_index", tk.IntVar(value=40))
        self.var_het_gap = self._var("het_gap", tk.DoubleVar(value=3.35))
        self.var_het_third = self._var("het_third", tk.StringVar(value="none"))
        self.var_het_nx = self._var("het_nx", tk.IntVar(value=1))
        self.var_het_ny = self._var("het_ny", tk.IntVar(value=1))

        # A wraplength even though this is one short line: it is what marks
        # a label as an explanatory hint for ScrollableColumn._rewrap, and
        # without it this one alone kept clipping while the rest reflowed.
        self.lbl_radius = ttk.Label(box, text="", foreground="#2e86ab",
                                    wraplength=PARAM_COLUMN_WIDTH - 22,
                                    justify="left")

        self._param(box, "Body rings (length)", self.var_rings, 2, 30, 0,
                    integer=True, hard_hi=200, command=self._update_bend_hint)
        # Low end 2, not 1: a capped tube at freq=1 collapses (see
        # builders.capped_cnt.MIN_CAP_FREQ), and the slider offering it
        # meant a minute and a half of building before a message that
        # blamed a sweep. The bundle shares this control and shares the
        # floor for the same reason.
        self._param(box, "Subdivision freq (diameter)", self.var_freq,
                    MIN_CAP_FREQ, 8, 2, integer=True, hard_lo=MIN_CAP_FREQ,
                    hard_hi=20, command=self._update_radius_hint)
        self.lbl_radius.grid(row=4, column=0, columnspan=2, sticky="w", pady=(0, 6))
        self._param(box, "Bend angle (°)", self.var_bend, 0.0, 180.0, 5,
                    resolution=1.0, hard_hi=359.0,
                    command=self._update_bend_hint)
        self.lbl_bend = ttk.Label(box, text="", foreground=MUTED,
                                  font=("TkDefaultFont", 8),
                                  wraplength=PARAM_COLUMN_WIDTH - 22,
                                  justify="left")
        self.lbl_bend.grid(row=7, column=0, columnspan=2, sticky="w")
        self._param(box, "C–C bond (Å)", self.var_bond, 1.30, 1.55, 8,
                    resolution=0.005, hard_lo=1.20, hard_hi=1.80,
                    command=self._update_radius_hint)

        seed_row = ttk.Frame(box)
        seed_row.grid(row=10, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        ttk.Label(seed_row, text="Random seed").pack(side="left")
        ttk.Button(seed_row, text="🎲", width=3,
                   command=self.on_roll_seed).pack(side="right", padx=(4, 0))
        ttk.Spinbox(seed_row, from_=0, to=999999, textvariable=self.var_seed,
                    width=8).pack(side="right")

        # --- centreline shape
        obox = ttk.LabelFrame(parent, text="Chiral indices", padding=8)
        self.frame_open_tube = obox
        self._param(obox, "n", self.var_cnt_n, 1, 30, 0, integer=True,
                    command=lambda *_: self._update_open_tube_hint())
        self._param(obox, "m", self.var_cnt_m, 0, 30, 2, integer=True,
                    command=lambda *_: self._update_open_tube_hint())
        self._cnt_length = self._param(
            obox, "Length (Å)", self.var_cnt_length, 5.0, 200.0, 4,
            command=lambda *_: self._update_open_tube_hint())
        self._param(obox, "Vacuum (Å)", self.var_cnt_vacuum, 8.0, 30.0, 6)
        shape_row = ttk.Frame(obox)
        shape_row.grid(row=9, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        ttk.Label(shape_row, text="Shape").pack(side="left")
        ttk.Combobox(shape_row, textvariable=self.var_cnt_shape,
                     values=TUBE_SHAPES, state="readonly",
                     width=9).pack(side="right")
        self.var_cnt_shape.trace_add("write", lambda *_: self._on_tube_shape())
        self.lbl_open_tube = ttk.Label(obox, text="", foreground=MUTED,
                                       wraplength=330, justify="left")
        self.lbl_open_tube.grid(row=10, column=0, columnspan=3, sticky="w",
                                pady=(6, 0))
        obox.pack_forget()

        # --- nanoribbon. The builder has been in the package all along;
        #     the window simply never offered it.
        rbox = ttk.LabelFrame(parent, text="Ribbon", padding=8)
        self.frame_ribbon = rbox
        rbox.columnconfigure(0, weight=1)
        ttk.Label(rbox, text="Edge").grid(row=0, column=0, sticky="w")
        ttk.Combobox(rbox, textvariable=self.var_rib_edge,
                     values=RIBBON_EDGES, state="readonly", width=9).grid(
            row=0, column=1, sticky="e", pady=(0, 6))
        self.var_rib_edge.trace_add("write",
                                    lambda *_: self._update_ribbon_hint())
        self._param(rbox, "Width (rows)", self.var_rib_width, 2, 20, 1,
                    integer=True, hard_hi=120,
                    command=lambda *_: self._update_ribbon_hint())
        self._param(rbox, "Length (units)", self.var_rib_length, 2, 30, 3,
                    integer=True, hard_hi=200,
                    command=lambda *_: self._update_ribbon_hint())
        self._param(rbox, "Vacuum (Å)", self.var_rib_vacuum, 8.0, 30.0, 5)
        ttk.Checkbutton(rbox, text="Passivate edges with H",
                        variable=self.var_rib_passivate,
                        command=self._update_ribbon_hint).grid(
            row=7, column=0, columnspan=2, sticky="w", pady=(4, 0))
        ttk.Label(rbox, text="Bend").grid(row=8, column=0, sticky="w",
                                          pady=(4, 0))
        ttk.Combobox(rbox, textvariable=self.var_rib_bend,
                     values=list(BEND_PLANES), state="readonly",
                     width=13).grid(row=8, column=1, sticky="e", pady=(4, 0))
        ttk.Label(rbox, foreground=MUTED, wraplength=PARAM_COLUMN_WIDTH - 22,
                  justify="left", font=("TkDefaultFont", 8),
                  text="Out of plane curls the sheet like paper: an "
                       "isometry, so bonds stay 1.4197–1.4200 Å and the "
                       "strain budget does nothing. In plane bends it the "
                       "hard way and is trimmed to the budget — measured "
                       "on the same ribbon and path, 15.6 Å of Z out of "
                       "plane against 2.5 Å in it. Any shape but "
                       "«straight» makes the ribbon finite.").grid(
                           row=9, column=0, columnspan=2, sticky="w",
                           pady=(2, 0))
        self.lbl_ribbon = ttk.Label(rbox, text="", foreground=MUTED,
                                    wraplength=PARAM_COLUMN_WIDTH - 22,
                                    justify="left")
        self.lbl_ribbon.grid(row=10, column=0, columnspan=2, sticky="w",
                             pady=(6, 0))
        rbox.pack_forget()

        sbox = ttk.LabelFrame(parent, text="Centreline", padding=8)
        sbox.pack(fill="x", pady=(8, 0))
        self.frame_centreline = sbox
        # Laid out with grid throughout: _param grids, and tkinter forbids
        # mixing grid and pack in one container.
        sbox.columnconfigure(0, weight=1)
        ttk.Label(sbox, text="Shape").grid(row=0, column=0, sticky="w")
        ttk.Combobox(sbox, textvariable=self.var_shape, values=SHAPES,
                     state="readonly", width=11).grid(row=0, column=1, sticky="e",
                                                      pady=(0, 6))
        self._param(sbox, "Waviness", self.var_waviness, 0.0, 1.0, 1,
                    resolution=0.05)
        # Periods of a repeating shape. The same box the helix uses, so
        # «zigzag» does not need a second one that means the same thing.
        self._param(sbox, "Turns / periods", self.var_coil_turns, 0.5, 6.0, 2,
                    resolution=0.5, hard_hi=20.0)
        self._param(sbox, "Control points", self.var_shape_points, 4, 20, 3,
                    integer=True, hard_hi=60)
        self._param(sbox, "Strain budget", self.var_max_strain, 0.02, 0.25, 5,
                    resolution=0.01, hard_hi=0.5, command=self._update_strain_hint)
        self.lbl_strain = ttk.Label(sbox, text="", foreground=MUTED,
                                    font=("TkDefaultFont", 8), wraplength=230,
                                    justify="left")
        self.lbl_strain.grid(row=7, column=0, columnspan=2, sticky="w")
        self.var_shape.trace_add("write", lambda *_: self._on_shape_change())
        ttk.Label(sbox, text="Thinner + longer tubes curve more at the same "
                             "strain — lower the frequency and raise the rings.",
                  foreground=MUTED, font=("TkDefaultFont", 8), wraplength=230,
                  justify="left").grid(row=8, column=0, columnspan=2, sticky="w",
                                       pady=(4, 0))

        # --- coil dimensions, in real Å. Shared by the swept helix (where
        # they size the tube) and the relaxed coil (where they size the
        # implicit surface), hence a top-level panel.
        self.frame_coil = ttk.LabelFrame(parent, text="Coil", padding=8)
        self.frame_coil.pack(fill="x", pady=(8, 0))
        self.frame_coil.columnconfigure(0, weight=1)
        self._param(self.frame_coil, "Coil radius (Å)", self.var_coil_radius,
                    15.0, 200.0, 0, resolution=0.5, hard_hi=2000.0,
                    command=self._update_coil_hint)
        self._param(self.frame_coil, "Coil pitch (Å)", self.var_coil_pitch,
                    5.0, 100.0, 2, resolution=0.5, hard_hi=1000.0,
                    command=self._update_coil_hint)
        self._param(self.frame_coil, "Turns", self.var_coil_turns,
                    0.5, 5.0, 4, resolution=0.05, hard_hi=40.0,
                    command=self._update_coil_hint)
        # Rows 6 and 7 -- the taper's own label/entry and its slider. The
        # legend below used to be gridded at row 7 as well, on top of the
        # slider, so the taper looked like a number box with no slider at
        # all. It now has its own row.
        self._coil_taper = self._param(
            self.frame_coil, "Taper (end/start R)", self.var_coil_taper,
            0.3, 2.0, 6, resolution=0.05, hard_lo=0.05, hard_hi=10.0,
            command=self._update_coil_hint)
        self.frame_coil_hand = ttk.Frame(self.frame_coil)
        self.frame_coil_hand.grid(row=8, column=0, columnspan=2, sticky="ew",
                                  pady=(2, 2))
        ttk.Label(self.frame_coil_hand, text="Handedness").pack(side="left")
        ttk.Combobox(self.frame_coil_hand, textvariable=self.var_coil_hand,
                     values=["right", "left"], state="readonly",
                     width=7).pack(side="right")
        self.lbl_coil_legend = ttk.Label(
            self.frame_coil, foreground=MUTED, font=("TkDefaultFont", 8),
            wraplength=225, justify="left",
            text="Coil radius: how far the tube's centre sits from the helix "
                 "axis — the spring's own radius, not the tube's.\n"
                 "Coil pitch: how far one full turn rises. Close to the tube "
                 "width gives a tight spring; several times it gives an open "
                 "spiral.\n"
                 "Turns: complete revolutions. Under two does not read as a "
                 "coil.\n"
                 "Taper: end radius over start radius. 1 is a cylinder, "
                 "below 1 a cone.",
        )
        self.lbl_coil_legend.grid(row=9, column=0, columnspan=2, sticky="w",
                                  pady=(4, 2))
        self.lbl_coil = ttk.Label(self.frame_coil, text="", foreground=MUTED,
                                  font=("TkDefaultFont", 8), wraplength=225,
                                  justify="left")
        self.lbl_coil.grid(row=10, column=0, columnspan=2, sticky="w")
        # Only the relaxed coil sets its tube radius freely; the swept
        # helix takes it from the lattice-quantised frequency.
        self.frame_coil_tube = ttk.Frame(self.frame_coil)
        self.frame_coil_tube.grid(row=11, column=0, columnspan=2, sticky="ew")
        self.frame_coil_tube.columnconfigure(0, weight=1)
        self._param(self.frame_coil_tube, "Tube radius (Å)",
                    self.var_coil_tube_radius, 4.0, 12.0, 0, resolution=0.1,
                    hard_lo=2.0, hard_hi=30.0, command=self._update_coil_hint)
        # Seen down the axis a real coil is a polygon, not a circle. Liu
        # et al. show the (6,6) coil's top view as a hexagonal torus and
        # say it matches what is observed; measured here, concentrating
        # the curvature at six knees puts every pentagon on the outer
        # wall, where the smooth helix leaves two of eleven inside.
        self._coil_sides = self._param(
            self.frame_coil_tube, "Sides per turn (0 = smooth)",
            self.var_coil_sides, 0, 12, 2, integer=True, hard_hi=24,
            command=self._update_coil_hint)
        ttk.Checkbutton(self.frame_coil_tube, text="Pin ends (hold the pitch)",
                        variable=self.var_pin_ends).grid(
            row=2, column=0, columnspan=2, sticky="w", pady=(2, 2))
        ttk.Label(self.frame_coil_tube,
                  text="Rings follow the curvature here: pentagons inside, "
                       "heptagons outside, so bonds stay graphitic instead of "
                       "stretching. Slower to build.",
                  foreground=MUTED, font=("TkDefaultFont", 8), wraplength=225,
                  justify="left").grid(row=3, column=0, columnspan=2, sticky="w")

        # --- defects
        dbox = ttk.LabelFrame(parent, text="Defects", padding=8)
        dbox.pack(fill="x", pady=(8, 0))
        self.frame_defects = dbox
        dbox.columnconfigure(0, weight=1)
        self._param(dbox, "Stone–Wales (5-7-7-5)", self.var_n_sw, 0, 12, 0,
                    integer=True, hard_hi=200)
        self._param(dbox, "Divacancy (5-8-5)", self.var_n_dv, 0, 12, 2,
                    integer=True, hard_hi=200)
        ttk.Label(dbox, text="Both are Euler-neutral: they change ring types, "
                             "never the pentagon budget.",
                  foreground=MUTED, font=("TkDefaultFont", 8), wraplength=230,
                  justify="left").grid(row=4, column=0, columnspan=2, sticky="w")

        # --- junction
        self.frame_junction = ttk.LabelFrame(parent, text="Junction", padding=8)
        self.frame_junction.columnconfigure(0, weight=1)
        ttk.Label(self.frame_junction, text="Kind").grid(row=0, column=0, sticky="w")
        ttk.Combobox(self.frame_junction, textvariable=self.var_j_kind,
                     values=JUNCTION_KINDS, state="readonly", width=8).grid(
            row=0, column=1, sticky="e", pady=(0, 6))
        self._param(self.frame_junction, "Arm radius (Å)", self.var_j_radius,
                    4.0, 14.0, 1, resolution=0.1, hard_lo=2.0, hard_hi=40.0)
        self._param(self.frame_junction, "Arm length (Å)", self.var_j_arm,
                    10.0, 60.0, 3, resolution=0.5, hard_hi=400.0)
        self._param(self.frame_junction, "Neck blend (Å)", self.var_j_blend,
                    1.0, 12.0, 5, resolution=0.1, hard_hi=40.0)
        ttk.Label(self.frame_junction,
                  text="The branch is a saddle, so the remesher tiles it with "
                       "heptagons — nothing prescribes them.",
                  foreground=MUTED, font=("TkDefaultFont", 8), wraplength=230,
                  justify="left").grid(row=7, column=0, columnspan=2, sticky="w")

        # --- Goldberg route: flat graphene patches on a coarse map
        self.frame_gb = ttk.LabelFrame(
            parent, text="Superstructure (Goldberg-Coxeter)", padding=8)
        self.frame_gb.columnconfigure(0, weight=1)
        ttk.Label(self.frame_gb, text="Map").grid(row=0, column=0, sticky="w")
        ttk.Combobox(self.frame_gb, textvariable=self.var_gb_kind,
                     values=sorted(GOLDBERG_MAPS), state="readonly",
                     width=14).grid(row=0, column=1, sticky="e", pady=(0, 6))
        self._param(self.frame_gb, "Index m (rings between defects)",
                    self.var_gb_m, 2, 8, 1, integer=True, hard_lo=1,
                    hard_hi=16, command=self._update_gb_hint)
        ttk.Checkbutton(self.frame_gb, text="Class II, (m, m) instead of (m, 0)",
                        variable=self.var_gb_class2,
                        command=self._update_gb_hint).grid(
            row=3, column=0, columnspan=2, sticky="w")
        self._param(self.frame_gb, "Index n (chiral; class II overrides)",
                    self.var_gb_n, 0, 6, 5, integer=True, hard_lo=0,
                    hard_hi=16, command=self._update_gb_hint)
        self.lbl_gb = ttk.Label(self.frame_gb, text="", foreground=MUTED,
                                wraplength=260, justify="left")
        self.lbl_gb.grid(row=7, column=0, columnspan=2, sticky="w")
        self.var_gb_kind.trace_add("write", lambda *_: self._update_gb_hint())

        # --- geodesic route: deltahedral cages
        self.frame_gd = ttk.LabelFrame(
            parent, text="Cage of tubes (geodesic nodes)", padding=8)
        self.frame_gd.columnconfigure(0, weight=1)
        ttk.Label(self.frame_gd, text="Cage").grid(row=0, column=0,
                                                   sticky="w")
        ttk.Combobox(self.frame_gd, textvariable=self.var_gd_graph,
                     values=sorted(GEODESIC_CAGES), state="readonly",
                     width=18).grid(row=0, column=1, sticky="e", pady=(0, 6))
        self._param(self.frame_gd, "Index m (tube = 6m rings)",
                    self.var_gd_m, 1, 4, 1, integer=True, hard_lo=1,
                    hard_hi=6, command=self._update_gd_hint)
        self._param(self.frame_gd, "Node sphere frequency", self.var_gd_freq,
                    2, 6, 3, integer=True, hard_lo=2, hard_hi=8,
                    command=self._update_gd_hint)
        self._param(self.frame_gd, "Rows per arm", self.var_gd_rows,
                    1, 4, 5, integer=True, hard_lo=1, hard_hi=12,
                    command=self._update_gd_hint)
        self.lbl_gd = ttk.Label(self.frame_gd, text="", foreground=MUTED,
                                wraplength=260, justify="left")
        self._param(self.frame_gd, "Index n (chiral GC(m, n))",
                    self.var_gd_n, 0, 4, 7, integer=True, hard_lo=0,
                    hard_hi=8, command=self._update_gd_hint)
        self._param(self.frame_gd,
                    "Window radius (tube = 6·r·m rings; 0 = largest)",
                    self.var_gd_wr, 0, 4, 9, integer=True, hard_lo=0,
                    hard_hi=8, command=self._update_gd_hint)
        self._param(self.frame_gd, "Arm miss tolerance (deg)",
                    self.var_gd_tol, 0.5, 5.0, 11, resolution=0.5,
                    hard_lo=0.1, hard_hi=15.0, command=self._update_gd_hint)
        self._param(self.frame_gd, "Frame-fit seed", self.var_gd_seed,
                    0, 9, 13, integer=True, hard_lo=0, hard_hi=9999)
        ttk.Checkbutton(self.frame_gd,
                        text="Enantiomer (reflect the finished atoms)",
                        variable=self.var_gd_mirror).grid(
            row=15, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(self.frame_gd,
                        text="Interpenetrated pair (both labyrinths)",
                        variable=self.var_gd_double).grid(
            row=16, column=0, columnspan=2, sticky="w")
        self.lbl_gd.grid(row=17, column=0, columnspan=2, sticky="w")
        self.var_gd_graph.trace_add("write", lambda *_: self._gd_cage_changed())

        # --- frame route: octahedral nodes and prism arms
        self.frame_fr = ttk.LabelFrame(
            parent, text="Superstructure (octahedral frame)", padding=8)
        self.frame_fr.columnconfigure(0, weight=1)
        ttk.Label(self.frame_fr, text="Frame").grid(row=0, column=0,
                                                    sticky="w")
        ttk.Combobox(self.frame_fr, textvariable=self.var_fr_kind,
                     values=sorted(FRAMES), state="readonly",
                     width=16).grid(row=0, column=1, sticky="e", pady=(0, 6))
        self._param(self.frame_fr, "Index m (tube = 4m or 6m rings)",
                    self.var_fr_m, 2, 5, 1, integer=True, hard_lo=1,
                    hard_hi=8, command=self._update_fr_hint)
        self._param(self.frame_fr, "Rows per arm", self.var_fr_rows,
                    0, 6, 3, integer=True, hard_lo=0, hard_hi=20,
                    command=self._update_fr_hint)
        ttk.Checkbutton(self.frame_fr, text="Class II, (m, m)",
                        variable=self.var_fr_class2,
                        command=self._update_fr_hint).grid(
            row=5, column=0, columnspan=2, sticky="w")
        self.lbl_fr = ttk.Label(self.frame_fr, text="", foreground=MUTED,
                                wraplength=260, justify="left")
        self.lbl_fr.grid(row=6, column=0, columnspan=2, sticky="w")
        self.var_fr_kind.trace_add("write", lambda *_: self._update_fr_hint())

        # --- knee route: the lattice node behind a cell or a junction
        self.frame_knee = ttk.LabelFrame(
            parent, text="Knee node (exact census)", padding=8)
        self.frame_knee.columnconfigure(0, weight=1)
        ttk.Label(self.frame_knee, text="Schwarzite cell").grid(
            row=0, column=0, sticky="w")
        ttk.Combobox(self.frame_knee, textvariable=self.var_knee_cell,
                     values=sorted(SCHWARZITE_CELLS), state="readonly",
                     width=10).grid(row=0, column=1, sticky="e", pady=(0, 6))
        ttk.Label(self.frame_knee, text="Junction node").grid(
            row=1, column=0, sticky="w")
        ttk.Combobox(self.frame_knee, textvariable=self.var_knee_node,
                     values=sorted(JUNCTION_AXES), state="readonly",
                     width=10).grid(row=1, column=1, sticky="e", pady=(0, 6))
        ttk.Label(self.frame_knee, text="Sheet net").grid(
            row=2, column=0, sticky="w")
        ttk.Combobox(self.frame_knee, textvariable=self.var_knee_net,
                     values=sorted(DEFAULT_SUPERNET_SHAPE), state="readonly",
                     width=14).grid(row=2, column=1, sticky="e", pady=(0, 6))
        self._param(self.frame_knee, "Circumference (mesh)",
                    self.var_knee_k, 8.0, 28.0, 3, integer=True,
                    resolution=1.0, hard_lo=6.0, hard_hi=40.0,
                    command=self._update_knee_hint)
        self._param(self.frame_knee, "Arm rows", self.var_knee_rows,
                    5.0, 15.0, 5, integer=True, resolution=2.0,
                    hard_lo=3.0, hard_hi=31.0,
                    command=self._update_knee_hint)
        self.lbl_knee = ttk.Label(
            self.frame_knee, text="", foreground=MUTED,
            font=("TkDefaultFont", 8), wraplength=230, justify="left")
        ttk.Checkbutton(self.frame_knee,
                        text="Interpenetrated pair (schwarzite cells)",
                        variable=self.var_knee_double).grid(
            row=7, column=0, columnspan=2, sticky="w")
        self.lbl_knee.grid(row=8, column=0, columnspan=2, sticky="w")
        for var in (self.var_knee_cell, self.var_knee_node,
                    self.var_knee_net):
            var.trace_add("write", lambda *_: self._knee_kind_changed())

        # --- knee route: the toroid and the two coils. These have no
        # node table -- the ring is closed by its own knee count and the
        # coil by its helix -- so they carry their own boxes rather than
        # sharing the node frame above.
        self.frame_knee_toroid = ttk.LabelFrame(
            parent, text="Knee toroid (exact census)", padding=8)
        self.frame_knee_toroid.columnconfigure(0, weight=1)
        self._param(self.frame_knee_toroid, "Knees", self.var_kt_knees,
                    3.0, 12.0, 0, integer=True, resolution=1.0,
                    hard_lo=3.0, hard_hi=36.0,
                    command=self._update_knee_toroid_hint)
        self._param(self.frame_knee_toroid, "Circumference (0 = auto)",
                    self.var_kt_k, 0.0, 28.0, 2, integer=True,
                    resolution=1.0, hard_lo=0.0, hard_hi=40.0,
                    command=self._update_knee_toroid_hint)
        self._param(self.frame_knee_toroid, "Arm rows (0 = auto)",
                    self.var_kt_rows, 0.0, 21.0, 4, integer=True,
                    resolution=1.0, hard_lo=0.0, hard_hi=41.0,
                    command=self._update_knee_toroid_hint)
        self.lbl_knee_toroid = ttk.Label(
            self.frame_knee_toroid, text="", foreground=MUTED,
            font=("TkDefaultFont", 8), wraplength=230, justify="left")
        self.lbl_knee_toroid.grid(row=6, column=0, columnspan=2, sticky="w")

        self.frame_knee_coil = ttk.LabelFrame(
            parent, text="Knee coil (exact census)", padding=8)
        self.frame_knee_coil.columnconfigure(0, weight=1)
        # 0.05 Å and not 0.5: the periodic wrap closes in windows 0.45 to
        # 1.05 Å wide, and measured at the shipped shape exactly ONE of
        # the seventeen radii a 0.5 Å step reaches between 10 and 18 Å
        # closes. A slider that cannot land in a window reads as a
        # builder that has stopped working.
        self._param(self.frame_knee_coil, "Coil radius (Å)",
                    self.var_kc_radius, 6.0, 40.0, 0, resolution=0.05,
                    hard_lo=3.0, hard_hi=120.0,
                    command=self._update_knee_coil_hint)
        self._param(self.frame_knee_coil, "Pitch (Å)", self.var_kc_pitch,
                    6.0, 30.0, 2, resolution=0.5, hard_lo=2.0,
                    hard_hi=120.0, command=self._update_knee_coil_hint)
        self._param(self.frame_knee_coil, "Sides per turn",
                    self.var_kc_sides, 4.0, 16.0, 4, integer=True,
                    resolution=1.0, hard_lo=3.0, hard_hi=36.0,
                    command=self._update_knee_coil_hint)
        self._param(self.frame_knee_coil, "Circumference (mesh)",
                    self.var_kc_k, 6.0, 20.0, 6, integer=True,
                    resolution=1.0, hard_lo=4.0, hard_hi=40.0,
                    command=self._update_knee_coil_hint)
        self.row_kc_turns = self._param(
            self.frame_knee_coil, "Turns", self.var_kc_turns, 1.0, 6.0, 8,
            integer=True, resolution=1.0, hard_lo=1.0, hard_hi=20.0,
            command=self._update_knee_coil_hint)
        # A catalogue, above the search and below the boxes, because it
        # answers the half the search cannot: whether the wall came out
        # as carbon. Picking one fills the four boxes and nothing else --
        # they stay editable, and the mode's other settings are left
        # alone. That is what separates this from a preset.
        self.row_kc_measured = (
            ttk.Label(self.frame_knee_coil, text="Measured shapes"),
            ttk.Combobox(self.frame_knee_coil, textvariable=self.var_kc_pick,
                         values=[c.label for c in MEASURED_PERIODIC_COILS],
                         state="readonly"),
        )
        self.row_kc_measured[0].grid(row=10, column=0, columnspan=2,
                                     sticky="w", pady=(6, 0))
        self.row_kc_measured[1].grid(row=11, column=0, columnspan=2,
                                     sticky="ew")
        self.row_kc_measured[1].bind("<<ComboboxSelected>>",
                                     self._apply_measured_coil)
        # Only the periodic mode needs it: the finite coil keeps its two
        # rims and has no wrap to weld, so every radius builds.
        self.btn_kc_search = ttk.Button(
            self.frame_knee_coil, text="Find a radius that closes",
            command=self.on_find_closing_radius)
        self.btn_kc_search.grid(row=9, column=0, columnspan=2, sticky="ew",
                                pady=(6, 0))
        ttk.Label(self.frame_knee_coil,
                  text="Arm lattice (zigzag: k of (k,0); armchair: n of (n,n))",
                  wraplength=230, justify="left").grid(
            row=13, column=0, columnspan=2, sticky="w", pady=(6, 0))
        box_arm = ttk.Combobox(self.frame_knee_coil,
                               textvariable=self.var_kc_arm,
                               values=["zigzag", "armchair"], state="readonly")
        box_arm.grid(row=14, column=0, columnspan=2, sticky="ew")
        box_arm.bind("<<ComboboxSelected>>",
                     lambda _e: self._update_knee_coil_hint())
        self.lbl_knee_coil = ttk.Label(
            self.frame_knee_coil, text="", foreground=MUTED,
            font=("TkDefaultFont", 8), wraplength=230, justify="left")
        self.lbl_knee_coil.grid(row=12, column=0, columnspan=2, sticky="w")

        # --- haeckelite
        self.frame_haeckelite = ttk.LabelFrame(
            parent, text="Haeckelite (patterned Stone-Wales)", padding=8)
        self.frame_haeckelite.columnconfigure(0, weight=1)
        ttk.Label(self.frame_haeckelite, text="Pattern").grid(
            row=0, column=0, sticky="w")
        ttk.Combobox(self.frame_haeckelite, textvariable=self.var_hk_pattern,
                     values=list(HAECKELITE_PATTERNS), state="readonly",
                     width=10).grid(row=0, column=1, sticky="e", pady=(0, 6))
        # Each `_param` takes two grid rows -- its label and entry, then its
        # slider -- so these run 1, 3, 5, 7 and the hint lands on 9.
        self._param(self.frame_haeckelite, "Cells along x", self.var_hk_nx,
                    3, 10, 1, integer=True, hard_lo=3, hard_hi=20,
                    command=self._update_haeckelite_hint)
        self._param(self.frame_haeckelite, "Cells along y", self.var_hk_ny,
                    2, 10, 3, integer=True, hard_lo=2, hard_hi=20,
                    command=self._update_haeckelite_hint)
        self._param(self.frame_haeckelite, "Period (stripes, sparse)",
                    self.var_hk_period, 1, 6, 5, integer=True,
                    hard_lo=1, hard_hi=12)
        self._param(self.frame_haeckelite, "Density (random)",
                    self.var_hk_density, 0.05, 1.0, 7, resolution=0.05,
                    hard_lo=0.01, hard_hi=1.0)
        self.lbl_haeckelite = ttk.Label(
            self.frame_haeckelite, text="", foreground=MUTED,
            font=("TkDefaultFont", 8), wraplength=230, justify="left")
        self.lbl_haeckelite.grid(row=9, column=0, columnspan=2, sticky="w")
        # The combobox has no `_param` trace of its own, and the hint's text
        # depends on the pattern ("none" returns graphene), so without this
        # it would describe the previously selected one.
        self.var_hk_pattern.trace_add(
            "write", lambda *_: self._update_haeckelite_hint())

        # --- schwarzite
        self.frame_schwarzite = ttk.LabelFrame(parent, text="Schwarzite", padding=8)
        self.frame_schwarzite.columnconfigure(0, weight=1)
        ttk.Label(self.frame_schwarzite, text="Surface").grid(row=0, column=0,
                                                              sticky="w")
        ttk.Combobox(self.frame_schwarzite, textvariable=self.var_s_kind,
                     values=SCHWARZITE_KINDS, state="readonly", width=10).grid(
            row=0, column=1, sticky="e", pady=(0, 6))
        self._param(self.frame_schwarzite, "Cell length (Å)", self.var_s_cell,
                    30.0, 56.0, 1, resolution=0.5, hard_lo=20.0, hard_hi=120.0)
        self._param(self.frame_schwarzite, "Thickness offset", self.var_s_thickness,
                    -0.4, 0.4, 3, resolution=0.02, hard_lo=-1.0, hard_hi=1.0)
        # Coarse remesh + exact graphene patches (builders/goldberg.py).
        self._param(self.frame_schwarzite, "Goldberg refinement",
                    self.var_s_goldberg, 1, 3, 6, integer=True,
                    hard_lo=1, hard_hi=4)
        ttk.Label(self.frame_schwarzite,
                  text="A periodic unit cell: tubes leave one face and return "
                       "through the opposite one. Bigger cells curve more "
                       "gently and relax cleaner — minimum 30 Å primitive, "
                       "36 gyroid and diamond.",
                  foreground=MUTED, font=("TkDefaultFont", 8), wraplength=230,
                  justify="left").grid(row=5, column=0, columnspan=2, sticky="w")

        # --- 3D interconnected nanotube network
        # --- nanocone
        self.frame_nc = ttk.LabelFrame(parent, text="Nanocone", padding=8)
        self.frame_nc.columnconfigure(0, weight=1)
        self._param(self.frame_nc, "Pentagons at apex", self.var_nc_pent,
                    1, 3, 0, integer=True, command=self._update_nc_hint)
        self._param(self.frame_nc, "Slant radius (Å)", self.var_nc_radius,
                    8.0, 60.0, 2, resolution=1.0,
                    command=self._update_nc_hint)
        ttk.Checkbutton(
            self.frame_nc,
            text="Only the clean cone (1 pentagon)",
            variable=self.var_nc_strict,
            command=self._update_nc_hint).grid(row=4, column=0, columnspan=2,
                                               sticky="w")
        self.lbl_nc = ttk.Label(self.frame_nc, text="", foreground=MUTED,
                                wraplength=260, justify="left")
        self.lbl_nc.grid(row=5, column=0, columnspan=2, sticky="w")

        # --- toroid, polyhex route
        self.frame_tp = ttk.LabelFrame(parent, text="Toroid (all hexagons)",
                                       padding=8)
        self.frame_tp.columnconfigure(0, weight=1)
        self._param(self.frame_tp, "Chiral index n", self.var_tp_n,
                    2, 20, 0, integer=True, command=self._update_tp_hint)
        self._param(self.frame_tp, "Chiral index m", self.var_tp_m,
                    0, 20, 2, integer=True, command=self._update_tp_hint)
        self._param(self.frame_tp, "Periods round the ring",
                    self.var_tp_periods, 10, 400, 4, integer=True,
                    command=self._update_tp_hint)
        self.lbl_tp = ttk.Label(self.frame_tp, text="", foreground=MUTED,
                                wraplength=260, justify="left")
        self.lbl_tp.grid(row=6, column=0, columnspan=2, sticky="w")

        # --- toroid
        self.frame_tor = ttk.LabelFrame(parent, text="Carbon toroid",
                                        padding=8)
        self.frame_tor.columnconfigure(0, weight=1)
        self._param(self.frame_tor, "Ring radius R (Å)", self.var_tor_major,
                    8.0, 80.0, 0, resolution=1.0,
                    command=self._update_tor_hint)
        self._param(self.frame_tor, "Tube radius r (Å)", self.var_tor_minor,
                    2.0, 15.0, 2, resolution=0.5,
                    command=self._update_tor_hint)
        self.lbl_tor = ttk.Label(self.frame_tor, text="", foreground=MUTED,
                                 wraplength=260, justify="left")
        self.lbl_tor.grid(row=4, column=0, columnspan=2, sticky="w")

        # --- heptanene
        self.frame_hp = ttk.LabelFrame(parent, text="Heptanene", padding=8)
        self.frame_hp.columnconfigure(0, weight=1)
        ttk.Checkbutton(
            self.frame_hp,
            text="Refuse if it is not carbon (recommended)",
            variable=self.var_hp_strict).grid(row=0, column=0, columnspan=2,
                                              sticky="w")
        self.lbl_hp = ttk.Label(
            self.frame_hp,
            text=("A trivalent net of nothing but heptagons. The Euler "
                  "budget rules out a sphere (it would need −12 heptagons) "
                  "and a flat periodic sheet (0), so it exists only in "
                  "hyperbolic geometry — and Hilbert's theorem then says "
                  "there is no flat sheet to build at any size. The "
                  "smallest orientable one is the Klein quartic: 24 "
                  "heptagons, 56 atoms, genus 3. Its geometry does not "
                  "reach carbon (bonds 1.11–1.70 Å), and the refusal is "
                  "the result. Untick to look at it anyway."),
            foreground=MUTED, wraplength=260, justify="left")
        self.lbl_hp.grid(row=1, column=0, columnspan=2, sticky="w")

        # --- haeckelite tube
        self.frame_ht = ttk.LabelFrame(parent, text="Haeckelite tube",
                                       padding=8)
        self.frame_ht.columnconfigure(0, weight=1)
        ttk.Label(self.frame_ht, text="Pattern").grid(
            row=0, column=0, sticky="w")
        ttk.Combobox(self.frame_ht, textvariable=self.var_ht_pattern,
                     values=list(HAECKELITE_PATTERNS), state="readonly",
                     width=12).grid(row=0, column=1, sticky="ew")
        ttk.Label(self.frame_ht, text="Roll along").grid(
            row=1, column=0, sticky="w")
        ttk.Combobox(self.frame_ht, textvariable=self.var_ht_roll,
                     values=["a", "b"], state="readonly",
                     width=12).grid(row=1, column=1, sticky="ew")
        self._param(self.frame_ht, "Cells along x", self.var_ht_nx,
                    4, 40, 2, integer=True, command=self._update_ht_hint)
        self._param(self.frame_ht, "Cells along y", self.var_ht_ny,
                    2, 40, 4, integer=True, command=self._update_ht_hint)
        self.lbl_ht = ttk.Label(self.frame_ht, text="", foreground=MUTED,
                                wraplength=260, justify="left")
        self.lbl_ht.grid(row=6, column=0, columnspan=2, sticky="w")
        for _var in (self.var_ht_pattern, self.var_ht_roll):
            _var.trace_add("write", lambda *_: self._update_ht_hint())

        # --- bamboo
        self.frame_bam = ttk.LabelFrame(
            parent, text="Bamboo tube (cups inside a nanotube)", padding=8)
        self.frame_bam.columnconfigure(1, weight=1)
        ttk.Label(self.frame_bam, text="n, m").grid(row=0, column=0,
                                                    sticky="w")
        nm = ttk.Frame(self.frame_bam)
        nm.grid(row=0, column=1, sticky="w")
        ttk.Spinbox(nm, from_=6, to=40, increment=1, width=4,
                    textvariable=self.var_bam_n).pack(side="left")
        ttk.Spinbox(nm, from_=0, to=40, increment=1, width=4,
                    textvariable=self.var_bam_m).pack(side="left", padx=2)
        ttk.Label(self.frame_bam, text="Compartments").grid(row=1, column=0,
                                                            sticky="w")
        ttk.Spinbox(self.frame_bam, from_=1, to=12, increment=1, width=6,
                    textvariable=self.var_bam_comp).grid(row=1, column=1,
                                                         sticky="w")
        ttk.Label(self.frame_bam, text="Length (Å)").grid(row=2, column=0,
                                                          sticky="w")
        ttk.Spinbox(self.frame_bam, from_=5.0, to=80.0, increment=1.0,
                    width=6, textvariable=self.var_bam_len).grid(
                        row=2, column=1, sticky="w")
        ttk.Label(self.frame_bam, text="Cups point").grid(row=3, column=0,
                                                          sticky="w")
        ttk.Combobox(self.frame_bam, textvariable=self.var_bam_orient,
                     values=list(CUP_ORIENTATIONS), state="readonly",
                     width=9).grid(row=3, column=1, sticky="w")
        ttk.Label(self.frame_bam, foreground=MUTED, wraplength=250,
                  justify="left", font=("TkDefaultFont", 8),
                  text="The cups are separate graphitic pieces held by "
                       "van der Waals, not bonded to the wall: a sealed "
                       "septum is not a manifold surface, so no closed "
                       "carbon network has one. The tube must be WIDE -- "
                       "a (10,10) holds no cup at all. Compartment "
                       "length is a target; the lattice quantises the "
                       "period and the achieved value is "
                       "reported.").grid(row=4, column=0, columnspan=2,
                                         sticky="w", pady=(4, 0))

        # --- bead chain
        self.frame_bd = ttk.LabelFrame(
            parent, text="Graphitic spheres joined by necks", padding=8)
        self.frame_bd.columnconfigure(1, weight=1)
        ttk.Label(self.frame_bd, text="Layout").grid(row=0, column=0,
                                                     sticky="w")
        ttk.Combobox(self.frame_bd, textvariable=self.var_bd_layout,
                     values=list(BEAD_LAYOUTS), state="readonly",
                     width=8).grid(row=0, column=1, sticky="w")
        ttk.Label(self.frame_bd, text="Beads").grid(row=1, column=0,
                                                    sticky="w")
        ttk.Spinbox(self.frame_bd, from_=2, to=24, increment=1, width=6,
                    textvariable=self.var_bd_count).grid(row=1, column=1,
                                                         sticky="w")
        ttk.Label(self.frame_bd, text="Bead R (Å)").grid(row=2, column=0,
                                                         sticky="w")
        ttk.Spinbox(self.frame_bd, from_=3.0, to=25.0, increment=0.5,
                    width=6, textvariable=self.var_bd_bead).grid(
                        row=2, column=1, sticky="w")
        ttk.Label(self.frame_bd, text="Neck R (Å)").grid(row=3, column=0,
                                                         sticky="w")
        ttk.Spinbox(self.frame_bd, from_=1.5, to=15.0, increment=0.5,
                    width=6, textvariable=self.var_bd_neck).grid(
                        row=3, column=1, sticky="w")
        ttk.Label(self.frame_bd, text="Spacing (Å)").grid(row=4, column=0,
                                                          sticky="w")
        ttk.Spinbox(self.frame_bd, from_=0.0, to=120.0, increment=0.5,
                    width=6, textvariable=self.var_bd_spacing).grid(
                        row=4, column=1, sticky="w")
        ttk.Label(self.frame_bd, text="Arms (cross)").grid(row=5, column=0,
                                                           sticky="w")
        ttk.Spinbox(self.frame_bd, from_=2, to=8, increment=1, width=6,
                    textvariable=self.var_bd_arms).grid(row=5, column=1,
                                                        sticky="w")
        ttk.Label(self.frame_bd, text="Z angle (°)").grid(row=6, column=0,
                                                           sticky="w")
        ttk.Spinbox(self.frame_bd, from_=5.0, to=84.0, increment=5.0,
                    width=6, textvariable=self.var_bd_zig_angle).grid(
                        row=6, column=1, sticky="w")
        ttk.Label(self.frame_bd, text="Beads per leg").grid(row=7, column=0,
                                                            sticky="w")
        ttk.Spinbox(self.frame_bd, from_=1, to=8, increment=1, width=6,
                    textvariable=self.var_bd_zig_leg).grid(row=7, column=1,
                                                           sticky="w")
        ttk.Label(self.frame_bd, foreground=MUTED, wraplength=250,
                  justify="left", font=("TkDefaultFont", 8),
                  text="Spacing 0 takes the default (2.4 x the bead). "
                       "Under 2 x the bead the spheres intersect and "
                       "there is no neck. A chain or a cross is a tree, "
                       "so it carries the fullerene's twelve pentagons "
                       "however long it is; a ring closes and is a "
                       "torus, budget zero. A Z path may corner sharply here, "
                       "unlike a swept tube: this is a field, so a corner "
                       "costs no strain -- what limits it is the beads "
                       "either side of a corner meeting.").grid(row=8, column=0,
                                                   columnspan=2,
                                                   sticky="w", pady=(4, 0))

        # --- supernetwork
        self.frame_sn = ttk.LabelFrame(parent, text="Supernetwork of tubes",
                                       padding=8)
        self.frame_sn.columnconfigure(0, weight=1)
        ttk.Label(self.frame_sn, text="Net").grid(row=0, column=0, sticky="w")
        ttk.Combobox(self.frame_sn, textvariable=self.var_sn_graph,
                     values=list(SUPERLATTICES) + list(SUPERCAGES),
                     state="readonly",
                     width=18).grid(row=0, column=1, sticky="ew")
        self._param(self.frame_sn, "Cell length (Å)", self.var_sn_scale,
                    20.0, 120.0, 1, resolution=1.0,
                    command=self._update_sn_hint)
        self._param(self.frame_sn, "Tube radius (Å)", self.var_sn_radius,
                    2.0, 15.0, 3, resolution=0.5,
                    command=self._update_sn_hint)
        self._param(self.frame_sn, "Node blend (Å)", self.var_sn_blend,
                    1.0, 12.0, 5, resolution=0.5,
                    command=self._update_sn_hint)
        self.lbl_sn = ttk.Label(self.frame_sn, text="", foreground=MUTED,
                                wraplength=260, justify="left")
        self.lbl_sn.grid(row=7, column=0, columnspan=2, sticky="w")
        # Remesh coarse, then fill each triangle with an exact lattice
        # patch: 18 % non-hexagonal rings on super-graphene become 6 %,
        # all of them on the right side of the curvature. The tube must
        # hold five coarse edges round it, so radius > ~2 x this.
        self._param(self.frame_sn, "Goldberg refinement",
                    self.var_sn_goldberg, 1, 3, 8, integer=True,
                    hard_lo=1, hard_hi=4, command=self._update_sn_hint)
        self.var_sn_graph.trace_add("write", lambda *_: self._update_sn_hint())

        self._build_nanoparticle_panel(parent)

        self.frame_network = ttk.LabelFrame(parent, text="Nanotube network",
                                            padding=8)
        self.frame_network.columnconfigure(0, weight=1)
        ttk.Label(self.frame_network, text="Net").grid(row=0, column=0, sticky="w")
        ttk.Combobox(self.frame_network, textvariable=self.var_net_kind,
                     values=NETWORK_KINDS, state="readonly", width=10).grid(
            row=0, column=1, sticky="e", pady=(0, 6))
        self.var_net_kind.trace_add("write", lambda *_: self._update_network_hint())
        self._param(self.frame_network, "Cell length (Å)", self.var_net_cell,
                    28.0, 90.0, 1, resolution=1.0, hard_lo=20.0, hard_hi=160.0,
                    command=self._update_network_hint)
        self._param(self.frame_network, "Tube radius (Å)", self.var_net_radius,
                    3.0, 12.0, 3, resolution=0.25, hard_lo=2.0, hard_hi=25.0,
                    command=self._update_network_hint)
        self._param(self.frame_network, "Node blend (Å)", self.var_net_blend,
                    2.0, 10.0, 5, resolution=0.5, hard_lo=1.0, hard_hi=20.0,
                    command=self._update_network_hint)
        self.lbl_network = ttk.Label(self.frame_network, text="",
                                     foreground=MUTED,
                                     font=("TkDefaultFont", 8), wraplength=230,
                                     justify="left")
        self.lbl_network.grid(row=7, column=0, columnspan=2, sticky="w",
                              pady=(4, 0))

        # --- fullerene cage / nano-onion
        self.frame_cage = ttk.LabelFrame(parent, text="Cage", padding=8)
        self.frame_cage.columnconfigure(0, weight=1)
        ttk.Label(self.frame_cage, text="Family").grid(row=0, column=0, sticky="w")
        ttk.Combobox(self.frame_cage, textvariable=self.var_cage_family,
                     values=CAGE_FAMILIES, state="readonly", width=7).grid(
            row=0, column=1, sticky="e", pady=(0, 6))
        self.var_cage_family.trace_add("write", lambda *_: self._update_cage_hint())
        self._param(self.frame_cage, "Frequency (size)", self.var_cage_freq,
                    1, 6, 1, integer=True, hard_hi=20,
                    command=self._update_cage_hint)
        self.frame_onion = ttk.Frame(self.frame_cage)
        self.frame_onion.grid(row=3, column=0, columnspan=2, sticky="ew")
        self.frame_onion.columnconfigure(0, weight=1)
        self._param(self.frame_onion, "Shells", self.var_onion_shells, 1, 5, 0,
                    integer=True, hard_hi=12, command=self._update_cage_hint)
        self.lbl_cage = ttk.Label(self.frame_cage, text="", foreground=MUTED,
                                  font=("TkDefaultFont", 8), wraplength=230,
                                  justify="left")
        self.lbl_cage.grid(row=5, column=0, columnspan=2, sticky="w")

        # --- multi-wall
        self.frame_mw = ttk.LabelFrame(parent, text="Multi-wall", padding=8)
        self.frame_mw.columnconfigure(0, weight=1)
        self._param(self.frame_mw, "Shells", self.var_mw_shells, 1, 6, 0,
                    integer=True, hard_hi=20)
        self._param(self.frame_mw, "Inner freq", self.var_mw_inner, 1, 6, 2,
                    integer=True, hard_hi=20)
        self._param(self.frame_mw, "Freq step", self.var_mw_step, 1, 4, 4,
                    integer=True, hard_hi=10)
        ttk.Label(self.frame_mw,
                  text="Walls land ~3.9 Å apart at step 2: the lattice quantises "
                       "radius in ~1.96 Å steps, so it cannot hit graphite's "
                       "3.4 Å exactly. A nano-onion can.",
                  foreground=MUTED, font=("TkDefaultFont", 8), wraplength=230,
                  justify="left").grid(row=6, column=0, columnspan=2, sticky="w")

        # --- bundle
        self.frame_bundle = ttk.LabelFrame(parent, text="Bundle", padding=8)
        self.frame_bundle.columnconfigure(0, weight=1)
        self._param(self.frame_bundle, "Hex shells", self.var_bundle_shells,
                    0, 3, 0, integer=True, hard_hi=8)
        self._param(self.frame_bundle, "Wall gap (Å)", self.var_bundle_gap,
                    2.8, 6.0, 2, resolution=0.1, hard_lo=1.0, hard_hi=20.0)
        ttk.Label(self.frame_bundle,
                  text="0 / 1 / 2 / 3 shells give 1 / 7 / 19 / 37 tubes on a "
                       "triangular lattice at the van der Waals gap.",
                  foreground=MUTED, font=("TkDefaultFont", 8), wraplength=230,
                  justify="left").grid(row=4, column=0, columnspan=2, sticky="w")

        # --- surface finish
        self.frame_surface = ttk.LabelFrame(parent, text="Surface finish", padding=8)
        self.frame_surface.columnconfigure(0, weight=1)
        self._param(self.frame_surface, "Smoothing (anneal)", self.var_anneal,
                    0, 200, 0, integer=True, hard_hi=2000,
                    command=self._update_surface_hint)
        self._param(self.frame_surface, "Roughness (Å)", self.var_roughness,
                    0.0, 0.6, 2, resolution=0.01, hard_hi=2.0,
                    command=self._update_surface_hint)
        ttk.Checkbutton(
            self.frame_surface,
            text="Put the 5s and 7s where the curvature wants them",
            variable=self.var_place, command=self._update_surface_hint,
        ).grid(row=3, column=0, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Checkbutton(
            self.frame_surface,
            text="Hold the wall on its own surface",
            variable=self.var_anchor, command=self._update_surface_hint,
        ).grid(row=4, column=0, columnspan=2, sticky="w")
        self.lbl_surface = ttk.Label(self.frame_surface, text="", foreground=MUTED,
                                     font=("TkDefaultFont", 8), wraplength=230,
                                     justify="left")
        self.lbl_surface.grid(row=5, column=0, columnspan=2, sticky="w")

        # --- chemistry
        self.frame_chem = ttk.LabelFrame(parent, text="Chemistry", padding=8)
        self.frame_chem.columnconfigure(0, weight=1)
        ttk.Label(self.frame_chem, text="Dopant").grid(row=0, column=0, sticky="w")
        ttk.Combobox(self.frame_chem, textvariable=self.var_dopant, values=DOPANTS,
                     state="readonly", width=7).grid(row=0, column=1, sticky="e",
                                                     pady=(0, 4))
        self.var_dopant.trace_add("write", lambda *_: self._update_dopant_hint())
        ttk.Label(self.frame_chem, text="Site").grid(row=1, column=0, sticky="w")
        ttk.Combobox(self.frame_chem, textvariable=self.var_dopant_site,
                     values=list(DOPANT_SITES), state="readonly", width=10).grid(
            row=1, column=1, sticky="e", pady=(0, 6))
        self.var_dopant_site.trace_add("write", lambda *_: self._update_dopant_hint())
        self._param(self.frame_chem, "Concentration", self.var_dopant_conc,
                    MIN_DOPING_FRACTION, MAX_DOPING_FRACTION, 2,
                    resolution=0.005, hard_hi=0.5,
                    command=self._update_dopant_hint)
        # The dopant table's own words, not a paraphrase: what an element
        # does and how much of it is real are exactly what a user picking
        # from a fifteen-item dropdown cannot be expected to know.
        ttk.Label(self.frame_chem, text="Co-dope").grid(row=4, column=0,
                                                        sticky="w")
        ttk.Entry(self.frame_chem, textvariable=self.var_codope,
                  width=12, justify="right").grid(row=4, column=1, sticky="e")
        self.var_codope.trace_add("write", lambda *_: self._update_dopant_hint())
        ttk.Label(self.frame_chem, text="Affinity").grid(row=5, column=0,
                                                        sticky="w")
        ttk.Combobox(self.frame_chem, textvariable=self.var_codope_affinity,
                     values=list(AFFINITIES), state="readonly", width=9).grid(
            row=5, column=1, sticky="e", pady=(0, 6))
        self.var_codope_affinity.trace_add(
            "write", lambda *_: self._update_dopant_hint())
        # The dopant table's own words, not a paraphrase: what an element
        # does and how much of it is real are exactly what a user picking
        # from a fifteen-item dropdown cannot be expected to know.
        self.lbl_dopant = ttk.Label(self.frame_chem, text="", foreground=MUTED,
                                    font=("TkDefaultFont", 8), wraplength=230,
                                    justify="left")
        self.lbl_dopant.grid(row=6, column=0, columnspan=2, sticky="w", pady=(4, 0))

        # --- surface functionalisation, shown for every family
        self.frame_graft = ttk.LabelFrame(parent, text="Surface groups",
                                          padding=8)
        self.frame_graft.columnconfigure(0, weight=1)
        ttk.Label(self.frame_graft, text="Group").grid(row=0, column=0,
                                                       sticky="w")
        ttk.Combobox(self.frame_graft, textvariable=self.var_graft,
                     values=["none", *sorted(GROUPS)], state="readonly",
                     width=10).grid(row=0, column=1, sticky="e", pady=(0, 4))
        self.var_graft.trace_add("write", lambda *_: self._update_graft_hint())
        ttk.Label(self.frame_graft, text="Sites").grid(row=1, column=0,
                                                       sticky="w")
        ttk.Combobox(self.frame_graft, textvariable=self.var_graft_where,
                     values=["all", "edge", "defect", "ring:5", "ring:7"],
                     state="readonly", width=10).grid(row=1, column=1,
                                                      sticky="e", pady=(0, 4))
        self.var_graft_where.trace_add("write",
                                       lambda *_: self._update_graft_hint())
        ttk.Label(self.frame_graft, text="Face").grid(row=2, column=0,
                                                      sticky="w")
        ttk.Combobox(self.frame_graft, textvariable=self.var_graft_face,
                     values=["outer", "inner", "both"], state="readonly",
                     width=10).grid(row=2, column=1, sticky="e", pady=(0, 6))
        self.var_graft_face.trace_add("write",
                                      lambda *_: self._update_graft_hint())
        self._param(self.frame_graft, "Coverage", self.var_graft_coverage,
                    0.01, 1.0, 2, resolution=0.01,
                    command=self._update_graft_hint)
        # Free text rather than a dropdown: the swap is a mapping, and
        # which elements are offered depends on the group chosen -- an
        # -OH reaches S/Se/Te, an -NH2 reaches P/As/B. The hint below
        # lists what the current group actually accepts.
        ttk.Label(self.frame_graft, text="Swap").grid(row=5, column=0,
                                                      sticky="w")
        ttk.Entry(self.frame_graft, textvariable=self.var_graft_swap,
                  width=12).grid(row=5, column=1, sticky="e", pady=(4, 0))
        self.var_graft_swap.trace_add("write",
                                      lambda *_: self._update_graft_hint())
        self.lbl_graft = ttk.Label(self.frame_graft, text="", foreground=MUTED,
                                   font=("TkDefaultFont", 8), wraplength=230,
                                   justify="left")
        self.lbl_graft.grid(row=6, column=0, columnspan=2, sticky="w",
                            pady=(4, 0))

        # --- dichalcogenide: material and phase, shared by all TMD modes
        self.frame_tmd = ttk.LabelFrame(parent, text="Dichalcogenide", padding=8)
        self.frame_tmd.columnconfigure(0, weight=1)
        # Metal and chalcogen rather than one formula list: that is how the
        # choice is actually made, and it keeps a 27-entry dropdown from
        # being the only way to find WSe2. The chalcogen list is narrowed
        # to what the chosen metal actually forms a layered MX2 with, so
        # an impossible pair cannot be selected at all.
        ttk.Label(self.frame_tmd, text="Metal").grid(row=0, column=0, sticky="w")
        self.cmb_tmd_metal = ttk.Combobox(
            self.frame_tmd, textvariable=self.var_tmd_metal,
            values=list(available_metals()), state="readonly", width=8)
        self.cmb_tmd_metal.grid(row=0, column=1, sticky="e", pady=(0, 4))
        ttk.Label(self.frame_tmd, text="Chalcogen").grid(row=1, column=0,
                                                         sticky="w")
        self.cmb_tmd_chalcogen = ttk.Combobox(
            self.frame_tmd, textvariable=self.var_tmd_chalcogen,
            values=list(chalcogens_for("Mo")), state="readonly", width=8)
        self.cmb_tmd_chalcogen.grid(row=1, column=1, sticky="e", pady=(0, 4))
        self.var_tmd_metal.trace_add("write", lambda *_: self._on_metal_change())
        self.var_tmd_chalcogen.trace_add(
            "write", lambda *_: self._sync_material_from_elements())
        self.var_tmd_material.trace_add(
            "write", lambda *_: self._sync_elements_from_material())
        ttk.Label(self.frame_tmd, text="Phase").grid(row=2, column=0, sticky="w")
        ttk.Combobox(self.frame_tmd, textvariable=self.var_tmd_phase,
                     values=TMD_PHASES, state="readonly", width=8).grid(
            row=2, column=1, sticky="e", pady=(0, 4))
        self.var_tmd_phase.trace_add("write", lambda *_: self._update_tmd_hint())
        self.lbl_tmd = ttk.Label(self.frame_tmd, text="", foreground=MUTED,
                                 font=("TkDefaultFont", 8), wraplength=230,
                                 justify="left")
        self.lbl_tmd.grid(row=3, column=0, columnspan=2, sticky="w", pady=(2, 0))

        # --- dichalcogenide chemistry: the MX2 counterpart of doping
        self.frame_tmd_chem = ttk.LabelFrame(parent, text="MX2 chemistry",
                                             padding=8)
        self.frame_tmd_chem.columnconfigure(0, weight=1)
        ttk.Label(self.frame_tmd_chem, text="Edit").grid(row=0, column=0,
                                                         sticky="w")
        ttk.Combobox(self.frame_tmd_chem, textvariable=self.var_tmd_edit,
                     values=["none", *TMD_EDITS], state="readonly",
                     width=10).grid(row=0, column=1, sticky="e", pady=(0, 4))
        self.var_tmd_edit.trace_add("write", lambda *_: self._on_tmd_edit_change())
        ttk.Label(self.frame_tmd_chem, text="Element").grid(row=1, column=0,
                                                            sticky="w")
        self.cmb_tmd_edit_element = ttk.Combobox(
            self.frame_tmd_chem, textvariable=self.var_tmd_edit_element,
            values=list(available_chalcogens()), state="readonly", width=10)
        self.cmb_tmd_edit_element.grid(row=1, column=1, sticky="e", pady=(0, 4))
        self.var_tmd_edit_element.trace_add(
            "write", lambda *_: self._update_tmd_edit_hint())
        self._param(self.frame_tmd_chem, "Amount", self.var_tmd_edit_amount,
                    0.0, 1.0, 2, resolution=0.05, hard_hi=200.0,
                    command=self._update_tmd_edit_hint)
        self.lbl_tmd_chem = ttk.Label(self.frame_tmd_chem, text="",
                                      foreground=MUTED,
                                      font=("TkDefaultFont", 8), wraplength=230,
                                      justify="left")
        self.lbl_tmd_chem.grid(row=4, column=0, columnspan=2, sticky="w",
                               pady=(4, 0))

        # --- layers / bulk
        self.frame_tmd_layers = ttk.LabelFrame(parent, text="Layers", padding=8)
        self.frame_tmd_layers.columnconfigure(0, weight=1)
        self._param(self.frame_tmd_layers, "Layers", self.var_tmd_layers,
                    1, 8, 0, integer=True, hard_hi=60)
        ttk.Label(self.frame_tmd_layers, text="Stacking").grid(row=2, column=0,
                                                               sticky="w")
        ttk.Combobox(self.frame_tmd_layers, textvariable=self.var_tmd_stacking,
                     values=TMD_STACKINGS, state="readonly", width=8).grid(
            row=2, column=1, sticky="e", pady=(0, 4))
        self._param(self.frame_tmd_layers, "Supercell nx", self.var_tmd_nx,
                    1, 8, 3, integer=True, hard_hi=40)
        self._param(self.frame_tmd_layers, "Supercell ny", self.var_tmd_ny,
                    1, 8, 5, integer=True, hard_hi=40)
        ttk.Label(self.frame_tmd_layers,
                  text="2H alternates a 180° rotation (bulk MoS2); 3R shifts "
                       "each layer without rotating; AA is eclipsed. Both 2H "
                       "and 3R put the metal over the chalcogen below — they "
                       "differ at the third layer.",
                  foreground=MUTED, font=("TkDefaultFont", 8), wraplength=230,
                  justify="left").grid(row=7, column=0, columnspan=2, sticky="w")

        # --- ribbon
        self.frame_tmd_ribbon = ttk.LabelFrame(parent, text="Ribbon", padding=8)
        self.frame_tmd_ribbon.columnconfigure(0, weight=1)
        self._param(self.frame_tmd_ribbon, "Width (rows)", self.var_tmd_width,
                    2, 20, 0, integer=True, hard_hi=200)
        self._param(self.frame_tmd_ribbon, "Length (cells)", self.var_tmd_length,
                    1, 10, 2, integer=True, hard_hi=100)
        ttk.Label(self.frame_tmd_ribbon, text="Edge").grid(row=4, column=0,
                                                           sticky="w")
        ttk.Combobox(self.frame_tmd_ribbon, textvariable=self.var_tmd_edge,
                     values=TMD_EDGES, state="readonly", width=9).grid(
            row=4, column=1, sticky="e", pady=(0, 4))
        ttk.Label(self.frame_tmd_ribbon, text="Termination").grid(row=5, column=0,
                                                                  sticky="w")
        ttk.Combobox(self.frame_tmd_ribbon, textvariable=self.var_tmd_termination,
                     values=TMD_TERMINATIONS, state="readonly", width=9).grid(
            row=5, column=1, sticky="e", pady=(0, 4))
        ttk.Label(self.frame_tmd_ribbon,
                  text="MX2's two zigzag edges are chemically different: the "
                       "metal-terminated one is metallic and magnetic and "
                       "shapes CVD-grown triangles. Terminating both alike "
                       "leaves the ribbon deliberately off-stoichiometry.",
                  foreground=MUTED, font=("TkDefaultFont", 8), wraplength=230,
                  justify="left").grid(row=6, column=0, columnspan=2, sticky="w")

        # --- nanotube
        self.frame_tmd_tube = ttk.LabelFrame(parent, text="Nanotube", padding=8)
        self.frame_tmd_tube.columnconfigure(0, weight=1)
        self._param(self.frame_tmd_tube, "Chiral n", self.var_tmd_n,
                    10, 80, 0, integer=True, hard_hi=400,
                    command=self._update_tmd_hint)
        self._param(self.frame_tmd_tube, "Chiral m", self.var_tmd_m,
                    0, 80, 2, integer=True, hard_hi=400,
                    command=self._update_tmd_hint)
        self._param(self.frame_tmd_tube, "Length (cells)", self.var_tmd_length,
                    1, 10, 4, integer=True, hard_hi=100)
        self.lbl_tmd_tube = ttk.Label(self.frame_tmd_tube, text="",
                                      foreground=MUTED,
                                      font=("TkDefaultFont", 8), wraplength=230,
                                      justify="left")
        self.lbl_tmd_tube.grid(row=6, column=0, columnspan=2, sticky="w")

        # --- coil (a swept nanotube, so it reuses the chiral indices above)
        self.frame_tmd_coil = ttk.LabelFrame(parent, text="Coil", padding=8)
        self.frame_tmd_coil.columnconfigure(0, weight=1)
        self._param(self.frame_tmd_coil, "Coil radius (Å)",
                    self.var_tmd_coil_radius, 60.0, 1200.0, 0,
                    resolution=5.0, hard_hi=20000.0,
                    command=self._update_tmd_hint)
        self._param(self.frame_tmd_coil, "Pitch (Å)", self.var_tmd_coil_pitch,
                    20.0, 400.0, 2, resolution=5.0, hard_hi=5000.0,
                    command=self._update_tmd_hint)
        self._param(self.frame_tmd_coil, "Turns", self.var_tmd_coil_turns,
                    0.1, 3.0, 4, resolution=0.05, hard_hi=20.0,
                    command=self._update_tmd_hint)
        ttk.Label(self.frame_tmd_coil, text="Handedness").grid(
            row=6, column=0, sticky="w")
        ttk.Combobox(self.frame_tmd_coil, textvariable=self.var_tmd_coil_hand,
                     values=["right", "left"], state="readonly",
                     width=12).grid(row=6, column=1, sticky="ew")
        self.lbl_tmd_coil = ttk.Label(self.frame_tmd_coil, text="",
                                      foreground=MUTED,
                                      font=("TkDefaultFont", 8), wraplength=230,
                                      justify="left")
        self.lbl_tmd_coil.grid(row=7, column=0, columnspan=2, sticky="w")

        # --- schwarzite
        self.frame_tmd_sw = ttk.LabelFrame(parent, text="Schwarzite", padding=8)
        self.frame_tmd_sw.columnconfigure(0, weight=1)
        ttk.Label(self.frame_tmd_sw, text="Surface").grid(row=0, column=0,
                                                          sticky="w")
        ttk.Combobox(self.frame_tmd_sw, textvariable=self.var_tmd_sw_kind,
                     values=["primitive", "diamond", "gyroid"],
                     state="readonly", width=10).grid(row=0, column=1,
                                                      sticky="e", pady=(0, 4))
        self._param(self.frame_tmd_sw, "Cell (Å)", self.var_tmd_sw_cell,
                    30.0, 80.0, 1, resolution=1.0, hard_hi=200.0,
                    command=self._update_tmd_hint)
        ttk.Label(self.frame_tmd_sw, text="M/X parity").grid(row=3, column=0,
                                                             sticky="w")
        ttk.Combobox(self.frame_tmd_sw, textvariable=self.var_tmd_sw_parity,
                     values=["none", "flip", "split"], state="readonly",
                     width=10).grid(row=3, column=1, sticky="e", pady=(0, 4))
        self.var_tmd_sw_parity.trace_add(
            "write", lambda *_: (self._update_tmd_hint(),
                                 self._schedule_estimate()))
        self.lbl_tmd_sw = ttk.Label(self.frame_tmd_sw, text="",
                                    foreground=MUTED,
                                    font=("TkDefaultFont", 8), wraplength=230,
                                    justify="left")
        self.lbl_tmd_sw.grid(row=4, column=0, columnspan=2, sticky="w")

        # --- junction
        self.frame_tmd_j = ttk.LabelFrame(parent, text="Junction", padding=8)
        self.frame_tmd_j.columnconfigure(0, weight=1)
        ttk.Label(self.frame_tmd_j, text="Kind").grid(row=0, column=0,
                                                      sticky="w")
        ttk.Combobox(self.frame_tmd_j, textvariable=self.var_tmd_j_kind,
                     values=["L", "T", "Y", "X"], state="readonly",
                     width=6).grid(row=0, column=1, sticky="e", pady=(0, 4))
        self._param(self.frame_tmd_j, "Tube radius (Å)", self.var_tmd_j_radius,
                    8.0, 30.0, 1, resolution=0.5, hard_hi=200.0,
                    command=self._update_tmd_hint)
        self._param(self.frame_tmd_j, "Arm length (Å)", self.var_tmd_j_arm,
                    15.0, 60.0, 3, resolution=1.0, hard_hi=400.0,
                    command=self._update_tmd_hint)
        self._param(self.frame_tmd_j, "Blend (Å)", self.var_tmd_j_blend,
                    1.0, 12.0, 5, resolution=0.5, hard_hi=50.0)
        ttk.Label(self.frame_tmd_j, text="M/X parity").grid(row=7, column=0,
                                                            sticky="w")
        ttk.Combobox(self.frame_tmd_j, textvariable=self.var_tmd_j_parity,
                     values=["none", "flip", "split"], state="readonly",
                     width=8).grid(row=7, column=1, sticky="e", pady=(0, 4))
        self.var_tmd_j_parity.trace_add(
            "write", lambda *_: (self._update_tmd_hint(),
                                 self._schedule_estimate()))
        self.lbl_tmd_j = ttk.Label(self.frame_tmd_j, text="", foreground=MUTED,
                                   font=("TkDefaultFont", 8), wraplength=230,
                                   justify="left")
        self.lbl_tmd_j.grid(row=8, column=0, columnspan=2, sticky="w")

        # --- heterostructures
        from ..hetero import available_layers

        layer_names = list(available_layers())
        self.frame_het = ttk.LabelFrame(parent, text="Layers", padding=8)
        self.frame_het.columnconfigure(0, weight=1)
        ttk.Label(self.frame_het, text="Bottom").grid(row=0, column=0, sticky="w")
        ttk.Combobox(self.frame_het, textvariable=self.var_het_bottom,
                     values=layer_names, state="readonly", width=10).grid(
            row=0, column=1, sticky="e", pady=(0, 4))
        ttk.Label(self.frame_het, text="Top").grid(row=1, column=0, sticky="w")
        ttk.Combobox(self.frame_het, textvariable=self.var_het_top,
                     values=["same", *layer_names], state="readonly",
                     width=10).grid(row=1, column=1, sticky="e", pady=(0, 4))
        ttk.Label(self.frame_het, text="Third layer").grid(row=2, column=0,
                                                           sticky="w")
        ttk.Combobox(self.frame_het, textvariable=self.var_het_third,
                     values=["none", *layer_names], state="readonly",
                     width=10).grid(row=2, column=1, sticky="e", pady=(0, 4))
        self._param(self.frame_het, "Gap (Å)", self.var_het_gap,
                    2.5, 6.0, 3, resolution=0.05, hard_hi=20.0)
        self.lbl_het = ttk.Label(self.frame_het, text="", foreground=MUTED,
                                 font=("TkDefaultFont", 8), wraplength=230,
                                 justify="left")
        self.lbl_het.grid(row=5, column=0, columnspan=2, sticky="w", pady=(2, 0))
        for var in (self.var_het_bottom, self.var_het_top, self.var_het_third):
            var.trace_add("write", lambda *_: (self._update_het_hint(),
                                               self._schedule_estimate()))

        self.frame_twist = ttk.LabelFrame(parent, text="Twist", padding=8)
        self.frame_twist.columnconfigure(0, weight=1)
        self._param(self.frame_twist, "Angle (deg)", self.var_het_angle,
                    0.5, 30.0, 0, resolution=0.01, hard_hi=60.0,
                    command=self._update_het_hint)
        self._param(self.frame_twist, "Max index m", self.var_het_max_index,
                    5, 60, 2, integer=True, hard_hi=200,
                    command=self._update_het_hint)
        self.lbl_twist = ttk.Label(self.frame_twist, text="", foreground=MUTED,
                                   font=("TkDefaultFont", 8), wraplength=230,
                                   justify="left")
        self.lbl_twist.grid(row=4, column=0, columnspan=2, sticky="w")

        self.frame_stack = ttk.LabelFrame(parent, text="Supercell", padding=8)
        self.frame_stack.columnconfigure(0, weight=1)
        self._param(self.frame_stack, "nx", self.var_het_nx, 1, 8, 0,
                    integer=True, hard_hi=40)
        self._param(self.frame_stack, "ny", self.var_het_ny, 1, 8, 2,
                    integer=True, hard_hi=40)

        # --- build / cancel and the cost estimate
        actions = ttk.Frame(parent)
        actions.pack(fill="x", pady=(12, 0))
        self.btn_build = ttk.Button(actions, text="Build structure",
                                    command=self.on_build)
        self.btn_build.pack(fill="x", ipady=4)
        self.btn_cancel = ttk.Button(actions, text="Cancel", state="disabled",
                                     command=self.on_cancel)
        self.btn_cancel.pack(fill="x", pady=(4, 0))
        self.progress = ttk.Progressbar(actions, mode="indeterminate")
        self.progress.pack(fill="x", pady=(6, 0))
        # A bouncing bar says "something is happening" and nothing else,
        # which is exactly the doubt a six-minute coil creates. The clock
        # says how long it has been happening for, and confirms on every
        # tick that the worker process is still alive -- so a build that
        # has genuinely died stops looking like one that is merely slow.
        self.lbl_elapsed = ttk.Label(actions, text="", foreground=MUTED,
                                     font=("TkDefaultFont", 8))
        self.lbl_elapsed.pack(anchor="w")
        self.lbl_estimate = ttk.Label(actions, text="", foreground=MUTED,
                                      font=("TkDefaultFont", 8), wraplength=240,
                                      justify="left")
        self.lbl_estimate.pack(anchor="w", pady=(4, 0))

        # Any parameter change re-costs the build. Debounced, because
        # dragging a slider fires this on every pixel.
        for var in self._params.values():
            var.trace_add("write", lambda *_: self._schedule_estimate())

        self._update_radius_hint()
        self._update_bend_hint()
        self._update_strain_hint()
        self._update_coil_hint()
        self._update_surface_hint()
        self._update_cage_hint()
        self._on_mode_change()

    # ------------------------------------------------------------ visibility
    def _update_open_tube_hint(self) -> None:
        """Diameter, chirality and the true length, from (n, m).

        A tube is an integer number of translational periods, so the
        length that comes out is almost never the length asked for. Saying
        so here is cheaper than letting it surface as a surprise in the
        exported cell.
        """
        n, m = int(self.var_cnt_n.get()), int(self.var_cnt_m.get())
        if m > n:
            self.lbl_open_tube.config(
                text=f"({n},{m}) is the same tube as ({m},{n}); the "
                     "convention is m <= n, so swap them.", foreground=BAD_RED)
            return
        if n < 1:
            self.lbl_open_tube.config(text="n must be at least 1.",
                                      foreground=BAD_RED)
            return

        bond = float(self.var_bond.get())
        q = n * n + n * m + m * m
        diameter = math.sqrt(3.0) * bond * math.sqrt(q) / math.pi
        divisor = math.gcd(2 * m + n, 2 * n + m)
        period = 3.0 * bond * math.sqrt(q) / divisor
        cells = max(1, math.ceil(float(self.var_cnt_length.get()) / period))
        family = ("armchair" if n == m else
                  "zigzag" if m == 0 else "chiral")
        # The classic (n-m) mod 3 rule: metallic when it divides, and for
        # a chiral tube that is the only thing that decides it.
        character = "metallic" if (n - m) % 3 == 0 else "semiconducting"
        self.lbl_open_tube.config(
            text=f"{family}, {character} by the (n−m) mod 3 rule. "
                 f"Diameter {diameter:.2f} Å. {cells} period"
                 f"{'s' if cells != 1 else ''} of {period:.2f} Å "
                 f"= {cells * period:.1f} Å, {cells * 4 * q // divisor} atoms.",
            foreground=MUTED)

    def _update_ribbon_hint(self) -> None:
        """Width in Å, the periodic axis, and what the edge decides.

        The two edges are not two looks of the same thing: at the same
        width in rows an armchair ribbon has twice the atoms of a zigzag
        one and a gap that closes and reopens in a period-three pattern,
        while every zigzag ribbon carries the flat edge band. Saying which
        is which here is cheaper than finding out from a band structure.
        """
        edge = self.var_rib_edge.get()
        width = int(self.var_rib_width.get())
        length = int(self.var_rib_length.get())
        bond = float(self.var_bond.get())
        per_row = 2 if edge == "zigzag" else 4
        atoms = per_row * width * length
        if self.var_rib_passivate.get():
            atoms += per_row * length
        # Measured off real builds rather than guessed from the lattice:
        # a row adds 3/2 bonds across a zigzag ribbon and sqrt(3) across an
        # armchair one, but both series start half a row short of the
        # obvious multiple, and the obvious multiple was over by that much
        # at every width.
        across = (bond * (1.5 * width - 1.0) if edge == "zigzag"
                  else math.sqrt(3.0) * bond * (width - 0.5))
        along = (math.sqrt(3.0) * bond if edge == "zigzag"
                 else 3.0 * bond) * length
        if edge == "zigzag":
            physics = ("flat edge band at the Fermi level — the magnetism "
                       "people build these for")
        else:
            # Delta(3p+1) > Delta(3p) > Delta(3p+2): the width counts dimer
            # lines here, which is what ASE's own convention means by it
            # (an armchair cell holds 4 atoms per line).
            gaps = {1: "widest gap", 0: "middling gap", 2: "narrowest gap"}
            physics = (f"{gaps[width % 3]} of the three armchair families "
                       f"(Δ is largest at 3p+1, smallest at 3p+2; this is "
                       f"{width})")
        self.lbl_ribbon.config(
            text=f"{across:.1f} Å across × {along:.1f} Å along, {atoms} atoms. "
                 f"Periodic along z only, so it runs on for ever along its "
                 f"length and ends in two edges across it. {physics}.",
            foreground=MUTED)

    def _on_tube_shape(self) -> None:
        """Switch between the straight tube and the wound one.

        They are different builders, and the difference is visible in the
        result: a straight tube is periodic along its axis and exact, a
        wound one is a finite object whose lattice has been bent. Picking
        the shape therefore moves the mode dropdown rather than leaving it
        saying "nanotube (open)" while something else is built.
        """
        if self._applying_values:
            return
        wanted = ("nanocoil" if self.var_cnt_shape.get() == "helix"
                  else "nanotube (open)")
        if self.var_mode_kind.get() != wanted:
            self.var_mode_kind.set(wanted)

    def _update_nanocoil_hint(self) -> None:
        """What this (n, m) tube needs before its wall survives winding.

        This route bends a finished hexagonal lattice, so the wall can
        only stretch -- nothing here relieves curvature the way a meshed
        coil does with 5-7 pairs. Two separate things break it, and the
        second is the one nobody expects: turns colliding does not depend
        on the coil radius at all.
        """
        from ..builders.nanocoil import TURN_CLEARANCE, _clean_coil_radius

        n, m = int(self.var_cnt_n.get()), int(self.var_cnt_m.get())
        if m > n or n < 1:
            self.lbl_open_tube.config(
                text="Need n ≥ 1 and 0 ≤ m ≤ n.", foreground=BAD_RED)
            return
        bond = float(self.var_bond.get())
        radius = math.sqrt(3.0) * bond * math.sqrt(n * n + n * m + m * m) / (2 * math.pi)
        coil_radius = float(self.var_coil_radius.get())
        pitch = float(self.var_coil_pitch.get())
        clearance = 2.0 * radius + TURN_CLEARANCE
        strain = radius * coil_radius / (coil_radius ** 2 + (pitch / (2 * math.pi)) ** 2)
        clean_from = _clean_coil_radius(radius, pitch)

        if pitch < clearance:
            self.lbl_open_tube.config(
                text=f"Pitch {pitch:.1f} Å is less than this tube's "
                     f"{2 * radius:.1f} Å width plus a graphite gap, so the "
                     f"turns would pass through each other whatever the coil "
                     f"radius. Raise the pitch above {clearance:.1f} Å.",
                foreground=BAD_RED)
            return
        atoms = self._scaled_estimate()
        if strain <= 0.08:
            self.lbl_open_tube.config(
                text=f"wall strain {strain:.1%} — graphitic. Tube ⌀"
                     f"{2 * radius:.1f} Å on a {coil_radius:.0f} Å coil, "
                     f"{atoms}. Every ring a hexagon: this winds the real "
                     f"(n,m) lattice instead of meshing a surface.",
                foreground=OK_GREEN)
        elif strain <= 0.15:
            self.lbl_open_tube.config(
                text=f"wall strain {strain:.1%} — intact but visibly "
                     f"stretched. Clean from about {clean_from:.0f} Å of coil "
                     f"radius at this pitch. {atoms}.",
                foreground=WARN_AMBER)
        else:
            self.lbl_open_tube.config(
                text=f"wall strain {strain:.1%} — this tears rather than "
                     f"winds, and the builder will refuse it. A "
                     f"{2 * radius:.1f} Å tube needs about {clean_from:.0f} Å "
                     f"of coil radius at this pitch; small coils cannot be "
                     f"graphitic, which is why real ones are hundreds of Å "
                     f"across.",
                foreground=BAD_RED)

    def _scaled_estimate(self) -> str:
        """The atom count for the current controls, as a phrase."""
        try:
            return f"{estimate_atoms(self.current_job())} atoms"
        except (tk.TclError, ValueError, KeyError):
            return "size unknown"

    def _on_mode_written(self) -> None:
        """React to `mode_kind` changing, whoever changed it.

        A preset writes the same variable a user does, so the reset is
        gated on who is writing rather than on the write itself -- and on
        the value actually differing, since Tk fires a trace on every set
        including one that changes nothing.
        """
        mode = self.var_mode_kind.get()
        if not self._applying_values and mode != self._chemistry_mode:
            self._reset_chemistry(mode)
        self._on_mode_change()

    def _reset_chemistry(self, mode: str) -> None:
        """Put the dopant, edit and grafting controls back to neutral."""
        changed = [key for key, value in NEUTRAL_CHEMISTRY.items()
                   if (var := self._params.get(key)) is not None
                   and var.get() != value]
        for key in changed:
            self._params[key].set(NEUTRAL_CHEMISTRY[key])
        self._chemistry_mode = mode
        if changed:
            self._set_status(
                f"Chemistry reset for “{mode}”: "
                + ", ".join(sorted(changed)) + " back to default."
            )

    def _on_mode_change(self) -> None:
        """Show only the panels that apply to the selected structure type."""
        mode = self.var_mode_kind.get()
        # Undo what the nanocoil branch hides, before any branch runs:
        # leaving a row hidden after leaving that mode is the same fault
        # as showing a dead one, in the other direction.
        if mode != "nanocoil":
            for widget in (*self._coil_taper, *self._cnt_length):
                widget.grid()
            self.frame_coil_hand.grid()
        for frame in (self.frame_tube, self.frame_open_tube,
                      self.frame_ribbon,
                      self.frame_centreline, self.frame_defects,
                      self.frame_coil, self.frame_junction, self.frame_schwarzite,
                      self.frame_knee, self.frame_gb, self.frame_fr,
                      self.frame_gd,
                      self.frame_knee_toroid, self.frame_knee_coil,
                      self.frame_haeckelite,
                      self.frame_cage, self.frame_mw, self.frame_bundle,
                      self.frame_network,
                      self.frame_ht, self.frame_sn, self.frame_hp,
                      self.frame_tor, self.frame_tp, self.frame_nc,
                      self.frame_tmd, self.frame_tmd_layers,
                      self.frame_tmd_ribbon, self.frame_tmd_tube,
                      self.frame_tmd_coil, self.frame_tmd_sw,
                      self.frame_het, self.frame_twist, self.frame_stack,
                      self.frame_tmd_j, self.frame_tmd_chem,
                      self.frame_np,
                      self.frame_surface, self.frame_chem, self.frame_graft):
            frame.pack_forget()

        if mode in NANOPARTICLE_MODES:
            # None of the carbon panels apply to the core -- it is not
            # carbon. The chemistry and graft panels DO, because they act
            # on the graphitic shell, and the hint under them says so;
            # the surface panel does not, its annealing and roughness
            # being arguments the coating sets itself from the
            # measurements in `coat.py`.
            self.frame_np.pack(fill="x")
            self._update_np_centres()
            self._update_np_hint()
            self.frame_chem.pack(fill="x", pady=(8, 0))
            self.frame_graft.pack(fill="x", pady=(8, 0))
            self._update_dopant_hint()
            self._update_graft_hint()
            self._schedule_estimate()
            return

        if mode in ("twisted bilayer", "vdW stack"):
            # A stack is neither carbon nor dichalcogenide: none of the
            # sp2 controls (annealing, roughness, doping) nor the TMD
            # phase apply, so only the layer panels show.
            self.frame_het.pack(fill="x")
            if mode == "twisted bilayer":
                self.frame_twist.pack(fill="x", pady=(8, 0))
            else:
                self.frame_stack.pack(fill="x", pady=(8, 0))
            self._update_het_hint()
            self.frame_graft.pack(fill="x", pady=(8, 0))
            self._update_graft_hint()
            self._schedule_estimate()
            return

        if mode.startswith("TMD"):
            # Every dichalcogenide needs the material and phase; the rest
            # depends on which structure. None of the carbon panels apply:
            # annealing, roughness and doping are all sp2-specific.
            self.frame_tmd.pack(fill="x")
            if mode in ("TMD layers", "TMD bulk"):
                self.frame_tmd_layers.pack(fill="x", pady=(8, 0))
            elif mode == "TMD ribbon":
                self.frame_tmd_ribbon.pack(fill="x", pady=(8, 0))
            elif mode == "TMD nanotube":
                self.frame_tmd_tube.pack(fill="x", pady=(8, 0))
            elif mode == "TMD schwarzite":
                self.frame_tmd_sw.pack(fill="x", pady=(8, 0))
            elif mode == "TMD junction":
                self.frame_tmd_j.pack(fill="x", pady=(8, 0))
            elif mode == "TMD coil":
                # The coil is a swept nanotube, so it needs the chiral
                # indices as well as the helix panel.
                self.frame_tmd_tube.pack(fill="x", pady=(8, 0))
                self.frame_tmd_coil.pack(fill="x", pady=(8, 0))
            self.frame_tmd_chem.pack(fill="x", pady=(8, 0))
            self._update_tmd_hint()
            self._update_tmd_edit_hint()
            self.frame_graft.pack(fill="x", pady=(8, 0))
            self._update_graft_hint()
            self._schedule_estimate()
            return

        if mode in ("schwarzite (knees)", "junction (knees)",
                    "supernetwork (knees)"):
            self.frame_knee.pack(fill="x")
            # Each kind carries its own shape, so switching into the mode
            # has to fetch it -- the box may still hold the last mode's.
            self._knee_kind_changed()
            # There is nothing to anneal: the census is exact before any
            # relaxation and a flip could only leave it.
            self.var_anneal.set(0)
        elif mode == "superstructure (geodesic)":
            self.frame_gd.pack(fill="x")
            self._update_gd_hint()
            self.var_anneal.set(0)
        elif mode == "superstructure (frame)":
            self.frame_fr.pack(fill="x")
            self._update_fr_hint()
            self.var_anneal.set(0)
        elif mode == "superstructure (Goldberg)":
            self.frame_gb.pack(fill="x")
            self._update_gb_hint()
            # Exact before any relaxation, like the knee route.
            self.var_anneal.set(0)
        elif mode == "toroid (knees)":
            self.frame_knee_toroid.pack(fill="x")
            self._update_knee_toroid_hint()
            self.var_anneal.set(0)
        elif mode in ("coil (knees)", "coil (knees, periodic)"):
            self.frame_knee_coil.pack(fill="x")
            # The periodic cell has no turn count: it IS one turn, closed
            # on the z-torus. Showing a box the builder cannot be given
            # is worse than showing none.
            for widget in self.row_kc_turns:
                if mode == "coil (knees)":
                    widget.grid()
                else:
                    widget.grid_remove()
            for widget in (self.btn_kc_search, *self.row_kc_measured):
                if mode == "coil (knees, periodic)":
                    widget.grid()
                else:
                    widget.grid_remove()
            self._update_knee_coil_hint()
            self.var_anneal.set(0)
        elif mode == "junction":
            self.frame_junction.pack(fill="x")
            # Same reason as the schwarzite and the network, and measured
            # on all four kinds: the 5-7 pairs spread over the surface are
            # how the net takes up its curvature, and annealing most of
            # them away leaves the survivors to carry all of it -- which
            # buckles the arms. The as-grown wall is the smoother one.
            self.var_anneal.set(0)
        elif mode == "network":
            self.frame_network.pack(fill="x")
            # Same reason as the schwarzite: at a node the 5-7 pairs are
            # how a hexagonal net covers the curvature, so annealing them
            # away only makes the remaining bonds stretch.
            self.var_anneal.set(0)
            self._update_network_hint()
        elif mode == "haeckelite":
            self.frame_haeckelite.pack(fill="x")
            self._update_haeckelite_hint()
        elif mode == "haeckelite tube":
            self.frame_ht.pack(fill="x")
            self._update_ht_hint()
        elif mode == "toroid":
            self.frame_tor.pack(fill="x")
            # Same reason as every other curved surface: the 5-7 pairs
            # are how the net covers the curvature.
            self.var_anneal.set(0)
            self._update_tor_hint()
        elif mode == "nanocone":
            self.frame_nc.pack(fill="x")
            self._update_nc_hint()
        elif mode == "toroid (polyhex)":
            self.frame_tp.pack(fill="x")
            self._update_tp_hint()
        elif mode == "heptanene":
            self.frame_hp.pack(fill="x")
        elif mode == "bamboo tube":
            self.frame_bam.pack(fill="x")
        elif mode == "bead chain":
            self.frame_bd.pack(fill="x")
            # A bead is convex, so pentagons belong on it and the
            # remesher's stray heptagons are pure defects -- the same
            # reason the coated particle places its curvature and the
            # junction does not.
            self.var_place.set(True)
            self.var_anneal.set(0)
        elif mode == "supernetwork":
            self.frame_sn.pack(fill="x")
            # Same reason as the network and the schwarzite: at a vertex
            # the 5-7 pairs are how a hexagonal net covers the curvature,
            # so annealing them away only stretches the bonds that are
            # left.
            self.var_anneal.set(0)
            self._update_sn_hint()
        elif mode == "schwarzite":
            self.frame_schwarzite.pack(fill="x")
            # Annealing is counterproductive on a minimal surface (it
            # stretches the bonds the 5-7 pairs were relieving), so
            # entering this mode turns the shared slider off rather than
            # letting its 80-sweep default quietly degrade the cell.
            self.var_anneal.set(0)
        elif mode == "coil (periodic, DFT)":
            # One turn by definition, so the turns slider does not apply:
            # the cell *is* one period. Radius, pitch and tube radius do.
            self.frame_coil.pack(fill="x")
            self._update_coil_hint()
        elif mode == "coil (relaxed)":
            self.frame_coil.pack(fill="x")
            # Same rule as the junction and the schwarzite, and the most
            # visible of the three: annealed, this coil's wall comes out
            # 6.96 Å across for a 4.5 Å tube and the helix springs open,
            # which is what stops it reading as a spiral.
            self.var_anneal.set(0)
            # Without this the label keeps whatever the previous mode
            # computed, so entering the relaxed coil showed the swept
            # tube's strain warning -- a number that does not apply here,
            # under a panel where it looked like it did.
            self._update_coil_hint()
        elif mode in ("fullerene", "nano-onion"):
            self.frame_cage.pack(fill="x")
            if mode == "nano-onion":
                self.frame_onion.grid()
            else:
                self.frame_onion.grid_remove()
            self._update_cage_hint()
        elif mode == "nanotube (open)":
            # Only the indices and the length: no cap, so no subdivision
            # frequency, and no centreline, since a periodic tube is
            # straight by definition -- bending it would break the
            # periodicity that makes it usable in a plane-wave code.
            # The defects panel does apply, though: the wall is an sp2
            # sheet like any other, and the edits are made on it and
            # relaxed rather than meshed in.
            self.frame_open_tube.pack(fill="x")
            self.frame_defects.pack(fill="x", pady=(8, 0))
            self._applying_values = True
            self.var_cnt_shape.set("straight")
            self._applying_values = False
            self._cnt_length[0].grid()
            self._cnt_length[1].grid()
            self._cnt_length[2].grid()
            self._update_open_tube_hint()
        elif mode == "nanocoil":
            # The same (n, m) panel, because the tube is the same tube --
            # but its length comes from the helix now, so the length
            # control goes away rather than sitting there ignored.
            self.frame_open_tube.pack(fill="x")
            self.frame_coil.pack(fill="x", pady=(8, 0))
            self.frame_defects.pack(fill="x", pady=(8, 0))
            self._applying_values = True
            self.var_cnt_shape.set("helix")
            self._applying_values = False
            for widget in self._cnt_length:
                widget.grid_remove()
            # Taper and handedness belong to the swept and meshed coils;
            # this builder winds a right-handed cylindrical helix and has
            # no argument for either.
            for widget in self._coil_taper:
                widget.grid_remove()
            self.frame_coil_hand.grid_remove()
            self.frame_coil_tube.grid_remove()
            self._update_nanocoil_hint()
        elif mode == "nanoribbon":
            self.frame_ribbon.pack(fill="x")
            # The ribbon sweeps onto the same centrelines a tube does, so
            # it gets the same panel rather than a second copy of it.
            self.frame_centreline.pack(fill="x", pady=(8, 0))
            self.frame_defects.pack(fill="x", pady=(8, 0))
            self._update_ribbon_hint()
        elif mode == "multi-wall":
            self.frame_tube.pack(fill="x")
            self.frame_mw.pack(fill="x", pady=(8, 0))
        elif mode == "bundle":
            self.frame_tube.pack(fill="x")
            self.frame_bundle.pack(fill="x", pady=(8, 0))
        else:
            self.frame_tube.pack(fill="x")
            self.frame_centreline.pack(fill="x", pady=(8, 0))
            self.frame_defects.pack(fill="x", pady=(8, 0))

        # The cages come from an exact seed polyhedron, so there is no
        # remeshing for flip annealing to clean up; showing the control
        # would imply an effect it cannot have.
        if mode not in ("fullerene", "nano-onion"):
            self.frame_surface.pack(fill="x", pady=(8, 0))
        self.frame_chem.pack(fill="x", pady=(8, 0))
        self.frame_graft.pack(fill="x", pady=(8, 0))
        self._update_dopant_hint()
        self._update_graft_hint()
        self._on_shape_change()
        self._schedule_estimate()

    def _on_shape_change(self) -> None:
        """Show the coil panel where coil dimensions actually apply."""
        if self.var_mode_kind.get() in ("coil (relaxed)",
                                        "coil (periodic, DFT)"):
            self.frame_coil_tube.grid()
            return
        self.frame_coil_tube.grid_remove()
        if (self.var_shape.get() == "helix"
                and self.var_mode_kind.get() == "capped tube"):
            self.frame_coil.pack(fill="x", pady=(8, 0))
        else:
            self.frame_coil.pack_forget()

    # ----------------------------------------------------------------- hints
    def _update_radius_hint(self) -> None:
        radius = fm.radius_for_freq(int(self.var_freq.get()), self.var_bond.get())
        self.lbl_radius.config(
            text=f"→ tube radius ≈ {radius:.2f} Å  (lattice-quantised)"
        )
        # The bend's limit is r_tube * angle / length, so both ends of
        # that ratio change here.
        self._update_bend_hint()

    def _update_bend_hint(self) -> None:
        """How much wall this bend stretches, and where this tube's limit is.

        The limit is not a property of the angle. The bend is imposed as
        an arc whose length is the tube's own axial span, so the outer
        wall stretches by ``r_tube * angle / span``: a 30-ring thin tube
        takes 150° and stays intact, while the default 8-ring one tears
        before 57°. Saying which is cheaper than finding out from a
        refusal.
        """
        from ..builders.capped_cnt import RING_RISE
        from ..builders.centerline import DEFAULT_MAX_STRAIN

        degrees = float(self.var_bend.get())
        radius = fm.radius_for_freq(int(self.var_freq.get()),
                                    float(self.var_bond.get()))
        span = RING_RISE * radius * int(self.var_rings.get())
        limit = math.degrees(DEFAULT_MAX_STRAIN * span / radius)
        if degrees <= 0.0:
            self.lbl_bend.config(
                text=f"straight. This tube bends to about {limit:.0f}° before "
                     f"its wall stretches past {DEFAULT_MAX_STRAIN:.0%}; more "
                     "body rings or a lower frequency raises that.",
                foreground=MUTED)
            return
        strain = radius * math.radians(degrees) / span
        colour = (OK_GREEN if strain <= DEFAULT_MAX_STRAIN
                  else WARN_AMBER if strain <= 0.09 else BAD_RED)
        tail = ("" if strain <= DEFAULT_MAX_STRAIN else
                f" Clean to about {limit:.0f}° on this tube — lengthen it "
                "(more rings) or thin it (lower frequency) to bend further.")
        self.lbl_bend.config(
            text=f"outer wall stretched {strain:.1%} over {span:.0f} Å of "
                 f"tube.{tail}",
            foreground=colour)

    def _update_strain_hint(self) -> None:
        value = float(self.var_max_strain.get())
        if value <= 0.10:
            text, colour = "physical sp2 regime", OK_GREEN
        elif value <= 0.15:
            text, colour = "strained but intact — fine for artwork", WARN_AMBER
        else:
            text, colour = "bonds stretch out of the sp2 range", BAD_RED
        self.lbl_strain.config(text=f"{value:.0%}: {text}", foreground=colour)

    def _on_family_change(self) -> None:
        """Repopulate the structure list when the material family changes."""
        family = self.var_family.get()
        modes = list(FAMILIES.get(family, FAMILIES["carbon"]))
        self.cmb_mode.configure(values=modes)
        if self.var_mode_kind.get() not in modes:
            self.var_mode_kind.set(modes[0])
        else:
            self._on_mode_change()

    # The metal/chalcogen pickers and the formula are two views of one
    # choice, so each has to update the other -- and a naive pair of
    # traces would then feed each other forever. `_syncing_material` is
    # the reentrancy guard: whichever side the user touched wins, and the
    # write it makes to the other side does not bounce back.
    def _on_metal_change(self) -> None:
        """Renarrow the chalcogen list, then rebuild the formula.

        Not every metal forms a layered MX2 with every chalcogen -- Sn
        has no telluride, Nb no tabulated one -- so the second dropdown
        is repopulated rather than left offering a pair that would raise
        at build time. If the current chalcogen is not available for the
        new metal, the lightest one that is takes its place.
        """
        if self._syncing_material:
            return
        options = chalcogens_for(self.var_tmd_metal.get())
        if not options:
            return
        self.cmb_tmd_chalcogen.config(values=list(options))
        if self.var_tmd_chalcogen.get() not in options:
            # Writing this fires the chalcogen trace, which rebuilds the
            # formula -- so there is nothing more to do here.
            self.var_tmd_chalcogen.set(options[0])
            return
        self._sync_material_from_elements()

    def _sync_material_from_elements(self) -> None:
        """Formula follows the two pickers."""
        if self._syncing_material:
            return
        try:
            material = material_for(self.var_tmd_metal.get(),
                                    self.var_tmd_chalcogen.get())
        except KeyError:
            return
        self._syncing_material = True
        try:
            self.var_tmd_material.set(material.formula)
        finally:
            self._syncing_material = False
        self._update_tmd_hint()
        self._schedule_estimate()

    def _sync_elements_from_material(self) -> None:
        """Pickers follow the formula, so a preset naming a compound works.

        Presets set ``tmd_material`` because a preset names a compound,
        not a pair of elements. Without this the two dropdowns would go
        on showing the previous material after loading one.
        """
        if self._syncing_material:
            return
        material = TMD_MATERIALS.get(self.var_tmd_material.get())
        if material is None:
            return
        self._syncing_material = True
        try:
            self.cmb_tmd_chalcogen.config(
                values=list(chalcogens_for(material.metal)))
            self.var_tmd_metal.set(material.metal)
            self.var_tmd_chalcogen.set(material.chalcogen)
        finally:
            self._syncing_material = False
        self._update_tmd_hint()

    def _on_tmd_edit_change(self) -> None:
        """Repoint the element list and the amount at the chosen edit.

        One "Amount" field serves all four edits because it means a
        different thing in each -- a fraction, a count, a face -- and four
        fields of which three are always irrelevant would be worse. What
        makes that workable is the hint below saying which it is right
        now, so the number on screen is never ambiguous.
        """
        edit = self.var_tmd_edit.get()
        if edit == "janus":
            self.cmb_tmd_edit_element.config(values=list(available_chalcogens()))
        elif edit == "alloy":
            # Either sublattice: a chalcogen alloys the chalcogens, a
            # metal the metals, and which one follows from the element.
            self.cmb_tmd_edit_element.config(
                values=list(available_metals()) + list(available_chalcogens()))
        # Defect edits introduce no species, so the element box is left
        # showing whatever it had; the hint says it is unused.
        self._update_tmd_edit_hint()
        self._schedule_estimate()

    def _update_tmd_edit_hint(self) -> None:
        """Say what the Amount field means for the current edit."""
        edit = self.var_tmd_edit.get()
        amount = float(self.var_tmd_edit_amount.get())
        element = self.var_tmd_edit_element.get()
        if edit == "none":
            text = ("Pristine MX2. The edits here are the chemistry a "
                    "dichalcogenide actually undergoes — there is no "
                    "substituting a heteroatom for a carbon in one.")
        elif edit == "janus":
            face = "outward" if amount >= 0 else "inward"
            text = (f"Amount is the face: ≥0 puts {element} on the {face} "
                    "one (the outer wall of a tube, the top of a layer), "
                    "negative on the other. Breaks the mirror symmetry, "
                    "switching on an out-of-plane dipole neither parent has.")
        elif edit == "alloy":
            site = ("chalcogen" if element in available_chalcogens() else "metal")
            text = (f"Amount is the fraction of the {site} sublattice "
                    f"replaced by {element} ({amount:.0%}). The achieved "
                    "fraction is reported, since nine sites cannot be split "
                    "in half.")
        elif edit == "vacancies":
            text = (f"Amount is a count: {int(amount)} chalcogen atoms "
                    "removed. The element box is unused. This is the "
                    "commonest point defect in grown MoS2.")
        else:
            text = (f"Amount is a count: {int(amount)} metal atoms put on "
                    "chalcogen sites, as in sulphur-poor growth. The "
                    "element box is unused.")
        self.lbl_tmd_chem.config(text=text)

    def _update_haeckelite_hint(self) -> None:
        """Say what the pattern will reach, and whether this cell can hold it.

        A catalogue entry needs its block to divide the supercell and
        refuses otherwise, so the hint has to say that *before* the build
        runs -- a refusal after the fact is the worst way to learn a number
        had to be a multiple of four. A generative pattern is a request and
        the census is the honest account, so the hint says that too.
        """
        nx = int(self.var_hk_nx.get())
        ny = int(self.var_hk_ny.get())
        pattern = self.var_hk_pattern.get()
        atoms = 4 * nx * ny
        if pattern in HAECKELITE_CATALOGUE:
            block_m, block_n = HAECKELITE_CATALOGUE[pattern]["block"]
            note = HAECKELITE_CATALOGUE[pattern]["note"]
            if nx % block_m or ny % block_n:
                detail = (f"✗ the {pattern} lattice tiles a {block_m}×"
                          f"{block_n} block, so x must be a multiple of "
                          f"{block_m} and y of {block_n}. This cell would be "
                          "refused: a partial block leaves part of the sheet "
                          "hexagonal, which for this lattice is a different "
                          "material rather than an approximation.")
            else:
                detail = (f"{note}. Every rotation is applied, so the census "
                          "is exact. The cell it relaxes to is this "
                          "program's own number, not a published lattice "
                          "constant — re-relax before quoting it.")
        elif pattern == "none":
            detail = ("returns graphene exactly — the baseline every check "
                      "here is calibrated against.")
        else:
            detail = ("a rotation moves bonds, never atoms, so the count is "
                      "the same whatever the pattern. This is a generative "
                      "rule, and most candidates of a dense one are turned "
                      "down, so read the census rather than the name — "
                      "'dense' reaches about 67% non-hexagonal. For a "
                      "lattice with no hexagons at all, pick 'r57'.")
        self.lbl_haeckelite.configure(
            text=f"{atoms} atoms in a {nx}×{ny} supercell; {detail}")

    def _update_network_hint(self) -> None:
        """Say whether the cell actually leaves a tube between the nodes.

        The failure mode here is not obvious from the numbers: shrink the
        cell and the nodes grow into each other until there is no tube
        left, and what comes out is a sponge rather than a network of
        nanotubes. The builder refuses below the floor, so showing that
        floor -- and the free tube length above it -- is the difference
        between a build that fails after two minutes and one that never
        started.
        """
        from ..builders.network import STRUT_FRACTION, minimum_cell

        kind = self.var_net_kind.get()
        cell = float(self.var_net_cell.get())
        radius = float(self.var_net_radius.get())
        blend = float(self.var_net_blend.get())
        try:
            floor = minimum_cell(kind, radius, blend)
        except ValueError:
            return
        strut = STRUT_FRACTION[kind] * cell
        free = strut - 2.0 * (radius + blend)
        coordination = 6 if kind == "cubic" else 4
        angle = "90°" if kind == "cubic" else "109.47°"

        if cell < floor:
            self.lbl_network.config(
                text=(f"Too small: {strut:.0f} Å struts, and each node eats "
                      f"about {radius + blend:.0f} Å of either end, so no tube "
                      f"is left. Needs at least {floor:.0f} Å."),
                foreground=BAD_RED)
            return
        nodes = 1 if kind == "cubic" else 8
        self.lbl_network.config(
            text=(f"{nodes} node(s) per cell, {coordination}-coordinate at "
                  f"{angle}. Struts {strut:.0f} Å, of which {free:.0f} Å is "
                  f"free tube between the nodes. A periodic cell — the tubes "
                  f"leave one face and return through the opposite one, so "
                  f"this is ready for a DFT code as it stands."),
            foreground=MUTED)

    def _update_nc_hint(self) -> None:
        """Say the angle the disclination forces, before the build.

        The apex angle is not a parameter here -- it follows from the
        pentagon count as ``sin(theta/2) = 1 - N/6`` -- so the useful
        thing to show is which of the five possible cones this is, and
        that only the first is good chemistry.
        """
        from ..builders.nanocone import CLEAN, apex_angle

        pentagons = int(self.var_nc_pent.get())
        radius = float(self.var_nc_radius.get())
        angle = apex_angle(pentagons)
        ring = 6 - pentagons
        names = {5: "pentagon", 4: "square", 3: "triangle"}
        if pentagons != CLEAN and bool(self.var_nc_strict.get()):
            self.lbl_nc.config(
                text=(f"✗ {pentagons}×60° puts a {names.get(ring, '?')} at "
                      f"the apex — sound topology, poor chemistry ("
                      f"{'1.339' if pentagons == 2 else '1.230'} Å bonds, "
                      f"{'90' if pentagons == 2 else '60'}° angles). Nature "
                      f"uses {pentagons} separate pentagons instead. Untick "
                      "the box to build it anyway."))
            return
        note = ("" if pentagons == CLEAN else
                f" A {names.get(ring, '?')} apex is strained — this is the "
                "single-disclination form, not what nature does.")
        self.lbl_nc.config(
            text=(f"Apex angle {angle:.1f}° — quantised, not chosen: "
                  "sin(θ/2) = 1 − N/6, so the only cones are 112.9 / 83.6 / "
                  "60.0 / 38.9 / 19.2°, which are the five Krishnan et al. "
                  f"observed. A cone is developable, so the roll is an "
                  f"isometry and the wall stays all-hexagon around a single "
                  f"{names.get(ring, '?')}. Slant {radius:.0f} Å; the base "
                  f"rim is open, as a nanoribbon's edges are.{note}"))

    def _update_tp_hint(self) -> None:
        """Say the radius and the strain before the build.

        This route has no disclinations to relieve curvature with, so
        the outer wall simply stretches by r/R and no relaxation will
        shorten those bonds. That makes the strain the whole decision,
        and it is worth showing while the slider moves rather than as a
        warning afterwards.
        """
        from ..builders.toroid import POLYHEX_MAX_STRAIN, POLYHEX_TEAR_STRAIN

        n = int(self.var_tp_n.get())
        m = int(self.var_tp_m.get())
        periods = int(self.var_tp_periods.get())
        if m > n or n < 2 or periods < 3:
            self.lbl_tp.config(
                text="✗ needs n ≥ 2, 0 ≤ m ≤ n and at least 3 periods.")
            return
        # a = sqrt(3) * bond; the tube's circumference is a*sqrt(n^2+nm+m^2).
        bond = float(self.var_bond.get())
        lattice = math.sqrt(3.0) * bond
        radius = lattice * math.sqrt(n * n + n * m + m * m) / (2 * math.pi)
        period = (lattice * math.sqrt(3.0 * (n * n + n * m + m * m))
                  / math.gcd(2 * n + m, 2 * m + n))
        major = period * periods / (2 * math.pi)
        strain = radius / major if major else 1.0
        if strain > POLYHEX_TEAR_STRAIN:
            self.lbl_tp.config(
                text=(f"✗ r/R = {100 * strain:.1f}%, past the "
                      f"{100 * POLYHEX_TEAR_STRAIN:.0f}% where the wall "
                      "tears rather than loads. Refused — raise the period "
                      "count or narrow the tube."))
            return
        note = ("" if strain <= POLYHEX_MAX_STRAIN else
                f" Past the {100 * POLYHEX_MAX_STRAIN:.0f}% budget: real, "
                "but strained, and no relaxation will fix it — the stretch "
                "is geometric.")
        self.lbl_tp.config(
            text=(f"({n},{m}) tube, r ≈ {radius:.2f} Å, ring R ≈ "
                  f"{major:.1f} Å, outer wall stretched {100 * strain:.1f}% "
                  "(r/R). The wall stays ALL HEXAGONS — no disclinations at "
                  "all, unlike the meshed route, which pays for the same "
                  f"curvature in 5–7 pairs.{note}"))

    def _update_tor_hint(self) -> None:
        """Say whether the hole survives, and whether the ratio is one
        anybody has relaxed.

        A torus is genus 1, so its budget is exactly zero and its
        pentagons and heptagons must come in equal numbers -- worth
        saying before the build, because it is the one census here that
        can be predicted rather than measured.
        """
        from ..builders.toroid import LITERATURE_ASPECT, MIN_ASPECT

        major = float(self.var_tor_major.get())
        minor = float(self.var_tor_minor.get())
        if minor <= 0:
            return
        aspect = major / minor
        if aspect < MIN_ASPECT:
            self.lbl_tor.config(
                text=(f"✗ R/r = {aspect:.2f}, under {MIN_ASPECT}: the hole "
                      "is smaller than the tube is thick, so this would be "
                      "a dimpled sphere rather than a torus. Refused."))
            return
        low, high = LITERATURE_ASPECT
        band = ("" if low <= aspect <= high else
                f" Outside the published {low}–{high} band — not wrong, "
                "but not the geometry those calculations relaxed to.")
        self.lbl_tor.config(
            text=(f"R/r = {aspect:.2f}, inner-equator bend "
                  f"{100 * minor / major:.1f}%. Genus 1, so sum(6−n) is "
                  "exactly 0 and the pentagons and heptagons must come out "
                  "in equal numbers — the pentagons on the outer equator, "
                  f"the heptagons on the inner.{band}"))

    def _update_ht_hint(self) -> None:
        """Say what the roll will give before it runs.

        Two things about a rolled haeckelite are not obvious from the
        boxes and are both refusals rather than warnings: a catalogue
        pattern needs its block to divide the sheet, and the wrapped edge
        fixes the radius, which has a floor. Saying so here is the
        difference between learning it now and learning it after the
        relaxation.
        """
        from ..builders.haeckelite_tube import MIN_TUBE_RADIUS, WARN_TUBE_RADIUS

        nx = int(self.var_ht_nx.get())
        ny = int(self.var_ht_ny.get())
        pattern = self.var_ht_pattern.get()
        roll = self.var_ht_roll.get()
        # Graphene's rectangular cell, which is what the sheet is counted
        # in; the wrapped edge is a whole number of them either way.
        cells = nx if roll == "a" else ny
        edge = math.sqrt(3.0) * 1.42 if roll == "a" else 3.0 * 1.42
        radius = cells * edge / (2.0 * math.pi)

        if pattern in HAECKELITE_CATALOGUE:
            block_m, block_n = HAECKELITE_CATALOGUE[pattern]["block"]
            if nx % block_m or ny % block_n:
                self.lbl_ht.config(
                    text=(f"✗ the {pattern} lattice tiles a {block_m}×"
                          f"{block_n} block, so x must be a multiple of "
                          f"{block_m} and y of {block_n}. This sheet would "
                          "be refused before it was ever rolled."))
                return
        if radius < MIN_TUBE_RADIUS:
            self.lbl_ht.config(
                text=(f"✗ wrapping {cells} cells gives a {radius:.1f} Å "
                      f"radius, below the {MIN_TUBE_RADIUS} Å of the "
                      "narrowest nanotube ever observed — and that one was "
                      "grown inside a template holding it open. Raise the "
                      f"{'x' if roll == 'a' else 'y'} count."))
            return

        note = (" Narrower than a (5,5): the geometry will pass every check "
                "here, but those checks are a valence force field, which "
                "barely sees curvature — the real cost of a narrow tube is "
                "rehybridisation and nothing here prices it."
                if radius < WARN_TUBE_RADIUS else "")
        self.lbl_ht.config(
            text=(f"{4 * nx * ny} atoms, radius about {radius:.1f} Å before "
                  "relaxation. A cylinder is developable, so the roll is an "
                  "isometry: the flat lattice's pentagons and heptagons "
                  "carry over unchanged and sum(6−n) stays 0. The radius "
                  "and the axial period are outputs — both are re-fitted "
                  f"and reported, not held.{note}"))

    def _knee_kind_changed(self) -> None:
        """Write the newly chosen kind's own shape into the two boxes.

        The kinds do not share a shape -- a Y builds at circumference 14
        and a tetrahedral node does not build there at all -- so picking a
        kind has to carry its default with it. They stay **editable**
        afterwards, which is the point: the exact census holds over a
        family of sizes, so a preset is where to start rather than the
        only thing the mode can make.
        """
        mode = self.var_mode_kind.get()
        shape = default_knee_shape(mode, self._knee_kind(mode))
        if shape is not None:
            self.var_knee_k.set(float(shape[0]))
            self.var_knee_rows.set(float(shape[1]))
        self._update_knee_hint()

    def _knee_kind(self, mode: str) -> str:
        """Which of the three kind boxes this knee mode reads."""
        if mode == "schwarzite (knees)":
            return self.var_knee_cell.get()
        if mode == "junction (knees)":
            return self.var_knee_node.get()
        return self.var_knee_net.get()

    def _update_knee_hint(self) -> None:
        """Say what census this shape is aiming at, before it is built.

        The budget is fixed by the skeleton, so it can be stated rather
        than measured: a node of ``c`` arms is a sphere with ``c`` holes,
        and summed over a net that is ``12*(V - E)``. What the shape
        decides is whether the seams pair up at all -- most do not, and
        the refusal names the ones that do.
        """
        mode = self.var_mode_kind.get()
        try:
            circumference = int(self.var_knee_k.get())
            rows = int(self.var_knee_rows.get())
        except (tk.TclError, ValueError):                # pragma: no cover
            return
        bond = 1.42
        radius = MESH_EDGE * bond / (2.0 * math.sin(math.pi / circumference))
        spacing = MESH_EDGE * bond * math.sqrt(3.0) / 2.0
        arm = (rows - 1) * spacing
        if mode == "schwarzite (knees)":
            kind = self.var_knee_cell.get()
            arms, nodes, genus = SCHWARZITE_CELLS[kind]
            budget = nodes * (6 * (2 - arms))
            what = (f"{nodes} node(s) of {arms} arms, genus {genus}, "
                    f"sum(6-n) = {budget:+d}")
        elif mode == "junction (knees)":
            arms = len(JUNCTION_AXES[self.var_knee_node.get()])
            what = (f"{arms} arms, chi = {2 - arms}, "
                    f"sum(6-n) = {6 * (2 - arms):+d}")
        elif mode == "supernetwork (knees)":
            what = "a periodic sheet; sum(6-n) = 12(V - E)"
        else:                                            # pragma: no cover
            return
        if rows % 2 == 0:
            self.lbl_knee.config(
                text="Arm rows must be odd — the mitre reflection sends row "
                     "i to row rows-1-i.", foreground=WARN_AMBER)
            return
        self.lbl_knee.config(
            text=f"{what}. Tube radius {radius:.2f} Å, arms {arm:.1f} Å. "
                 "Not every shape closes; the refusal names the ones that "
                 "do, and the census is exact at all of them.",
            foreground=MUTED)

    def _tube_radius(self, circumference: int, bond: float = 1.42,
                     arm: str = "zigzag") -> float:
        """Radius of the mesh tube at this circumference (Å)."""
        if arm == "armchair":
            return (math.sqrt(3.0) / 2.0 * MESH_EDGE * bond
                    / (2.0 * math.sin(math.pi / (2 * circumference))))
        return MESH_EDGE * bond / (2.0 * math.sin(math.pi / circumference))

    def _update_knee_toroid_hint(self) -> None:
        """Say what the ring's census will be before it is built.

        A torus has chi = 0, so sum(6-n) = 0 whatever the shape -- and
        the knee construction pays that as two pentagons and two
        heptagons per knee, outside and inside respectively. What the
        numbers decide is the size, not the census.
        """
        try:
            knees = int(self.var_kt_knees.get())
            circumference = int(self.var_kt_k.get())
            rows = int(self.var_kt_rows.get())
        except (tk.TclError, ValueError):                # pragma: no cover
            return
        if knees < 3:
            self.lbl_knee_toroid.config(
                text="A ring needs at least three knees.",
                foreground=WARN_AMBER)
            return
        if rows and rows % 2 == 0:
            self.lbl_knee_toroid.config(
                text="Arm rows must be odd — the mitre reflection sends row "
                     "i to row rows-1-i.", foreground=WARN_AMBER)
            return
        note = (f"{knees} knees, {360 / knees:.0f}° each → "
                f"{2 * knees} pentagons outside and {2 * knees} heptagons "
                "inside; chi = 0, so sum(6-n) = 0.")
        if circumference and rows:
            note += (f" Tube radius {self._tube_radius(circumference):.2f} Å.")
        else:
            note += (" Zero asks the builder for the smallest shape whose "
                     "census is exact.")
        self.lbl_knee_toroid.config(text=note, foreground=MUTED)

    def _update_knee_coil_hint(self) -> None:
        """Report D/d, which is the number the coil papers quote.

        A single-wall carbon nanocoil is reported between D/d 3.5 and
        3.9. Outside that the wall either cannot bend that tightly or
        the helix is so open it is a bent tube rather than a coil, so
        the ratio is worth seeing before the build rather than after.
        """
        mode = self.var_mode_kind.get()
        try:
            coil_radius = float(self.var_kc_radius.get())
            pitch = float(self.var_kc_pitch.get())
            sides = int(self.var_kc_sides.get())
            circumference = int(self.var_kc_k.get())
        except (tk.TclError, ValueError):                # pragma: no cover
            return
        if circumference < 3 or sides < 3:
            return
        arm = self.var_kc_arm.get() or "zigzag"
        tube = self._tube_radius(circumference, arm=arm)
        ratio = coil_radius / tube
        if mode == "coil (knees, periodic)":
            what = ("One turn welded through the cell: periodic along the "
                    "axis, no rims. A periodic coil cell is a TORUS, so "
                    "sum(6-n) = 0.")
        else:
            what = ("A finite coil with a rim at each end; the census is "
                    "two pentagons and two heptagons per knee.")
        colour = MUTED if 3.5 <= ratio <= 3.9 else WARN_AMBER
        band = "" if 3.5 <= ratio <= 3.9 else (
            " — outside the 3.5–3.9 band the single-wall coil papers report")
        if mode == "coil (knees, periodic)" and sides % 2:
            # Not a narrow window: measured, an odd turn closes at zero
            # radii out of 3612 tried. Saying it here beats a refusal
            # after the build and a search that finds nothing.
            self.lbl_knee_coil.config(
                text=f"{sides} sides per turn is odd, and an odd turn never "
                     "closes: the arms alternate handedness, so the wrap "
                     "meets a seam of the wrong one at every radius. Use "
                     f"{sides - 1} or {sides + 1}.",
                foreground=WARN_AMBER)
            return
        closes = ("Most radii do NOT close — the wrap has to land on a "
                  "lattice step — so use the button rather than hunting "
                  "with the slider. "
                  if mode == "coil (knees, periodic)" else
                  "Not every shape closes; the refusal names the ones "
                  "that do. ")
        self.lbl_knee_coil.config(
            text=f"{what} Tube radius {tube:.2f} Å, pitch {pitch:.1f} Å, "
                 f"{sides} sides per turn. D/d = {ratio:.2f}{band}. "
                 + closes,
            foreground=colour)

    def _apply_measured_coil(self, _event=None) -> None:
        """Fill the four boxes from a shape that was built and measured.

        It does **not** build, and it does not touch anything else. These
        are starting points, not presets: the four parameters stay free,
        every other setting is left alone, and the numbers it reports are
        what that shape measured when it was relaxed -- which is the half
        :func:`~nanocarbon_lab.builders.knee.nearest_closing_coil` cannot
        answer, because a search can tell you a shape closes but not that
        its wall came out as carbon.
        """
        label = self.var_kc_pick.get()
        chosen = next((c for c in MEASURED_PERIODIC_COILS
                       if c.label == label), None)
        if chosen is None:
            return
        # The four together, before the label: each set fires the hint,
        # and the hint describes whatever is in the boxes at the time.
        self.var_kc_sides.set(chosen.sides_per_turn)
        self.var_kc_k.set(chosen.circumference)
        self.var_kc_arm.set(chosen.arm)
        self.var_kc_pitch.set(chosen.pitch)
        self.var_kc_radius.set(chosen.coil_radius)
        low, high = chosen.bonds
        narrow, wide = chosen.angles
        verdict = "sp2 by this package’s own report" if chosen.sound else (
            f"NOT sound: {chosen.note}")
        self.lbl_knee_coil.config(
            text=f"{chosen.atoms} atoms, census "
                 f"{dict(chosen.census)}, D/d {chosen.aspect:.2f}. Relaxed: "
                 f"bonds {low:.3f}–{high:.3f} Å, angles {narrow:.1f}–"
                 f"{wide:.1f}°, wall {chosen.hole:.2f} Å from the axis — "
                 f"{verdict}. The boxes are filled, not locked: change any "
                 "of them and search again.",
            foreground=MUTED if chosen.sound else WARN_AMBER)
        self._set_status(f"Loaded a measured shape: {chosen.atoms} atoms. "
                         "Press Build.")

    def on_find_closing_radius(self) -> None:
        """Search for a coil radius that welds through the cell, take it,
        and rebuild.

        The periodic wrap pairs up only where the frame's holonomy lands
        near a whole lattice step, so closing is not continuous in the
        radius: measured at the shipped shape, 19 of 161 radii between 10
        and 18 Å close, in two windows 0.50 and 0.45 Å wide. Typing a
        radius between windows gets a refusal however sensible the number
        is, which is why this searches rather than leaving the user to
        hunt. It **applies** what it finds and rebuilds -- a button that
        only measured would be asking the user to copy a number back into
        the box it came from.
        """
        from ..builders.knee import nearest_closing_coil

        if self._busy:
            self._set_status("A build is already running.")
            return
        try:
            requested = float(self.var_kc_radius.get())
            pitch = float(self.var_kc_pitch.get())
            sides = int(self.var_kc_sides.get())
            circumference = int(self.var_kc_k.get())
        except (tk.TclError, ValueError) as exc:
            self._show_error("Invalid parameters", str(exc))
            return

        started = time.monotonic()

        def progress(tried, total, elapsed):
            self.lbl_elapsed.config(
                text=f"searching {tried}/{total} radii — {_clock(elapsed)}",
                foreground=MUTED)
            self._set_status(f"Looking for a radius that closes… {tried} of "
                             f"{total} tried.")
            self.root.update_idletasks()

        self.btn_kc_search.config(state="disabled")
        try:
            found = nearest_closing_coil(
                coil_radius=requested, pitch=pitch, sides_per_turn=sides,
                circumference=circumference, callback=progress,
                arm=self.var_kc_arm.get() or "zigzag")
        except Exception:  # noqa: BLE001 - shown, never fatal
            self._show_error("The search failed", traceback.format_exc())
            return
        finally:
            self.btn_kc_search.config(state="normal")
            self.lbl_elapsed.config(
                text=f"searched in {_clock(time.monotonic() - started)}",
                foreground=MUTED)

        if found is None:
            self._set_status("No radius nearby closes.")
            self.lbl_knee_coil.config(
                text=f"No radius within {COIL_SEARCH_SPAN:.1f} Å of "
                     f"{requested:.2f} Å welds through the cell at pitch "
                     f"{pitch:.1f} Å with {sides} sides and circumference "
                     f"{circumference}. The radius is not the only knob: "
                     "change the pitch, the sides per turn or the "
                     "circumference and search again.",
                foreground=WARN_AMBER)
            return

        moved = found.coil_radius - requested
        self.var_kc_radius.set(round(found.coil_radius, 2))
        low, high = found.window
        law = ("census is the law’s 2 pairs per knee" if found.census_exact
               else "census is NOT the law’s, though sum(6-n) is still 0")
        law += ("; every pentagon and heptagon isolated in hexagons"
                if found.isolated else
                "; some pentagons or heptagons share a bond")
        self.lbl_knee_coil.config(
            text=f"{found.coil_radius:.2f} Å closes ({moved:+.2f} Å from "
                 f"{requested:.2f}): {found.atoms} atoms, {law}. The window "
                 f"is {low:.2f}–{high:.2f} Å, so that is how far this radius "
                 f"can be nudged. {found.tried} radii tried.",
            foreground=MUTED)
        self._set_status(f"Found {found.coil_radius:.2f} Å — building "
                         f"{found.atoms} atoms.")
        self.on_build()

    def _gd_cage_changed(self) -> None:
        """A cage carries its own node frequency; write it into the box."""
        own = GEODESIC_CAGES.get(self.var_gd_graph.get())
        if own:
            self.var_gd_freq.set(own["freq"])
            self.var_gd_tol.set(own["tolerance_deg"])
        self._update_gd_hint()

    def _update_gd_hint(self) -> None:
        """Size before the build, exact from the coarse carrier."""
        from ..builders.geodesic import geodesic_atom_count

        graph = self.var_gd_graph.get()
        try:
            atoms = geodesic_atom_count(graph, int(self.var_gd_m.get()),
                                        int(self.var_gd_freq.get()),
                                        int(self.var_gd_rows.get()),
                                        int(self.var_gd_n.get()),
                                        int(self.var_gd_wr.get()),
                                        float(self.var_gd_tol.get()))
        except (ValueError, tk.TclError) as problem:
            self.lbl_gd.config(text=f"✗ {problem}")
            return
        self.lbl_gd.config(text=(
            f"{atoms} atoms. Every node is a geodesic sphere: its closed "
            "five-fold vertices are pentagons on the convex outside, and "
            "every arm mouth rims with heptagons in the neck — each one "
            "isolated in flat, unsheared graphene."
            + ("" if atoms < 12000 else " Large: several minutes.")))

    def _update_fr_hint(self) -> None:
        """Size and law before the build, both exact from the coarse map."""
        from ..builders.frame import FRAMES, frame_atom_count

        kind = self.var_fr_kind.get()
        if kind not in FRAMES:
            self.lbl_fr.config(text="")
            return
        m = int(self.var_fr_m.get())
        rows = int(self.var_fr_rows.get())
        atoms = frame_atom_count(kind, m, rows, bool(self.var_fr_class2.get()))
        size = ("" if atoms < 6000 else " Large: several minutes, most "
                "of it the cell search.")
        self.lbl_fr.config(text=(
            f"{FRAMES[kind][1]}: {atoms} atoms. Every node carries exactly "
            "the rings its arms ask for — heptagons in the necks, pentagons "
            "only where the node is convex (cage corners, the poles of a "
            "planar crossing) — each one isolated in flat graphene."
            + size))

    def _update_gb_hint(self) -> None:
        """Size and census before the build -- both exact, from the map."""
        from ..builders.goldberg import GOLDBERG_MAPS, goldberg_atom_count

        kind = self.var_gb_kind.get()
        m = int(self.var_gb_m.get())
        n = m if self.var_gb_class2.get() else int(self.var_gb_n.get())
        if kind not in GOLDBERG_MAPS:
            self.lbl_gb.config(text="")
            return
        _, genus, _, budget, supercell = GOLDBERG_MAPS[kind]
        if supercell > 1 and m * m + m * n + n * n < 4:
            self.lbl_gb.config(text=(
                f"✗ {kind} needs m ≥ 2: its coarse map's edges are half "
                "the cell, which only a refined mesh can carry."))
            return
        atoms = goldberg_atom_count(kind, m, n)
        census = {"primitive": "12 octagons per cell, nothing else "
                               "non-hexagonal",
                  "super-square": "4 pentagons at the poles, 8 octagons "
                                  "in the saddles",
                  "diamond": "96 heptagons per cubic cell (Vanderbilt & "
                             "Tersoff's map; (1,1) is their C168)"}.get(
                      kind, "")
        self.lbl_gb.config(text=(
            f"GC({m},{n}){' (chiral)' if n not in (0, m) else ''}: "
            f"{atoms} atoms, {census}; sum(6-n) = {budget} "
            f"(genus {genus}). Flat graphene patches between the defects, "
            f"{m} rings apart — the literature's construction "
            "(Mackay & Terrones 1991; Koshino & Aoki 2016)."))

    def _update_sn_hint(self) -> None:
        """Say whether a tube survives between two vertices, and what the
        ring budget will be.

        The same failure the plain network has -- shrink the cell and the
        vertices grow into each other until what is left is a sponge
        rather than tubes -- plus one this builder can state that the
        others cannot: the skeleton fixes ``sum(6-n)`` at ``12*(V-E)``
        before anything is meshed, so the hint can show the answer the
        build will be checked against.
        """
        from ..builders.supernetwork import build_cost_note, named_graph

        name = self.var_sn_graph.get()
        scale = float(self.var_sn_scale.get())
        try:
            graph = named_graph(name, scale)
        except ValueError:
            return
        radius = float(self.var_sn_radius.get())
        blend = float(self.var_sn_blend.get())
        shortest = float(graph.strut_lengths(scale).min())
        free = shortest - 2.0 * (radius + blend)

        if free <= 0:
            self.lbl_sn.config(
                text=(f"✗ {shortest:.0f} Å struts, and each vertex eats "
                      f"about {radius + blend:.0f} Å of either end, so "
                      "nothing recognisable as a tube is left between them. "
                      "This would be refused: a larger cell, a narrower "
                      "tube or a smaller blend."))
            return
        # The geometry check above passes on a net that is perfectly
        # sound and simply enormous, which is how a super-fcc left at
        # super-diamond's scale ran for ninety minutes without a word of
        # warning. Say the size as well as the shape.
        area = graph.wall_area(scale, radius)
        self.lbl_sn.config(
            text=(f"{graph.coordination} tubes per vertex, "
                  f"{len(graph.nodes)} vertex/vertices and "
                  f"{len(graph.edges)} strut(s) per cell, leaving "
                  f"{free:.0f} Å of free tube between them. That is "
                  f"{area:,.0f} Å² of wall, "
                  f"{build_cost_note(area, graph.periodic)}. "
                  f"The skeleton fixes sum(6−n) at {graph.ring_budget:+d} "
                  "before anything is meshed, and the build is checked "
                  f"against it. {graph.note}"
                  + ("" if name in SUPERLATTICES else
                     " This is a finite cage, so the length above is the "
                     "strut, not a cell edge.")
                  + self._goldberg_note(radius)
                  + self._exact_alternative(name)))

    #: Where each meshed net has an exact-wall version, and which mode
    #: builds it. The meshed wall is 11-21 % non-hexagonal; these carry
    #: only the rings the topology asks for.
    EXACT_ALTERNATIVES = {
        "super-graphene": "supernetwork (knees), 24 heptagons per cell",
        "super-square": "superstructure (frame) or (Goldberg)",
        "super-cubic": "superstructure (frame), 24 heptagons per node",
        "super-diamond": "superstructure (frame) or schwarzite (knees)",
        "super-cube": "superstructure (geodesic) or (frame)",
        "super-icosahedron": "superstructure (geodesic)",
        "super-dodecahedron": "superstructure (geodesic)",
        "super-tetrahedron": "superstructure (geodesic)",
        "super-octahedron": "superstructure (geodesic)",
        "superfullerene-C60": "superstructure (geodesic)",
    }

    def _exact_alternative(self, name: str) -> str:
        """Point a meshed net at its exact-wall version, when there is one."""
        target = self.EXACT_ALTERNATIVES.get(name)
        if target is None:
            return ""
        return f" An exact, defect-minimal wall: {target}."

    def _goldberg_note(self, radius: float) -> str:
        """What the Goldberg refinement does here, and whether it fits.

        A coarse remesh needs about five coarse edges round each tube, so
        the refinement is bounded by the radius: measured on super-graphene
        at r = 5 Å, 2 cuts the non-hexagonal rings from 18 % to 6 % with all
        of them placed, and 3 tears the neck (bonds to 1.77 Å).
        """
        level = int(self.var_sn_goldberg.get())
        if level <= 1:
            return ""
        if radius < 2.0 * level + 0.5:
            return (f" ✗ Goldberg {level} needs a tube radius above about "
                    f"{2.0 * level + 0.5:.1f} Å: the coarse mesh cannot "
                    "carry five edges round a thinner tube and the neck "
                    "tears.")
        return (f" Goldberg {level}: remeshed {level}× coarser and filled "
                "with exact graphene patches, so far fewer disclinations, "
                f"{level} rings apart.")

    def _graft_fields(self) -> dict:
        """The grafting half of a Job, shared by all three families.

        Written once because a group applies to every mode: leaving it
        out of one branch would make the panel visibly present and
        silently ignored for that family.
        """
        name = self.var_graft.get()
        return dict(
            graft=None if name == "none" else name,
            graft_swap=self.var_graft_swap.get().strip(),
            graft_coverage=float(self.var_graft_coverage.get()),
            graft_where=self.var_graft_where.get(),
            graft_face=self.var_graft_face.get(),
        )

    def _update_graft_hint(self) -> None:
        """Say what the chosen group is and what it can be rebuilt as.

        The swap field is free text because which elements are offered
        depends on the group, so the panel has to say which ones -- a
        user picking from a ten-item dropdown cannot be expected to know
        that an -OH reaches S/Se/Te and an -NH2 reaches P/As/B.
        """
        name = self.var_graft.get()
        if name == "none":
            self.lbl_graft.config(
                text="No surface groups. A group is added on top of the "
                     "surface rather than substituted into it, so it works "
                     "on carbon and on a dichalcogenide alike.",
                foreground=MUTED)
            return

        group = get_group(name)
        lines = [describe(group, "C")]

        swaps = self.var_graft_swap.get().strip()
        if swaps:
            try:
                group = substitute(group, parse_swaps(swaps))
            except ValueError as exc:
                self.lbl_graft.config(text=str(exc), foreground=WARN_AMBER)
                return
            lines.append(f"Rebuilt as {group.formula}; every bond length "
                         "recomputed for the new elements.")
        else:
            offers = ", ".join(
                f"{element}:{'/'.join(options)}"
                for element, options in
                ((e, viable_swaps(e)) for e in group.elements()) if options)
            if offers:
                lines.append(f"Swap accepts {offers}.")

        if self.var_graft_where.get() in ("defect", "ring:5", "ring:7"):
            lines.append("Ring selection needs a builder that records its "
                         "rings: capped tube, fullerene, nano-onion, "
                         "junction, schwarzite, network, multi-wall, bundle.")
        if self.var_graft_face.get() == "both":
            lines.append("'both' alternates by sublattice — the chair "
                         "conformation. On an MX2 each chalcogen has only "
                         "one exposed face, so it is ignored there.")

        coverage = float(self.var_graft_coverage.get())
        lines.append(f"Asking for {coverage:.0%} of the selected sites; what "
                     "fits is measured and reported after the build.")
        self.lbl_graft.config(text=" ".join(lines), foreground=MUTED)

    def _update_dopant_hint(self) -> None:
        """Say what the chosen dopant is and whether this much is real.

        Fifteen elements in a dropdown is fifteen different chemistries,
        and the difference between 10% N and 10% Fe is the difference
        between a common material and one that does not exist. The
        warning fires at build time either way; showing it here means the
        user does not have to build to find out.
        """
        spec = self.var_codope.get().strip()
        element = self.var_dopant.get()
        if spec:
            # Co-doping replaces the single-element fields rather than
            # adding to them -- both substitute carbons, and `Job` refuses
            # the pair, so saying so here beats a build-time error.
            affinity = self.var_codope_affinity.get()
            meaning = {
                "seek": "placed as bonded pairs of unlike species — the B-N "
                        "domain case",
                "avoid": "spread so no two dopants are bonded",
                "random": "placed independently of one another",
            }[affinity]
            try:
                parsed = parse_codope_spec(spec)
            except ValueError as error:
                self.lbl_dopant.config(text=str(error), foreground=WARN_AMBER)
                return
            total = sum(fraction for _, fraction in parsed)
            names = ", ".join(f"{e} {f:.1%}" for e, f in parsed)
            text = (f"Co-doping {names} — each of the original carbon count, "
                    f"{total:.1%} in all, {meaning}. The single Dopant and "
                    "Site boxes above are ignored while this is set.")
            colour = WARN_AMBER if total > 0.3 else MUTED
            self.lbl_dopant.config(text=text, foreground=colour)
            return
        if element == "none":
            self.lbl_dopant.config(
                text="Pure carbon. Pick an element to substitute into the "
                     "lattice, or type a co-doping spec such as "
                     "'N:0.05,B:0.05'.", foreground=MUTED)
            return
        chem = get_chemistry(element)
        fraction = float(self.var_dopant_conc.get())
        site = self.var_dopant_site.get()

        text = (f"{chem.site}, r = {chem.radius:.2f} Å "
                f"({chem.size_mismatch:+.0%} vs C). {chem.note}")
        colour = MUTED
        if fraction > chem.max_fraction:
            colour = WARN_AMBER
            text = (f"{fraction:.1%} is past the ~{chem.max_fraction:.0%} that "
                    f"is physically meaningful for {element}. " + text)
        if site in DOPANT_RING_SIZES:
            # The fraction means something different here, and silently
            # is exactly how it would be misread.
            text += (f" {site.capitalize()} placement counts the fraction "
                     f"against the {site} sites, not the whole structure, "
                     "and needs a builder that records rings. A saddle "
                     "(schwarzite, junction, knee supernetwork) has no "
                     "pentagons at all — its chemistry is on the heptagons.")
        self.lbl_dopant.config(text=text, foreground=colour)

    def _update_tmd_hint(self) -> None:
        """Name the material's real geometry, and cost a tube's curvature.

        The tube hint is the one that earns its place: rolling a sandwich
        of thickness h onto radius R strains the outer plane by h/2R, so a
        tube that would be unremarkable in carbon is badly strained in
        MoS2. Saying so before the build saves a wasted one.
        """
        from .. import tmd as tmd_module

        try:
            material = tmd_module.get_material(self.var_tmd_material.get())
        except KeyError:
            return
        phase = self.var_tmd_phase.get()
        coordination = ("trigonal prismatic" if phase == "2H" else "octahedral")
        note = ""
        if phase != material.natural_phase:
            note = f" — note {material.formula} is naturally {material.natural_phase}"
        self.lbl_tmd.config(
            text=f"a = {material.a:.3f} Å, M–X = {material.bond_length:.3f} Å, "
                 f"layer thickness {material.h:.2f} Å, van der Waals gap "
                 f"{material.vdw_gap:.2f} Å. {phase} is {coordination}{note}."
        )

        if not hasattr(self, "lbl_tmd_tube"):
            return
        n, m = int(self.var_tmd_n.get()), int(self.var_tmd_m.get())
        if n < 1 or m < 0 or m > n:
            self.lbl_tmd_tube.config(
                text="Need n ≥ 1 and 0 ≤ m ≤ n.", foreground=BAD_RED)
            return
        radius = tmd_module.tube_radius(material, n, m)
        strain = material.h / (2.0 * radius)
        family = ("zigzag" if m == 0 else "armchair" if n == m else "chiral")
        colour = (OK_GREEN if strain <= 0.05
                  else WARN_AMBER if strain <= 0.10 else BAD_RED)
        self.lbl_tmd_tube.config(
            text=f"({n},{m}) {family}: R = {radius:.1f} Å, diameter "
                 f"{2 * (radius + material.h / 2):.1f} Å, outer-plane strain "
                 f"{strain:.1%}"
                 + ("" if strain <= 0.10 else
                    " — real MX2 tubes are tens of nm across; raise n"),
            foreground=colour,
        )

        if hasattr(self, "lbl_tmd_j"):
            try:
                radius = float(self.var_tmd_j_radius.get())
            except (tk.TclError, ValueError):
                radius = 0.0
            floor = 2.0 * material.h
            if radius < floor:
                self.lbl_tmd_j.config(
                    text=f"Needs at least {floor:.1f} Å: the sandwich is "
                         f"{material.h:.1f} Å thick, so a narrower tube would "
                         "collapse its inner wall through the axis.",
                    foreground=BAD_RED)
            else:
                parity = self.var_tmd_j_parity.get()
                note = ("A capped junction is sphere-like, so sum(6−n) = +12 — "
                        "positive, unlike a schwarzite. With no pentagons "
                        "allowed it is paid in squares.")
                if parity == "split":
                    note += (" Genus 0 leaves no homology, so every ring even "
                             "means exactly zero M–M and X–X bonds.")
                else:
                    note += " Leaving rings odd costs ~14% homoelemental bonds."
                self.lbl_tmd_j.config(
                    text=note,
                    foreground=OK_GREEN if parity == "split" else WARN_AMBER)

        if hasattr(self, "lbl_tmd_sw"):
            from ..tmd.curved import MIN_SCHWARZITE_CELL

            kind = self.var_tmd_sw_kind.get()
            try:
                sw_cell = float(self.var_tmd_sw_cell.get())
            except (tk.TclError, ValueError):
                sw_cell = 0.0
            floor = MIN_SCHWARZITE_CELL.get(kind, 30.0)
            if sw_cell < floor:
                self.lbl_tmd_sw.config(
                    text=f"{kind} needs at least {floor:.0f} Å: the sandwich is "
                         f"{material.h:.1f} Å thick, so below that the channels "
                         "are narrower than the layer.",
                    foreground=BAD_RED)
            else:
                # Measured on Schwarz P at 36 Å; the ordering holds
                # everywhere, the exact numbers move with the surface.
                trade = {
                    "none": ("~11% of bonds M–M or X–X", "best geometry",
                             OK_GREEN),
                    "flip": ("~8% of bonds M–M or X–X",
                             "adds no vertices", WARN_AMBER),
                    "split": ("~2% of bonds M–M or X–X",
                              ("every ring even, but ~25% worst-case bond "
                               "strain"), WARN_AMBER),
                }[self.var_tmd_sw_parity.get()]
                self.lbl_tmd_sw.config(
                    text=f"{trade[0]} — {trade[1]}. Even rings alone cannot "
                         "remove them: genus > 0 leaves 2g more parity classes, "
                         "so what is left is a real inversion-domain boundary.",
                    foreground=MUTED)

        if not hasattr(self, "lbl_tmd_coil"):
            return
        # The coil pays a second strain on top of the roll, and the two
        # pull opposite ways: widening the tube cuts h/2R and raises
        # R_outer*kappa. Showing the sum is the only way to see that.
        from ..tmd.coil import helix_curvature

        try:
            coil_radius = float(self.var_tmd_coil_radius.get())
            pitch = float(self.var_tmd_coil_pitch.get())
        except (tk.TclError, ValueError):
            return
        if coil_radius <= 0 or pitch <= 0:
            self.lbl_tmd_coil.config(text="Coil radius and pitch must be "
                                          "positive.", foreground=BAD_RED)
            return
        outer = radius + material.h / 2.0
        bend = outer * helix_curvature(coil_radius, pitch)
        total = strain + bend
        colour = (OK_GREEN if total <= 0.06
                  else WARN_AMBER if total <= 0.15 else BAD_RED)
        self.lbl_tmd_coil.config(
            text=f"bend strain {bend:.1%} (R_outer × κ) on top of the "
                 f"{strain:.1%} roll — {total:.1%} total on the outer "
                 f"{material.chalcogen} plane."
                 + ("" if total <= 0.15 else
                    " Widening the tube cuts the roll and raises the bend, so "
                    "both have to grow together."),
            foreground=colour,
        )

    def _update_cage_hint(self) -> None:
        """Say which named cage the current family/frequency gives."""
        from ..builders.fullerene import FAMILY_BASE_ATOMS

        family = self.var_cage_family.get()
        freq = int(self.var_cage_freq.get())
        base = FAMILY_BASE_ATOMS.get(family, 60)
        # Radius scales with frequency: ~3.52 Å per step for the C60
        # family, ~2.02 Å for C20 (measured on the relaxed cages).
        step = 3.52 if family == "C60" else 2.02
        text = f"C{base * freq**2}, radius ≈ {step * freq:.1f} Å."
        if self.var_mode_kind.get() == "nano-onion":
            shells = int(self.var_onion_shells.get())
            names = [f"C{base * (freq + k) ** 2}" for k in range(shells)]
            spacing = ("≈3.5 Å apart — graphitic" if family == "C60"
                       else "≈2.0 Å apart — too close to be physical; use C60")
            text = "@".join(names) + f", shells {spacing}."
        self.lbl_cage.config(text=text)

    def _place_hint(self) -> str:
        """What the placement switch does, in the window's own words.

        It is the one control here that changes WHERE the defects are
        rather than how many, and that distinction is the whole reason
        it exists -- so it is stated rather than left to the name.
        """
        if not self.var_place.get():
            return ("Off: the remesher's own scatter of 5s and 7s is kept, "
                    "wherever it happened to put them.")
        return (
            "On: pentagons are moved toward the positively curved parts "
            "(caps, outer bends) and heptagons toward the negatively "
            "curved ones (necks, inner bends), by Stone-Wales flips. It "
            "cannot change HOW MANY there are — a flip that would add a "
            "5-7 pair is refused — only where they sit. Measured on the "
            "junctions: 94→98% of them on the correct side of the "
            "curvature on a Y, 90→94% on an L, 96→98% on an X. Costs a "
            "few seconds and is safe to leave on."
        )

    def _anchor_hint(self) -> str:
        """What holding the wall buys, and what it costs.

        The two switches pull in different directions and the window
        should say so: annealing places the rings better and leaves the
        wall rougher, and this is what pays that back.
        """
        if not self.var_anchor.get():
            return ("Wall free: relaxing only equalises bond lengths, and a "
                    "corrugated or collapsed wall does that just as well as "
                    "a round one.")
        return (
            "Wall held: each atom is restrained along its own surface "
            "normal, so it still slides within the wall but cannot leave "
            "it. Measured off-surface deviation on the coils: 0.80→0.39, "
            "1.01→0.33, 2.38→0.36 Å. It clears a collapsed wall — the "
            "super-cubic and the superfullerene both need it — and costs "
            "some bond spread, so it is worth leaving off where the "
            "Structure panel already reads sound."
        )

    def _update_surface_hint(self) -> None:
        anneal = int(self.var_anneal.get())
        rough = float(self.var_roughness.get())
        if anneal == 0:
            topo = "as-grown: keeps the stray 5-7 pairs the remesh leaves"
        elif anneal < 40:
            topo = "partly annealed"
        else:
            topo = "annealed: strays removed, only curvature-required rings"
        geom = ("ideally smooth" if rough <= 0
                else f"{rough:.2f} Å corrugation — CVD-like")
        colour = MUTED
        # On a minimal surface the 5-7 pairs are not disorder; they are how
        # the net covers the saddle. Annealing them away measurably
        # stretches the remaining bonds.
        if self.var_mode_kind.get() in CURVED_SURFACE_MODES and anneal > 0:
            topo = (f"annealing hurts here — {anneal} sweeps buckles the wall; "
                    "the 5-7 pairs are how the net covers the curvature")
            colour = BAD_RED
        # Annealing flips mesh edges, and a tube or ribbon has no mesh to
        # flip: its atoms go straight onto the graphene lattice. Saying so
        # is better than leaving a live-looking slider that does nothing.
        elif self.var_mode_kind.get() in LATTICE_MODES:
            topo = ("no annealing here — the atoms are placed on the lattice, "
                    "not meshed, so there are no stray rings to flip away")
            if anneal > 0:
                colour = WARN_AMBER
        self.lbl_surface.config(
            text=(f"{topo}; {geom}.\n\n{self._place_hint()}"
                  f"\n\n{self._anchor_hint()}"),
            foreground=colour)

    def _update_coil_hint(self) -> None:
        # The wound (n, m) tube shares the radius/pitch/turns controls but
        # not the reasoning behind them: its limit is its own lattice, not
        # a meshed surface, so it writes its own hint.
        if self.var_mode_kind.get() == "nanocoil":
            self._update_nanocoil_hint()
            return
        from ..builders import centerline as cl

        radius = float(self.var_coil_radius.get())
        pitch = float(self.var_coil_pitch.get())
        turns = float(self.var_coil_turns.get())
        taper = float(self.var_coil_taper.get())
        arc = cl.helix_arc_length(radius, pitch, turns, taper=taper)

        if self.var_mode_kind.get() == "coil (periodic, DFT)":
            tube_radius = float(self.var_coil_tube_radius.get())
            one_turn = cl.helix_arc_length(radius, pitch, 1.0)
            atoms = int(2.4 * tube_radius * one_turn)
            # Two different things, and the builder no longer conflates
            # them: turns that INTERSECT are impossible, turns merely
            # closer than a graphitic gap are tight -- and the relaxed
            # single-wall coils in the literature are tight. Liu et al.'s
            # (7,7) has a 12.11 Å pitch around a 9.52 Å tube.
            if pitch <= 2.0 * tube_radius:
                self.lbl_coil.config(
                    text=f"pitch must exceed the {2.0 * tube_radius:.1f} Å the "
                         "tube itself occupies, or one turn passes through "
                         "the next.", foreground=BAD_RED)
                return
            gap = pitch - 2.0 * tube_radius
            tight = ("" if gap >= 3.4 else
                     f"\nTight: {gap:.1f} Å wall to wall, inside the 3.4 Å "
                     "graphitic gap, so the walls touch. The published "
                     "single-wall coils are like this.")
            self.lbl_coil.config(
                text=f"One turn, {atoms} atoms, cell {2 * (radius + tube_radius + 10):.0f}"
                     f" × {2 * (radius + tube_radius + 10):.0f} × {pitch:.1f} Å, "
                     "periodic along z only. Turns and taper do not apply: the "
                     "cell is one period, and you extend it with the ×z box "
                     "under the viewer or with nz in your DFT input." + tight
                     + "\n"
                     "The wall carries pentagons and heptagons on purpose — "
                     "that is how a real coil relieves curvature, and a "
                     "pure-hexagon coil is stretched instead.",
                foreground=OK_GREEN)
            return

        if self.var_mode_kind.get() == "coil (relaxed)":
            # No strain budget applies: curvature is paid for in ring
            # topology, not bond stretch. What fails instead is the coil
            # closing on itself, so that is what the hint reports.
            tube_radius = float(self.var_coil_tube_radius.get())
            clearance = 2.0 * tube_radius + 3.4
            gap = pitch - 2.0 * tube_radius
            # Two ways to get a coil that is not worth building, and only
            # one of them used to be reported. Too tight and the walls
            # merge, which is a hard failure. Too loose and it builds
            # perfectly well and does not read as a coil at all -- a
            # gently curving tube -- which is the one people actually hit,
            # because the failure is visual rather than geometric.
            atoms = int(arc * 1.57 * tube_radius)
            if pitch < clearance:
                verdict, colour = (
                    f"walls merge — pitch needs ≥{clearance:.0f} Å", BAD_RED)
            elif turns < 2.0:
                verdict, colour = (
                    "under two turns: this reads as a bent tube, not a coil",
                    WARN_AMBER)
            elif gap > 2.0 * tube_radius:
                verdict, colour = (
                    f"turns {gap:.0f} Å apart, wider than the {2 * tube_radius:.0f} Å "
                    "tube: open, so the helix is hard to see", WARN_AMBER)
            else:
                verdict, colour = (f"turns {gap:.0f} Å apart — reads as a coil",
                                   OK_GREEN)
            self.lbl_coil.config(
                text=f"coil ⌀{2 * radius:.0f} Å, tube ⌀{2 * tube_radius:.0f} Å, "
                     f"{arc:.0f} Å of tube ≈ {atoms} atoms. {verdict}\n"
                     "This mode meshes a surface, so the wall is an "
                     "amorphous CVD-like network, not a rolled lattice — "
                     "that is what it is for. For a clean graphitic coil "
                     "use «capped tube» with shape «helix», which is also "
                     "about ten times faster.",
                foreground=colour,
            )
            return

        tube_radius = fm.radius_for_freq(int(self.var_freq.get()),
                                         float(self.var_bond.get()))
        # Taper-aware: a conical spring is judged at its tightest end.
        strain = tube_radius * cl.helix_curvature(radius, pitch, taper=taper)
        colour = (OK_GREEN if strain <= 0.10
                  else WARN_AMBER if strain <= cl.ARTISTIC_STRAIN_LIMIT
                  else BAD_RED)
        self.lbl_coil.config(
            text=f"{arc:.0f} Å of tube, wall strain {strain:.0%}"
                 + ("" if strain <= cl.ARTISTIC_STRAIN_LIMIT
                    else " — real nanocoils use much wider coils"),
            foreground=colour,
        )

    def _schedule_estimate(self) -> None:
        """Re-cost the build shortly, collapsing bursts of changes.

        A slider drag writes its variable on every pixel of travel; each
        write would otherwise rebuild a Job and re-run the estimate.
        """
        if self._estimate_job is not None:
            try:
                self.root.after_cancel(self._estimate_job)
            except (tk.TclError, ValueError):
                pass
        self._estimate_job = self.root.after(120, self._update_estimate)

    def _update_estimate(self) -> None:
        self._estimate_job = None
        try:
            severity, text = estimate_cost(self.current_job())
        except (tk.TclError, ValueError, KeyError) as exc:
            # A half-typed entry can make a job momentarily invalid; that
            # is not worth shouting about, only worth not crashing on.
            self.lbl_estimate.config(text=f"estimate unavailable ({exc})",
                                     foreground=MUTED)
            return
        colour = {"fast": OK_GREEN, "slow": WARN_AMBER,
                  "very slow": BAD_RED}.get(severity, MUTED)
        # A measurement beats a guess. The estimator's wording is a
        # hand-written bucket -- "a minute or two" -- so once this mode
        # has actually been built in this session, say what it took and
        # for how many atoms, and let the user scale it themselves. The
        # estimate stays alongside rather than being replaced: the last
        # build may have been a very different size.
        measured = self._measured.get(self.var_mode_kind.get())
        if measured is not None:
            text += " — " + self._scaled_prediction(measured)
        self.lbl_estimate.config(text=f"Estimate: {text}", foreground=colour)

    def _scaled_prediction(self, measured: tuple[int, float]) -> str:
        """Turn one timing on this machine into a prediction for this job.

        Profiling a coil puts 95% of the time in the shell relaxation and
        essentially all of that in 40 000 energy-and-gradient evaluations,
        whose cost is dominated by the non-bonded pair term -- so the work
        goes as roughly the square of the atom count. Two builds three
        times apart in size differed by a factor of eleven, which is that
        square and not a linear cost.

        Scaling the user's own measurement beats any constant baked in
        here, because it is their processor that the number has to be
        true of. Below a factor of two in size the scaling is not worth
        claiming, so the measurement is simply reported.
        """
        was, seconds = measured
        try:
            now = estimate_atoms(self.current_job())
        except (tk.TclError, ValueError, KeyError):
            now = was
        base = f"last here: {was} atoms in {_clock(seconds)}"
        if was <= 0 or now <= 0:
            return base
        ratio = now / was
        if 0.5 < ratio < 2.0:
            return base
        return f"{base}, so ≈{_clock(seconds * ratio ** 2)} for {now}"

    # ------------------------------------------------------------------ job
    def _current_defects(self) -> list[dict]:
        specs = []
        if self.var_n_sw.get():
            specs.append({"type": "stone_wales", "count": int(self.var_n_sw.get())})
        if self.var_n_dv.get():
            specs.append({"type": "divacancy", "count": int(self.var_n_dv.get())})
        return specs

    def current_job(self) -> Job:
        """The :class:`~nanocarbon_lab.jobs.Job` the controls describe.

        One place turns widgets into builder arguments. Building, costing
        and the copy-as-command-line button all go through here, so they
        cannot drift apart -- and because a Job is plain data, it is what
        gets handed to the worker process.
        """
        mode = self.var_mode_kind.get()
        dopant = self.var_dopant.get()
        spec = self.var_codope.get().strip()
        common = dict(
            # `Job` refuses a dopant and a co-doping spec together, since
            # both substitute carbons. The spec wins here, which matches
            # what the hint tells the user while they type it.
            dopant=None if (spec or dopant == "none") else dopant,
            dopant_conc=float(self.var_dopant_conc.get()),
            dopant_site=self.var_dopant_site.get(),
            codope=spec,
            codope_affinity=self.var_codope_affinity.get(),
            seed=int(self.var_seed.get()),
            **self._graft_fields(),
        )
        edit = self.var_tmd_edit.get()
        tmd_chemistry = dict(
            tmd_edit=None if edit == "none" else edit,
            tmd_edit_element=self.var_tmd_edit_element.get(),
            tmd_edit_amount=float(self.var_tmd_edit_amount.get()),
        )

        if mode in NANOPARTICLE_MODES:
            # The dopant and the graft travel with the job as usual, but
            # they are applied INSIDE the build rather than after it:
            # they go on the shell, and the shell does not exist until
            # the coating has run. `jobs.build` knows that; see its
            # nanoparticle branch.
            return Job(mode=mode, params=self._np_params(), **common)

        if mode.startswith("TMD"):
            # The dichalcogenide builders take no seed and no dopant: the
            # placement is exact crystallography with nothing random in
            # it, so `common` would only carry arguments they reject.
            # ...but the MX2 chemistry that follows the build *is*
            # random, so it brings the seed with it.
            return Job(mode=mode, params=self._tmd_params(mode),
                       seed=int(self.var_seed.get()), **tmd_chemistry,
                       **self._graft_fields())

        if mode in NANOPARTICLE_MODES:
            # None of the carbon panels apply to the core -- it is not
            # carbon. The chemistry and graft panels DO, because they act
            # on the graphitic shell, and the hint under them says so;
            # the surface panel does not, its annealing and roughness
            # being arguments the coating sets itself from the
            # measurements in `coat.py`.
            self.frame_np.pack(fill="x")
            self._update_np_centres()
            self._update_np_hint()
            self.frame_chem.pack(fill="x", pady=(8, 0))
            self.frame_graft.pack(fill="x", pady=(8, 0))
            self._update_dopant_hint()
            self._update_graft_hint()
            self._schedule_estimate()
            return

        if mode in ("twisted bilayer", "vdW stack"):
            # Commensurate stacking is exact too, for the same reason.
            # Commensurate stacking is exact, so the seed is 0 -- but a
            # graft is random placement and needs the real one.
            return Job(mode=mode, params=self._hetero_params(mode),
                       seed=int(self.var_seed.get()) if self.var_graft.get()
                       != "none" else 0,
                       **self._graft_fields())

        if mode in KNEE_MODES:
            # One mapping, in `nanocarbon_lab.presets`, which the tests
            # call too. It used to be written out here, where nothing
            # without a display could check it -- and three of these six
            # modes had no branch at all, so they fell through to the
            # capped-tube arguments and the builder refused a keyword it
            # had never heard of.
            params = knee_params(
                mode, {name: var.get() for name, var in self._params.items()})
        elif mode == "junction":
            params = dict(
                kind=self.var_j_kind.get(),
                tube_radius=float(self.var_j_radius.get()),
                arm_length=float(self.var_j_arm.get()),
                blend=float(self.var_j_blend.get()),
                anneal_sweeps=int(self.var_anneal.get()),
                place_curvature=bool(self.var_place.get()),
                wall_anchor=1.0 if self.var_anchor.get() else 0.0,
                roughness=float(self.var_roughness.get()),
            )
        elif mode == "network":
            params = dict(
                kind=self.var_net_kind.get(),
                cell=float(self.var_net_cell.get()),
                tube_radius=float(self.var_net_radius.get()),
                blend=float(self.var_net_blend.get()),
                anneal_sweeps=int(self.var_anneal.get()),
                place_curvature=bool(self.var_place.get()),
                wall_anchor=1.0 if self.var_anchor.get() else 0.0,
                roughness=float(self.var_roughness.get()),
            )
        elif mode == "haeckelite":
            params = dict(
                nx=int(self.var_hk_nx.get()),
                ny=int(self.var_hk_ny.get()),
                pattern=self.var_hk_pattern.get(),
                period=int(self.var_hk_period.get()),
                density=float(self.var_hk_density.get()),
            )
        elif mode == "haeckelite tube":
            params = dict(
                nx=int(self.var_ht_nx.get()),
                ny=int(self.var_ht_ny.get()),
                pattern=self.var_ht_pattern.get(),
                roll=self.var_ht_roll.get(),
            )
        elif mode == "toroid":
            params = dict(
                major_radius=float(self.var_tor_major.get()),
                minor_radius=float(self.var_tor_minor.get()),
                anneal_sweeps=int(self.var_anneal.get()),
                place_curvature=bool(self.var_place.get()),
                wall_anchor=1.0 if self.var_anchor.get() else 0.0,
                roughness=float(self.var_roughness.get()),
            )
        elif mode == "superstructure (geodesic)":
            graph = self.var_gd_graph.get()
            params = dict(graph=graph, m=int(self.var_gd_m.get()),
                          freq=int(self.var_gd_freq.get()),
                          rows=int(self.var_gd_rows.get()),
                          window_radius=int(self.var_gd_wr.get()),
                          n=int(self.var_gd_n.get()),
                          tolerance_deg=float(self.var_gd_tol.get()),
                          seed=int(self.var_gd_seed.get()),
                          mirror=bool(self.var_gd_mirror.get()),
                          double=bool(self.var_gd_double.get()))
        elif mode == "superstructure (frame)":
            params = dict(kind=self.var_fr_kind.get(),
                          m=int(self.var_fr_m.get()),
                          rows=int(self.var_fr_rows.get()),
                          class_two=bool(self.var_fr_class2.get()))
        elif mode == "superstructure (Goldberg)":
            m = int(self.var_gb_m.get())
            params = dict(kind=self.var_gb_kind.get(), m=m,
                          n=m if self.var_gb_class2.get()
                          else int(self.var_gb_n.get()))
        elif mode == "nanocone":
            params = dict(
                n_pentagons=int(self.var_nc_pent.get()),
                radius=float(self.var_nc_radius.get()),
                strict=bool(self.var_nc_strict.get()),
            )
        elif mode == "toroid (polyhex)":
            params = dict(
                n=int(self.var_tp_n.get()),
                m=int(self.var_tp_m.get()),
                periods=int(self.var_tp_periods.get()),
            )
        elif mode == "heptanene":
            params = dict(strict=bool(self.var_hp_strict.get()))
        elif mode == "bamboo tube":
            params = dict(
                n=int(self.var_bam_n.get()),
                m=int(self.var_bam_m.get()),
                n_compartments=int(self.var_bam_comp.get()),
                compartment_length=float(self.var_bam_len.get()),
                orientation=self.var_bam_orient.get(),
            )
        elif mode == "bead chain":
            # A spacing of 0 in the box means "use the default", which
            # the builder spells as None; passing 0.0 through would be
            # refused as under the intersect floor.
            spacing = float(self.var_bd_spacing.get())
            params = dict(
                layout=self.var_bd_layout.get(),
                count=int(self.var_bd_count.get()),
                bead_radius=float(self.var_bd_bead.get()),
                neck_radius=float(self.var_bd_neck.get()),
                spacing=spacing if spacing > 0.0 else None,
                arms=int(self.var_bd_arms.get()),
                zigzag_angle=float(self.var_bd_zig_angle.get()),
                zigzag_leg=int(self.var_bd_zig_leg.get()),
                anneal_sweeps=int(self.var_anneal.get()),
                place_curvature=bool(self.var_place.get()),
                wall_anchor=1.0 if self.var_anchor.get() else 0.0,
                roughness=float(self.var_roughness.get()),
            )
        elif mode == "supernetwork":
            params = dict(
                graph=self.var_sn_graph.get(),
                scale=float(self.var_sn_scale.get()),
                tube_radius=float(self.var_sn_radius.get()),
                blend=float(self.var_sn_blend.get()),
                anneal_sweeps=int(self.var_anneal.get()),
                place_curvature=bool(self.var_place.get()),
                wall_anchor=1.0 if self.var_anchor.get() else 0.0,
                roughness=float(self.var_roughness.get()),
                goldberg=int(self.var_sn_goldberg.get()),
            )
        elif mode == "schwarzite":
            params = dict(
                kind=self.var_s_kind.get(),
                cell=float(self.var_s_cell.get()),
                thickness=float(self.var_s_thickness.get()),
                anneal_sweeps=int(self.var_anneal.get()),
                place_curvature=bool(self.var_place.get()),
                wall_anchor=1.0 if self.var_anchor.get() else 0.0,
                roughness=float(self.var_roughness.get()),
                goldberg=int(self.var_s_goldberg.get()),
            )
        elif mode == "coil (relaxed)":
            params = dict(
                coil_radius=float(self.var_coil_radius.get()),
                pitch=float(self.var_coil_pitch.get()),
                turns=float(self.var_coil_turns.get()),
                tube_radius=float(self.var_coil_tube_radius.get()),
                handedness=1 if self.var_coil_hand.get() == "right" else -1,
                taper=float(self.var_coil_taper.get()),
                bond=float(self.var_bond.get()),
                pin_ends=bool(self.var_pin_ends.get()),
                anneal_sweeps=int(self.var_anneal.get()),
                place_curvature=bool(self.var_place.get()),
                wall_anchor=1.0 if self.var_anchor.get() else 0.0,
                roughness=float(self.var_roughness.get()),
            )
        elif mode == "fullerene":
            params = dict(
                freq=int(self.var_cage_freq.get()),
                family=self.var_cage_family.get(),
                bond=float(self.var_bond.get()),
                roughness=float(self.var_roughness.get()),
            )
        elif mode == "nano-onion":
            params = dict(
                n_shells=int(self.var_onion_shells.get()),
                inner_freq=int(self.var_cage_freq.get()),
                family=self.var_cage_family.get(),
                bond=float(self.var_bond.get()),
                roughness=float(self.var_roughness.get()),
            )
        elif mode == "multi-wall":
            params = dict(
                n_shells=int(self.var_mw_shells.get()),
                inner_freq=int(self.var_mw_inner.get()),
                freq_step=int(self.var_mw_step.get()),
                n_body_rings=int(self.var_rings.get()),
                bond=float(self.var_bond.get()),
                roughness=float(self.var_roughness.get()),
            )
        elif mode == "coil (periodic, DFT)":
            sides = int(self.var_coil_sides.get())
            params = dict(
                coil_radius=float(self.var_coil_radius.get()),
                pitch=float(self.var_coil_pitch.get()),
                tube_radius=float(self.var_coil_tube_radius.get()),
                sides=sides if sides >= 3 else None,
                bond=float(self.var_bond.get()),
                handedness=1 if self.var_coil_hand.get() == "right" else -1,
                place_curvature=bool(self.var_place.get()),
                wall_anchor=1.0 if self.var_anchor.get() else 0.0,
            )
        elif mode == "nanotube (open)":
            params = dict(
                n=int(self.var_cnt_n.get()),
                m=int(self.var_cnt_m.get()),
                length=float(self.var_cnt_length.get()),
                bond=float(self.var_bond.get()),
                vacuum=float(self.var_cnt_vacuum.get()),
                roughness=float(self.var_roughness.get()),
                defects=self._current_defects(),
            )
        elif mode == "nanocoil":
            # No length: the helix's arc length sets it, so asking for one
            # as well would be two answers to the same question.
            params = dict(
                n=int(self.var_cnt_n.get()),
                m=int(self.var_cnt_m.get()),
                coil_radius=float(self.var_coil_radius.get()),
                pitch=float(self.var_coil_pitch.get()),
                n_turns=float(self.var_coil_turns.get()),
                bond=float(self.var_bond.get()),
                vacuum=float(self.var_cnt_vacuum.get()),
            )
        elif mode == "nanoribbon":
            params = dict(
                width=int(self.var_rib_width.get()),
                length=int(self.var_rib_length.get()),
                edge=self.var_rib_edge.get(),
                bond=float(self.var_bond.get()),
                vacuum=float(self.var_rib_vacuum.get()),
                passivate=bool(self.var_rib_passivate.get()),
                roughness=float(self.var_roughness.get()),
                defects=self._current_defects(),
                shape=self.var_shape.get(),
                shape_turns=float(self.var_coil_turns.get()),
                waviness=float(self.var_waviness.get()),
                bend_plane=self.var_rib_bend.get(),
                max_strain=float(self.var_max_strain.get()),
            )
        elif mode == "bundle":
            params = dict(
                n_rings_across=int(self.var_bundle_shells.get()),
                freq=int(self.var_freq.get()),
                n_body_rings=int(self.var_rings.get()),
                gap=float(self.var_bundle_gap.get()),
                bond=float(self.var_bond.get()),
                roughness=float(self.var_roughness.get()),
            )
        else:
            shape = self.var_shape.get()
            params = dict(
                n_body_rings=int(self.var_rings.get()),
                freq=int(self.var_freq.get()),
                bond=float(self.var_bond.get()),
                bend_angle=math.radians(float(self.var_bend.get())),
                shape=shape,
                helix_radius=(float(self.var_coil_radius.get())
                              if shape == "helix" else None),
                helix_pitch=float(self.var_coil_pitch.get()),
                helix_turns=float(self.var_coil_turns.get()),
                helix_handedness=1 if self.var_coil_hand.get() == "right" else -1,
                helix_taper=float(self.var_coil_taper.get()),
                roughness=float(self.var_roughness.get()),
                waviness=float(self.var_waviness.get()),
                max_strain=float(self.var_max_strain.get()),
                shape_points=int(self.var_shape_points.get()),
                defects=self._current_defects(),
            )
            # A bend and a swept shape are mutually exclusive in the
            # builder; sending both would raise where the user expects a
            # structure, so the shape wins and the bend is dropped.
            if shape != "straight":
                params["bend_angle"] = 0.0

        return Job(mode=mode, params=params, **common)

    def _hetero_params(self, mode: str) -> dict:
        """Builder arguments for one stacking mode."""
        bottom = self.var_het_bottom.get()
        top = self.var_het_top.get()
        third = self.var_het_third.get()
        if mode == "twisted bilayer":
            return dict(
                layer=bottom,
                top_layer=None if top == "same" else top,
                target_angle=float(self.var_het_angle.get()),
                max_index=int(self.var_het_max_index.get()),
                gap=float(self.var_het_gap.get()),
            )
        layers = [bottom, bottom if top == "same" else top]
        if third != "none":
            layers.append(third)
        return dict(
            layers=layers,
            gap=float(self.var_het_gap.get()),
            nx=int(self.var_het_nx.get()),
            ny=int(self.var_het_ny.get()),
        )

    def _update_het_hint(self) -> None:
        """Show the achieved twist and the mismatch before building.

        Both are things the user cannot choose freely and would otherwise
        discover only from the finished structure: the angle is snapped
        to the commensurate series, and stacking unlike layers strains
        one of them.
        """
        from ..hetero.moire import MAX_MISMATCH, get_layer, nearest_commensurate

        try:
            bottom = get_layer(self.var_het_bottom.get())
            chosen = self.var_het_top.get()
            top = bottom if chosen == "same" else get_layer(chosen)
        except KeyError:
            return
        mismatch = (top.a - bottom.a) / bottom.a
        colour = BAD_RED if abs(mismatch) > MAX_MISMATCH else (
            OK_GREEN if abs(mismatch) < 0.005 else WARN_AMBER)
        note = (f"{bottom.name} a = {bottom.a:.3f} Å, {top.name} "
                f"a = {top.a:.3f} Å → {mismatch:+.2%} mismatch")
        if abs(mismatch) > MAX_MISMATCH:
            note += f". Over the {MAX_MISMATCH:.0%} limit; this will be refused."
        elif mismatch:
            note += ", imposed on the top layer as strain."
        self.lbl_het.config(text=note, foreground=colour)

        if not hasattr(self, "lbl_twist"):
            return
        try:
            wanted = float(self.var_het_angle.get())
            max_index = int(self.var_het_max_index.get())
        except (tk.TclError, ValueError):
            return
        m, n, angle, cells = nearest_commensurate(wanted, max_index)
        atoms = cells * (bottom.n_sites + top.n_sites)
        self.lbl_twist.config(
            text=f"nearest commensurate: {angle:.4f}° at (m,n) = ({m},{n}), "
                 f"{cells} cells per layer → {atoms} atoms. No periodic cell "
                 "exists between these, so the angle is snapped.",
            foreground=WARN_AMBER if atoms > 8000 else MUTED,
        )

    def _tmd_params(self, mode: str) -> dict:
        """Builder arguments for one dichalcogenide mode."""
        material = self.var_tmd_material.get()
        phase = self.var_tmd_phase.get()
        if mode == "TMD layers":
            return dict(
                material=material, phase=phase,
                n_layers=int(self.var_tmd_layers.get()),
                stacking=self.var_tmd_stacking.get(),
                nx=int(self.var_tmd_nx.get()), ny=int(self.var_tmd_ny.get()),
            )
        if mode == "TMD bulk":
            return dict(
                material=material, phase=phase,
                stacking=self.var_tmd_stacking.get(),
                nx=int(self.var_tmd_nx.get()), ny=int(self.var_tmd_ny.get()),
            )
        if mode == "TMD ribbon":
            return dict(
                material=material, phase=phase,
                width=int(self.var_tmd_width.get()),
                length=int(self.var_tmd_length.get()),
                edge=self.var_tmd_edge.get(),
                termination=self.var_tmd_termination.get(),
            )
        if mode == "TMD junction":
            return dict(
                material=material, phase=phase,
                kind=self.var_tmd_j_kind.get(),
                tube_radius=float(self.var_tmd_j_radius.get()),
                arm_length=float(self.var_tmd_j_arm.get()),
                blend=float(self.var_tmd_j_blend.get()),
                parity=self.var_tmd_j_parity.get(),
            )
        if mode == "TMD schwarzite":
            return dict(
                material=material, phase=phase,
                kind=self.var_tmd_sw_kind.get(),
                cell=float(self.var_tmd_sw_cell.get()),
                parity=self.var_tmd_sw_parity.get(),
            )
        if mode == "TMD coil":
            return dict(
                material=material, phase=phase,
                n=int(self.var_tmd_n.get()), m=int(self.var_tmd_m.get()),
                coil_radius=float(self.var_tmd_coil_radius.get()),
                pitch=float(self.var_tmd_coil_pitch.get()),
                turns=float(self.var_tmd_coil_turns.get()),
                handedness=1 if self.var_tmd_coil_hand.get() == "right" else -1,
            )
        return dict(
            material=material, phase=phase,
            n=int(self.var_tmd_n.get()), m=int(self.var_tmd_m.get()),
            length=int(self.var_tmd_length.get()),
        )

    # ---------------------------------------------------------------- build
    def on_build(self) -> None:
        if self._busy:
            return
        try:
            job = self.current_job()
        except (tk.TclError, ValueError) as exc:
            self._show_error("Invalid parameters", str(exc))
            return

        self._busy = True
        self.btn_build.config(state="disabled")
        self.btn_cancel.config(state="normal")
        self.progress.start(12)
        self._clear_error()
        _severity, cost = estimate_cost(job)
        self._set_status(f"Building {job.mode} ({cost})…")
        self._build_started = time.monotonic()
        self._tick_clock()
        try:
            self.worker.submit(job)
        except Exception as exc:  # noqa: BLE001 - reported to the user
            self._finish_build()
            self._show_error("Could not start the build process",
                             f"{exc}\n\n{traceback.format_exc()}")

    def on_cancel(self) -> None:
        """Stop the running build by killing the worker process."""
        if not self._busy:
            return
        degraded = self.worker.degraded
        self.worker.cancel()
        self._finish_build()
        self._set_status(
            "Build detached — the controls are usable again, but this "
            "environment could not start a separate process, so the work "
            "finishes in the background."
            if degraded else "Build cancelled."
        )

    def _finish_build(self, atoms: int | None = None, mode: str = "",
                      failed: bool = False) -> None:
        self._busy = False
        self._task = "build"
        self.progress.stop()
        self.btn_build.config(state="normal")
        self.btn_relax.config(state="normal")
        self.btn_cancel.config(state="disabled")
        if self._clock_job is not None:
            self.root.after_cancel(self._clock_job)
            self._clock_job = None
        elapsed = (time.monotonic() - self._build_started
                   if self._build_started is not None else None)
        self._build_started = None
        if elapsed is None:
            self.lbl_elapsed.config(text="")
            return
        if atoms is not None and mode:
            self._measured[mode] = (atoms, elapsed)
        # "took 1:31" says the same thing whether the structure arrived or
        # the builder refused it, and the elapsed line is what people
        # actually look at when the progress bar stops. A build that
        # failed says so, in red, or the previous structure sitting in the
        # preview reads as the new one.
        self.lbl_elapsed.config(
            text=(f"FAILED after {_clock(elapsed)}" if failed else
                  f"took {_clock(elapsed)}"
                  + (f" for {atoms} atoms" if atoms is not None else "")),
            foreground=BAD_RED if failed else MUTED)

    def _tick_clock(self) -> None:
        """Count up while a build runs, and check it is still running.

        Re-arms itself rather than riding the poll loop, so the reading
        stays smooth even when a poll is busy drawing a finished
        structure.
        """
        if self._build_started is None:
            return
        elapsed = time.monotonic() - self._build_started
        alive = self.worker.is_alive()
        self.lbl_elapsed.config(
            text=f"building… {_clock(elapsed)}"
                 + ("" if alive else "  — the worker process is gone"),
            foreground=MUTED if alive else BAD_RED)
        self._clock_job = self.root.after(250, self._tick_clock)

    def _poll_worker(self) -> None:
        """Collect a finished build, then always re-arm the timer.

        The re-arm is in a ``finally`` and the drawing is wrapped
        separately, because this callback is the only thing keeping the
        window responsive: an exception escaping it skips ``root.after``
        and polling stops for good, leaving the app permanently
        "building" with no way back. A single missing ``info`` key did
        exactly that once.
        """
        try:
            result = self.worker.poll()
            if result is not None:
                _job_id, kind, payload = result
                self._finish_build(
                    atoms=len(payload) if kind == "done" else None,
                    mode=self.var_mode_kind.get() if kind == "done" else "",
                    failed=kind != "done")
                if kind == "done":
                    relaxed = self._task == "relax"
                    self.atoms = payload
                    self.last_saved_stem = None
                    self._remember(payload)
                    try:
                        self._redraw()
                        self._update_info()
                        if relaxed:
                            self._report_relax(payload)
                            self._set_status("Relaxation complete.")
                        else:
                            self._set_status("Build complete.")
                    except Exception:  # noqa: BLE001 - shown, never fatal
                        self._set_status(
                            "Relaxed, but the display failed." if relaxed
                            else "Built, but the display failed.")
                        self._show_error("Display failed",
                                         traceback.format_exc())
                else:
                    self._mark_preview_stale()
                    text, tb = payload
                    if text == WORKER_DIED:
                        self._set_status("Build process died.")
                        self._show_error(
                            "Build process died",
                            "The worker exited without returning a structure. "
                            "If you did not cancel it, this usually means it "
                            "ran out of memory — try fewer atoms.",
                        )
                    elif self._task == "relax":
                        self._set_status(
                            "Relaxation refused — see the message below.")
                        self.lbl_relax.config(text=text, foreground=BAD_RED)
                        self._show_error(text, f"{text}\n\n{tb}")
                    else:
                        self._set_status("Build failed — see the message below.")
                        # The refusal's own sentence first, the traceback
                        # under it. A builder that refuses on purpose --
                        # a coil radius that does not close, a pitch that
                        # does not clear the tube -- says what to do
                        # instead, and leading with the traceback buries
                        # that sentence on the last line of the panel.
                        self._show_error(text, f"{text}\n\n{tb}")
        except Exception:  # noqa: BLE001 - the poll must never die
            self._set_status("Internal error while collecting the build.")
            self._show_error("Internal error", traceback.format_exc())
        finally:
            self.root.after(100, self._poll_worker)

    def on_roll_seed(self) -> None:
        """Pick a fresh random seed and rebuild.

        Defect placement, roughness and the random meander are all seeded,
        so this is the way to see a different sample of the same
        structure rather than a different structure.
        """
        import secrets

        self.var_seed.set(secrets.randbelow(1_000_000))
        self.on_build()

    # -------------------------------------------------------------- history
    def _remember(self, atoms) -> None:
        """Keep the most recent builds so a good one is not lost."""
        label = f"{len(self._history) + 1}. {self.var_mode_kind.get()} " \
                f"({len(atoms)} atoms)"
        self._history.append((label, atoms))
        del self._history[:-12]
        self.cmb_history["values"] = [name for name, _ in self._history]
        self.var_history.set(label)

    def on_restore_history(self) -> None:
        wanted = self.var_history.get()
        for label, atoms in self._history:
            if label == wanted:
                self.atoms = atoms
                self.last_saved_stem = None
                self._redraw()
                self._update_info()
                self._set_status(f"Restored {label}.")
                return

    # -------------------------------------------------------------- presets
    def apply_preset(self, name: str) -> None:
        """Set every parameter a preset names, then rebuild."""
        preset = PRESETS.get(name)
        if not preset:
            return
        self._apply_values(preset)
        self._set_status(f"Applied preset “{name}”.")
        self.on_build()

    def _apply_values(self, values: dict) -> None:
        self._applying_values = True
        for key, value in values.items():
            var = self._params.get(key)
            if var is None:
                continue  # a setting from a newer/older version: ignore it
            try:
                var.set(value)
            except tk.TclError:
                pass
        self._applying_values = False
        # The values just applied *are* the chemistry for this mode, so
        # record it as such rather than letting the next repaint treat
        # them as leftovers from the mode before.
        self._chemistry_mode = self.var_mode_kind.get()
        self._on_mode_change()

    def on_save_settings(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Save parameters", defaultextension=".json",
            filetypes=[("JSON", "*.json"), ("All files", "*.*")],
            initialfile="nanocarbon_params.json",
        )
        if not path:
            return
        data = {key: var.get() for key, var in self._params.items()}
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")
        self._set_status(f"Saved parameters to {Path(path).name}")

    def on_load_settings(self) -> None:
        path = filedialog.askopenfilename(
            title="Load parameters",
            filetypes=[("JSON", "*.json"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            self._show_error("Could not read that file", str(exc))
            return
        self._apply_values(data)
        self._set_status(f"Loaded parameters from {Path(path).name}")

    def on_copy_cli(self) -> None:
        """Put the equivalent ``nanocarbon`` command on the clipboard.

        The bridge from exploring by hand to a reproducible run: the same
        structure, scriptable, and short enough to paste into a methods
        section.
        """
        try:
            command = to_cli(self.current_job())
        except (tk.TclError, ValueError, KeyError) as exc:
            self._show_error("Could not build the command", str(exc))
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(command)
        self._set_status("Command copied to the clipboard.")
        self._show_error("Equivalent command line", command, error=False)

    # -------------------------------------------------------------- preview
    #: Named viewpoints as (elevation, azimuth). Down an axis is how a
    #: tube's cross-section, a sheet's lattice and a coil's pitch are
    #: each read; the isometric one is the default matplotlib opens on.
    VIEWPOINTS: tuple[tuple[str, float, float], ...] = (
        ("+x", 0.0, 0.0), ("+y", 0.0, 90.0), ("+z", 90.0, -90.0),
        ("iso", 22.0, -60.0),
    )

    def _build_view_bar(self, parent: ttk.Frame) -> None:
        """Viewpoints, zoom and the cell, in one row under the canvas."""
        bar = ttk.Frame(parent)
        bar.pack(fill="x", pady=(4, 0))

        ttk.Label(bar, text="view:").pack(side="left")
        for label, elev, azim in self.VIEWPOINTS:
            ttk.Button(bar, text=label, width=4,
                       command=lambda e=elev, a=azim: self._set_view(e, a)
                       ).pack(side="left", padx=1)

        ttk.Label(bar, text="  zoom:").pack(side="left")
        ttk.Button(bar, text="+", width=3,
                   command=lambda: self._zoom(1 / 1.25)).pack(side="left", padx=1)
        ttk.Button(bar, text="−", width=3,
                   command=lambda: self._zoom(1.25)).pack(side="left", padx=1)
        ttk.Button(bar, text="fit", width=4,
                   command=self._zoom_fit).pack(side="left", padx=1)

        # Repetition, GDIS-style: see the structure as the periodic thing
        # it is rather than as one cell floating in space. Only the
        # directions that are actually periodic are offered -- repeating
        # a vacuum direction would stack copies through each other.
        ttk.Label(bar, text="  ×").pack(side="left")
        self.var_repeat = {}
        for axis in "xyz":
            var = tk.IntVar(value=1)
            self.var_repeat[axis] = var
            ttk.Spinbox(bar, from_=1, to=6, width=2, textvariable=var,
                        command=self._redraw).pack(side="left")
        ttk.Button(bar, text="apply ×", width=8,
                   command=self.on_apply_repeat).pack(side="left", padx=(2, 0))

        self.var_show_cell = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="cell", variable=self.var_show_cell,
                        command=self._redraw).pack(side="left", padx=(8, 0))
        ttk.Button(bar, text="to unit cell", width=11,
                   command=self.on_view_unit_cell).pack(side="left", padx=(2, 0))
        # Vacuum per non-periodic side. It has a default and people still
        # need to change it: 10 Å is fine for a tube and thin for a
        # charged or strongly polar slab, and the number is what decides
        # whether the cell converges.
        self.var_cell_vacuum = tk.DoubleVar(value=10.0)
        ttk.Spinbox(bar, from_=4.0, to=30.0, increment=1.0, width=4,
                    textvariable=self.var_cell_vacuum).pack(side="left")
        ttk.Label(bar, text="Å vac").pack(side="left")
        # What comes back flagged periodic. "true" keeps a tube periodic
        # along its axis and a sheet in its plane, which is what they are
        # and what the QE writer reads to pick the k-mesh. "3D" flags all
        # three, for formats with no way to say anything else.
        self.var_cell_mark = tk.StringVar(value="true")
        ttk.Combobox(bar, textvariable=self.var_cell_mark, width=5,
                     state="readonly", values=["true", "3D"]
                     ).pack(side="left", padx=(2, 0))

        ttk.Button(bar, text="save image…", width=11,
                   command=self.on_save_image).pack(side="right")
        ttk.Label(bar, text="drag to rotate", foreground=MUTED,
                  font=("TkDefaultFont", 8)).pack(side="right", padx=(0, 8))

    def _set_view(self, elevation: float, azimuth: float) -> None:
        self.ax.view_init(elev=elevation, azim=azimuth)
        self.canvas.draw_idle()

    def _zoom(self, factor: float) -> None:
        """Scale the three axis ranges about their common centre.

        All three together, and by the same factor: scaling them apart
        would shear the structure, and a 3D axes has no rubber-band box
        to drag anyway.
        """
        self._zoom_scale = max(0.05, min(20.0,
                                         getattr(self, "_zoom_scale", 1.0) * factor))
        self._apply_limits()

    def _zoom_fit(self) -> None:
        self._zoom_scale = 1.0
        self._apply_limits()

    def _apply_limits(self) -> None:
        """Equal-aspect limits about the structure, at the current zoom.

        An unscaled 3D axes stretches a long tube into a blob and makes a
        coil look elliptical, so the span is one number for all three.
        """
        if self.atoms is None:
            return
        pos = self.atoms.get_positions()
        # Frame every drawn copy, not just the first: repeating along z
        # and then seeing only the original cell is the same bug as
        # drawing them and calling it a picture of the structure.
        corners = np.vstack([pos + shift for shift in self._offsets()])
        # Include the drawn edge-bond stubs. They reach up to a cell
        # beyond the atoms, and framing only the atoms cropped them off
        # the view on any structure where they are a large share.
        # Only the stubs drawn for THIS structure: one assigned without a
        # redraw would otherwise be framed by the previous one's stubs,
        # frozen at its size whatever was repeated or replaced.
        extra = getattr(self, "_drawn_extent", None)
        if getattr(self, "_drawn_extent_of", None) is not self.atoms:
            extra = None
        if extra is not None and len(extra):
            corners = np.vstack([corners, extra])
        scale = getattr(self, "_zoom_scale", 1.0)
        span = (float((corners.max(axis=0) - corners.min(axis=0)).max()) / 2.0
                or 1.0) * scale
        mid = (corners.max(axis=0) + corners.min(axis=0)) / 2.0
        self.ax.set_xlim(mid[0] - span, mid[0] + span)
        self.ax.set_ylim(mid[1] - span, mid[1] + span)
        self.ax.set_zlim(mid[2] - span, mid[2] + span)
        # Equal LIMITS are not equal AXES. Matplotlib's 3D box defaults
        # to (4, 4, 3), so a sphere with identical x, y and z ranges
        # still renders flattened along z -- a C60 came out visibly
        # squashed while its bonds measured 1.420-1.420 Å and its angles
        # 108.0-120.0, which is a perfect truncated icosahedron. The
        # structure was right and the picture was lying.
        self.ax.set_box_aspect((1.0, 1.0, 1.0))
        self.canvas.draw_idle()

    def _draw_cell(self) -> None:
        """The periodic box as twelve edges.

        Only the periodic directions are drawn. A 2D sheet's vacuum
        direction has a cell vector because a plane-wave code needs one,
        but drawing it would put a lid on a structure that has none.
        """
        from mpl_toolkits.mplot3d.art3d import Line3DCollection

        cell = np.asarray(self.atoms.cell)
        if not np.any(cell):
            return
        corners = np.array([i * cell[0] + j * cell[1] + k * cell[2]
                            for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        edges = [(a, b) for a in range(8) for b in range(a + 1, 8)
                 if bin(a ^ b).count("1") == 1]
        self.ax.add_collection3d(Line3DCollection(
            [(corners[a] + shift, corners[b] + shift)
             for shift in self._offsets() for a, b in edges],
            colors="#b0b6bd", linewidths=0.8, linestyles=":"))

    def on_view_unit_cell(self) -> None:
        """Make the structure a periodic cell a DFT code will accept.

        This works on whatever is on screen, not on one favoured mode. A
        cage becomes a molecule in a box, a tube keeps its own period
        along the axis and gets vacuum across it, a sheet gets vacuum
        along z, and something already periodic in three directions is
        left alone rather than padded into nonsense.

        What the button adds over the conversion it calls is the verdict:
        a cell whose images are too close is the commonest way a
        first-principles run is quietly wrong, and it is one number.
        """
        if self.atoms is None:
            return
        before = describe_periodicity(self.atoms)
        if before == "3D":
            report = cell_report(self.atoms)
            self.var_show_cell.set(True)
            self._redraw()
            self._set_status(
                f"Already a 3D periodic cell ({report['lengths'][0]:.1f} × "
                f"{report['lengths'][1]:.1f} × {report['lengths'][2]:.1f} Å); "
                "nothing to convert."
            )
            return
        try:
            converted = to_unit_cell(self.atoms,
                                     vacuum=float(self.var_cell_vacuum.get()),
                                     mark=self.var_cell_mark.get())
        except (ValueError, RuntimeError, tk.TclError) as exc:
            self._show_error("Could not convert to a unit cell", str(exc))
            return

        self.atoms = converted
        self.last_saved_stem = None
        report = cell_report(converted)
        self.var_show_cell.set(True)
        self._zoom_fit()
        self._redraw()
        self._update_info()
        lengths = report["lengths"]
        separation = report["image_separation"]
        verdict = (
            "" if separation is None else
            f" Nearest image {separation:.1f} Å — "
            + ("converged." if report["converged"] else
               f"under {MIN_IMAGE_SEPARATION:.0f} Å, so add vacuum before "
               "trusting an energy.")
        )
        # Flagging vacuum as periodic is not a labelling choice: the QE
        # writer picks the k-mesh from pbc, so a cage marked 3D is sampled
        # 2x2x2 across its own vacuum instead of 1x1x1, and a sheet 5x5x2
        # instead of 5x5x1 -- work spent on nothing, and assume_isolated
        # dropped along with it.
        after = describe_periodicity(converted)
        axes = "".join(name for name, on
                       in zip("xyz", converted.get_pbc(), strict=True) if on)
        along = f" along {axes}" if axes and after != "3D" else ""
        warning = ""
        if self.var_cell_mark.get() == "3D" and before != "3D":
            warning = (" Marked 3D although it is not: a k-mesh will be spent "
                       "sampling the vacuum, and assume_isolated is dropped. "
                       "Use «true» unless your format cannot express it.")
        self._set_status(
            f"{before} → {after}{along}: {lengths[0]:.1f} × {lengths[1]:.1f} × "
            f"{lengths[2]:.1f} Å, {len(converted)} atoms.{verdict}{warning}"
        )

    def on_save_image(self) -> None:
        """Save the preview as it stands, viewpoint and all.

        Replacing matplotlib's toolbar took its save button with it, and
        that button was the one part of it that did work on a 3D axes.
        At 200 dpi rather than the screen's 100: this is a working
        snapshot for a notebook or a message, and a figure for a paper
        comes from the export bundle instead.
        """
        if self.atoms is None:
            return
        path = filedialog.asksaveasfilename(
            title="Save the preview", defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")],
            initialfile=f"{self.last_saved_stem or 'structure'}.png",
        )
        if not path:
            return
        try:
            self.figure.savefig(path, dpi=200, bbox_inches="tight")
        except (OSError, ValueError) as exc:
            self._show_error("Could not save the image", str(exc))
            return
        self._set_status(f"Saved {Path(path).name}")


    #: How many size rows the nanoparticle panel offers. The widest shape
    #: in the catalogue (the dumbbell, the star) takes five parameters,
    #: and the rows re-label themselves from the catalogue rather than
    #: being written out per shape -- so a shape added to `SHAPES`
    #: appears here with its own labels and needs no GUI edit at all.
    NP_SIZE_ROWS = 5

    def _build_nanoparticle_panel(self, parent) -> None:
        """Controls for a particle cut out of an imported crystal.

        The one panel in this window whose first input is a **file**, and
        the reason the nanoparticle family exists separately: a path, a
        shape and a centring belong to none of the other panels.

        The size rows are generic on purpose. A sphere takes one number
        and a dumbbell takes four, with different names, so rather than
        twenty-three panels there are five rows that read their labels,
        their defaults and their count out of
        :data:`~nanocarbon_lab.nanoparticle.shapes.SHAPES`. Adding a
        shape to that catalogue makes it appear here, correctly labelled,
        with no change to this file.
        """
        from ..nanoparticle.shapes import SHAPE_GROUPS, SHAPES

        self.frame_np = ttk.LabelFrame(parent, text="Nanoparticle",
                                       padding=8)
        self.frame_np.columnconfigure(0, weight=1)

        ttk.Label(self.frame_np, text="Crystal file (.cif)").grid(
            row=0, column=0, columnspan=2, sticky="w")
        self.var_np_cif = self._var("np_cif", tk.StringVar(value=""))
        entry = ttk.Entry(self.frame_np, textvariable=self.var_np_cif,
                          width=24)
        entry.grid(row=1, column=0, sticky="we")
        ttk.Button(self.frame_np, text="…", width=3,
                   command=self._choose_np_cif).grid(row=1, column=1,
                                                     sticky="e")
        self.var_np_cif.trace_add("write",
                                  lambda *_: self._on_np_cif_change())

        ttk.Label(self.frame_np, text="Shape").grid(row=2, column=0,
                                                    sticky="w",
                                                    pady=(6, 0))
        # Grouped in the dropdown, because the groups mean different
        # things: a round cut exposes whatever facets it happens to, a
        # facetted habit's faces are lattice planes, and a five-fold
        # envelope belongs to a particle that is really twinned.
        ordered = [name for names in SHAPE_GROUPS.values() for name in names]
        self.var_np_shape = self._var("np_shape",
                                      tk.StringVar(value="sphere"))
        ttk.Combobox(self.frame_np, textvariable=self.var_np_shape,
                     values=ordered, state="readonly", width=20).grid(
            row=2, column=1, sticky="e", pady=(6, 0))
        self.var_np_shape.trace_add("write",
                                    lambda *_: self._on_np_shape_change())

        self._np_size_rows = []
        self._np_size_vars = []
        for index in range(self.NP_SIZE_ROWS):
            var = self._var(f"np_size{index}", tk.DoubleVar(value=0.0))
            widgets = self._param(self.frame_np, f"size {index}", var,
                                  1.0, 60.0, 3 + 2 * index,
                                  resolution=0.5, hard_lo=0.1, hard_hi=400.0,
                                  command=self._update_np_hint)
            self._np_size_vars.append(var)
            self._np_size_rows.append(widgets)

        base = 3 + 2 * self.NP_SIZE_ROWS
        self.var_np_hollow = self._var("np_hollow", tk.DoubleVar(value=0.0))
        self._param(self.frame_np, "Hollow wall (Å, 0=solid)",
                    self.var_np_hollow, 0.0, 15.0, base, resolution=0.5,
                    hard_lo=0.0, hard_hi=60.0, command=self._update_np_hint)

        ttk.Label(self.frame_np, text="Centre on").grid(row=base + 2,
                                                         column=0, sticky="w")
        self.var_np_centre = self._var("np_centre",
                                       tk.StringVar(value="cell"))
        self.cmb_np_centre = ttk.Combobox(
            self.frame_np, textvariable=self.var_np_centre,
            values=["cell", "void"], state="readonly", width=12)
        self.cmb_np_centre.grid(row=base + 2, column=1, sticky="e")
        self.var_np_centre.trace_add("write",
                                     lambda *_: self._update_np_hint())

        self.var_np_stoich = self._var("np_stoichiometric",
                                       tk.BooleanVar(value=False))
        ttk.Checkbutton(self.frame_np,
                        text="Trim to stoichiometry",
                        variable=self.var_np_stoich,
                        command=self._update_np_hint).grid(
            row=base + 3, column=0, columnspan=2, sticky="w", pady=(4, 0))

        self.var_np_shells = self._var("np_shells", tk.IntVar(value=0))
        self._param(self.frame_np, "Graphitic shells", self.var_np_shells,
                    0, 4, base + 4, integer=True, hard_lo=0, hard_hi=8,
                    command=self._update_np_hint)
        self.var_np_gap = self._var("np_gap", tk.DoubleVar(value=3.35))
        self._param(self.frame_np, "Core–shell gap (Å)", self.var_np_gap,
                    2.0, 5.0, base + 6, resolution=0.05, hard_lo=1.8,
                    hard_hi=10.0, command=self._update_np_hint)
        self.var_np_interlayer = self._var("np_interlayer",
                                           tk.DoubleVar(value=3.35))
        self._param(self.frame_np, "Shell spacing (Å)",
                    self.var_np_interlayer, 3.0, 4.0, base + 8,
                    resolution=0.05, hard_lo=2.0, hard_hi=10.0,
                    command=self._update_np_hint)

        # The coating's QUALITY knobs. They were reachable only from
        # Python, and the first of them is the one that decides what a
        # coated particle comes out as: the anchor holds the wall on
        # its own envelope, which is what makes it look like graphene
        # and what pushes its bonds out of the sp2 range. Measured on
        # an 85 x 9.4 Å rod: anchor 0 gives 1.523 Å bonds and a 0.580 Å
        # rough wall, anchor 3 gives 0.335 Å roughness and 1.656 Å
        # bonds, which the quality gate calls broken. A figure may well
        # want the second; a structure for DFT never does. The grid, by
        # contrast, changes nothing -- 128 and 160 give the same worst
        # bond to the hundredth -- so it is here to be left alone.
        self.var_np_anchor = self._var("np_anchor", tk.DoubleVar(value=0.0))
        self._param(self.frame_np, "Wall anchor", self.var_np_anchor,
                    0.0, 4.0, base + 10, resolution=0.5, hard_lo=0.0,
                    hard_hi=10.0, command=self._update_np_hint)
        self.var_np_grid = self._var("np_grid", tk.IntVar(value=96))
        self._param(self.frame_np, "Mesh grid", self.var_np_grid,
                    48, 160, base + 12, integer=True, hard_lo=24,
                    hard_hi=256, command=self._update_np_hint)
        self.var_np_remesh = self._var("np_remesh", tk.IntVar(value=25))
        self._param(self.frame_np, "Remesh rounds", self.var_np_remesh,
                    5, 100, base + 14, integer=True, hard_lo=0,
                    hard_hi=400)
        self.var_np_relax = self._var("np_relax", tk.IntVar(value=3000))
        self._param(self.frame_np, "Relax steps", self.var_np_relax,
                    500, 12000, base + 16, integer=True, hard_lo=0,
                    hard_hi=100000)
        self.var_np_anneal = self._var("np_anneal", tk.IntVar(value=0))
        self._param(self.frame_np, "Anneal sweeps", self.var_np_anneal,
                    0, 80, base + 18, integer=True, hard_lo=0,
                    hard_hi=400, command=self._update_np_hint)

        self.lbl_np = ttk.Label(self.frame_np, text="", foreground=MUTED,
                                font=("TkDefaultFont", 8), wraplength=230,
                                justify="left")
        self.lbl_np.grid(row=base + 20, column=0, columnspan=2, sticky="w",
                         pady=(4, 0))
        self._np_shape_catalogue = SHAPES
        self._apply_np_shape_defaults()

    def _choose_np_cif(self) -> None:
        """Pick the crystal file."""
        path = filedialog.askopenfilename(
            title="Crystal to cut a nanoparticle out of",
            filetypes=[("Crystal files", "*.cif *.cell *.vasp *.xsf *.pdb"),
                       ("CIF", "*.cif"), ("All files", "*.*")])
        if path:
            self.var_np_cif.set(path)

    def _on_np_cif_change(self) -> None:
        """Read the chosen crystal and offer its elements as centres."""
        self._update_np_centres()
        self._update_np_hint()
        self._schedule_estimate()

    def _update_np_centres(self) -> None:
        """Offer ``atom:X`` for every element the chosen crystal holds.

        Which element the particle is centred on decides, for a compound,
        whether it comes out cation- or anion-rich and therefore whether
        it is charged. Reading the elements out of the file means the
        choice is offered rather than having to be typed.
        """
        choices = ["cell", "void"]
        path = self.var_np_cif.get().strip()
        if path:
            try:
                from ..nanoparticle.crystal import read_crystal

                crystal, _ = read_crystal(path)
                choices += [f"atom:{symbol}" for symbol
                            in sorted(set(crystal.get_chemical_symbols()))]
            except Exception:                   # noqa: BLE001 - a hint
                pass
        self.cmb_np_centre.configure(values=choices)
        if self.var_np_centre.get() not in choices:
            self.var_np_centre.set("cell")

    def _on_np_shape_change(self) -> None:
        """Re-label the size rows for the newly chosen shape."""
        self._apply_np_shape_defaults()
        self._update_np_hint()
        self._schedule_estimate()

    def _apply_np_shape_defaults(self) -> None:
        """Label, default and show exactly the rows this shape needs.

        ``sides`` and ``directions`` are skipped rather than shown: the
        first is an integer count and the second a Miller family written
        as text, and neither belongs on a length slider. They keep their
        catalogue defaults, which the command line can override.
        """
        spec = self._np_shape_catalogue.get(self.var_np_shape.get())
        params = dict(spec["params"]) if spec else {}
        numeric = [(name, value) for name, value in params.items()
                   if isinstance(value, (int, float))
                   and not isinstance(value, bool) and name != "sides"]
        self._applying_values = True
        try:
            for index, (caption, _entry, scale) in enumerate(
                    self._np_size_rows):
                if index < len(numeric):
                    name, value = numeric[index]
                    caption.configure(
                        text=name.replace("_", " ").capitalize() + " (Å)")
                    self._np_size_vars[index].set(float(value))
                    caption.grid()
                    _entry.grid()
                    scale.grid()
                else:
                    caption.grid_remove()
                    _entry.grid_remove()
                    scale.grid_remove()
        finally:
            self._applying_values = False
        self._np_numeric_names = [name for name, _ in numeric]

    def _np_shape_params(self) -> dict:
        """The shape parameters the visible rows describe."""
        return {name: float(self._np_size_vars[index].get())
                for index, name in enumerate(
                    getattr(self, "_np_numeric_names", []))}

    def _np_params(self) -> dict:
        """Builder arguments for the nanoparticle mode."""
        return dict(
            cif=self.var_np_cif.get().strip(),
            shape=self.var_np_shape.get(),
            shape_params=self._np_shape_params(),
            hollow=float(self.var_np_hollow.get()),
            centre=self.var_np_centre.get(),
            stoichiometric=bool(self.var_np_stoich.get()),
            shells=int(self.var_np_shells.get()),
            gap=float(self.var_np_gap.get()),
            interlayer=float(self.var_np_interlayer.get()),
            # Forwarded into graphitic_coat through **coat_options.
            wall_anchor=float(self.var_np_anchor.get()),
            grid_resolution=int(self.var_np_grid.get()),
            remesh_iterations=int(self.var_np_remesh.get()),
            relax_iterations=int(self.var_np_relax.get()),
            anneal_sweeps=int(self.var_np_anneal.get()),
        )

    def _update_np_hint(self) -> None:
        """Say what the current settings will and will not give."""
        if not hasattr(self, "lbl_np"):          # pragma: no cover - startup
            return
        path = self.var_np_cif.get().strip()
        if not path:
            self.lbl_np.configure(
                text="Pick a .cif to cut. It has to be a periodic crystal: "
                     "a molecule has no lattice to repeat.")
            return
        lines = []
        try:
            from ..nanoparticle.crystal import read_crystal

            _, report = read_crystal(path)
            lines.append(f"{report.formula}, {report.lattice_system}, "
                         f"rho {report.density:.2f} g/cm³.")
            if report.warnings:
                lines.append("! " + report.warnings[0])
        except Exception as error:               # noqa: BLE001 - a hint
            self.lbl_np.configure(text=f"Cannot read that file: {error}")
            return
        shells = int(self.var_np_shells.get())
        if shells:
            gap = float(self.var_np_gap.get())
            lines.append(
                f"{shells} graphitic shell(s) at {gap:.2f} Å. 3.35 Å is "
                "graphite's spacing and a van der Waals contact; Fe, Co, "
                "Ni and the other carbide formers chemisorb near 2.1 Å, "
                "which is a different interface.")
            lines.append("The dopant and the groups go on the SHELL. The "
                         "core is never substituted.")
            anchor = float(self.var_np_anchor.get())
            if anchor > 0:
                lines.append(
                    f"Wall anchor {anchor:g}: the wall is held on its own "
                    "envelope, so it looks like graphene and its bonds "
                    "leave the sp2 range. Measured on a rod, anchor 3 "
                    "gives a 42% smoother wall and a worst bond of "
                    "1.66 Å against a 1.55 ceiling — an ILLUSTRATION, "
                    "not a structure to relax or hand to DFT.")
            else:
                lines.append(
                    "Wall anchor 0: free relaxation, so the bonds stay "
                    "sp2 and the wall ripples (0.58 Å RMS on a rod). "
                    "This is the one that is still a structure.")
            if int(self.var_np_anneal.get()):
                lines.append(
                    "Annealing flips rings toward hexagons and roughens "
                    "the wall; 40 sweeps bought 2% on a rod. Judge it by "
                    "the wall, not by the ring census.")
        else:
            lines.append("No shells: the bare core. The dopant and graft "
                         "controls have nothing to act on.")
        if float(self.var_np_hollow.get()) > 0:
            lines.append("Hollow: a cage, so almost all surface by design.")
        self.lbl_np.configure(text=" ".join(lines))


    def _build_preview(self, parent: ttk.Frame) -> None:
        self.figure = Figure(figsize=(6, 5), dpi=100)
        self.ax = self.figure.add_subplot(111, projection="3d")
        self.canvas = FigureCanvasTkAgg(self.figure, master=parent)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        # Matplotlib's own toolbar is built for 2D. On a 3D axes its
        # magnifier and its pan cross do not mean what their icons say,
        # and it has no rotate button at all -- because rotation is the
        # drag gesture, which is exactly what makes the toolbar look
        # like it is missing one. So: the canonical viewpoints, a zoom
        # that changes the limits rather than rubber-banding a box, and
        # the drag gesture written down where it can be read.
        self._build_view_bar(parent)

        bar = ttk.Frame(parent)
        bar.pack(fill="x", pady=(6, 0))
        self.var_show_bonds = tk.BooleanVar(value=True)
        # Element, not ring, by default. Ring colouring is the more
        # informative view once there is curvature to look at, but a
        # pristine tube is all hexagons, so it painted every atom the one
        # hexagon colour and the viewer looked broken -- and a doped tube
        # gave no hint that the dopant was there at all.
        # NOT `var_colour_by`: the render panel owns that name, is built
        # after this one, and its assignment silently replaced this
        # object. The combobox below kept its reference to the StringVar
        # created here, so clicking it still updated *something* -- while
        # `_atom_colours` read the render panel's variable, whose value is
        # "(style default)". That is neither "ring" nor "element", so
        # every atom fell through to PLAIN_ATOM_COLOUR, which is the same
        # hex as RING_COLOURS[6]. The picture therefore looked exactly
        # like correct ring colouring on an all-hexagon structure, and the
        # control did nothing at all.
        self.var_preview_colour = tk.StringVar(value="element")
        ttk.Checkbutton(bar, text="Bonds", variable=self.var_show_bonds,
                        command=self._redraw).pack(side="left")
        # A bond that leaves through one face and returns through the
        # opposite one is 1.42 Å long and is DRAWN, unless this is off, as
        # the short stub it is -- see _redraw. The switch is here because
        # even a stub is clutter on a structure whose surface is mostly
        # boundary: a gyroid cell has 131 of them.
        self.var_show_wrapped = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="edge bonds", variable=self.var_show_wrapped,
                        command=self._redraw).pack(side="left")
        # Colouring ATOMS by ring cannot answer "where are the pentagons"
        # on a closed cage, and C60 is the proof: every one of its 60
        # atoms belongs to exactly one pentagon, so every atom takes the
        # pentagon colour and the picture says "all pentagons" about a
        # structure that is 12 pentagons and 20 hexagons. Filling the
        # RINGS is the only view that separates them.
        self.var_ring_faces = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="ring faces", variable=self.var_ring_faces,
                        command=self._redraw).pack(side="left")
        ttk.Label(bar, text="  colour:").pack(side="left")
        ttk.Combobox(bar, textvariable=self.var_preview_colour, width=8,
                     state="readonly", values=["element", "ring", "plain"]
                     ).pack(side="left", padx=(2, 0))
        self.var_preview_colour.trace_add("write", lambda *_: self._redraw())

        # Ring filters. Hiding the hexagons is the fastest way to see where
        # the curvature actually went -- on a junction or a coil the 5s and
        # 7s are a handful of atoms buried in thousands.
        ttk.Label(bar, text="  show:").pack(side="left")
        self.var_ring_filter = {}
        for size in (5, 6, 7, 8):
            var = tk.BooleanVar(value=True)
            self.var_ring_filter[size] = var
            ttk.Checkbutton(bar, text=str(size), variable=var,
                            command=self._redraw).pack(side="left")
        self.lbl_preview = ttk.Label(bar, text="", foreground=MUTED,
                                     font=("TkDefaultFont", 8))
        self.lbl_preview.pack(side="right")

    def _ring_of_atom(self) -> list[int]:
        """Most informative ring size each atom belongs to."""
        n = len(self.atoms)
        best = [6] * n
        priority = {5: 3, 7: 2, 8: 1, 6: 0}
        for ring in self.atoms.info.get("rings", []):
            size = len(ring)
            for a in ring:
                if priority.get(size, 0) > priority.get(best[a], 0):
                    best[a] = size
        return best

    def _atom_colours(self, ring_of: list[int]) -> list[str]:
        """One colour per atom, by whichever scheme is selected.

        ``element`` answers "what is this made of", which is the question
        a doped or grafted structure raises; ``ring`` answers "where did
        the curvature go", which is the question a coil or a junction
        raises. Neither subsumes the other, so both are offered rather
        than one being picked for the user.
        """
        mode = self.var_preview_colour.get()
        if mode == "ring":
            return [RING_COLOURS.get(s, RING_COLOURS[6]) for s in ring_of]
        if mode == "element" and self.atoms is not None:
            return [ELEMENT_COLOURS.get(symbol, UNKNOWN_ELEMENT_COLOUR)
                    for symbol in self.atoms.get_chemical_symbols()]
        return [PLAIN_ATOM_COLOUR] * len(ring_of)

    def _bond_shifts(self) -> np.ndarray:
        """Which cell each bond's far atom is in, cached per structure.

        Three milliseconds for the 2253 bonds of a gyroid cell, which is
        cheap once and wasteful on every drag of the view, so it is kept
        until the structure itself is replaced.
        """
        from ..utils.geometry import bond_shifts

        bonds = self.atoms.info.get("bonds", [])
        if self._shifts_for is not self.atoms or len(self._shifts) != len(bonds):
            self._shifts = bond_shifts(self.atoms, bonds)
            self._shifts_for = self.atoms
        return self._shifts

    def _repeat_counts(self) -> tuple[int, int, int]:
        """How many copies along each axis, ignoring aperiodic ones.

        Repeating a direction that carries vacuum rather than a lattice
        vector stacks copies straight through the structure, so the
        request is silently clamped to 1 there rather than obeyed.
        """
        pbc = self.atoms.get_pbc() if self.atoms is not None else (False,) * 3
        cell = np.asarray(self.atoms.cell) if self.atoms is not None else np.zeros((3, 3))
        counts = []
        for index, axis in enumerate("xyz"):
            wanted = max(1, int(self.var_repeat[axis].get()))
            usable = bool(pbc[index]) and float(np.linalg.norm(cell[index])) > 1e-6
            counts.append(wanted if usable else 1)
        return tuple(counts)

    def _offsets(self) -> list[np.ndarray]:
        """Translation of each drawn copy, the identity one first."""
        cell = np.asarray(self.atoms.cell)
        nx, ny, nz = self._repeat_counts()
        return [i * cell[0] + j * cell[1] + k * cell[2]
                for i in range(nx) for j in range(ny) for k in range(nz)]

    def on_apply_repeat(self) -> None:
        """Make the repetition real, so it can be exported and analysed.

        Drawing copies is a picture; this replaces the structure with the
        supercell, which is what a calculation would need.

        Through :func:`~nanocarbon_lab.cell.supercell` rather than ASE's
        ``repeat``, because ``repeat`` copies ``info`` verbatim: the
        supercell kept the bond list, ring list and ring census of one
        cell. The preview then drew bonds on the first copy only, the
        JSON bundle exported a connectivity covering an eighth of the
        atoms, and the Euler check called a sound 2×2×2 gyroid broken.
        The atom count looked right throughout, which is what made it
        worth doing properly.
        """
        if self.atoms is None:
            return
        counts = self._repeat_counts()
        if counts == (1, 1, 1):
            self._set_status("Nothing to repeat: no periodic direction is set "
                             "above one.")
            return
        try:
            self.atoms = supercell(self.atoms, counts)
        except ValueError as exc:
            self._show_error("Could not build the supercell", str(exc))
            return
        self.last_saved_stem = None
        for axis in "xyz":
            self.var_repeat[axis].set(1)
        self._history.append(
            (f"{len(self._history) + 1}. {counts[0]}×{counts[1]}×{counts[2]} "
             f"supercell ({len(self.atoms)} atoms)", self.atoms))
        del self._history[:-12]
        self.cmb_history["values"] = [name for name, _ in self._history]
        self.var_history.set(self.cmb_history["values"][-1])
        self._zoom_fit()
        self._redraw()
        self._update_info()
        self._set_status(
            f"Supercell {counts[0]}×{counts[1]}×{counts[2]}: "
            f"{len(self.atoms)} atoms. Every export button now writes this."
        )

    #: Rings wider than this are not drawn as faces. A ring whose atoms
    #: straddle the periodic boundary comes back from the ring finder as
    #: a correct list of atoms with coordinates on opposite sides of the
    #: cell, and joining those in order draws a polygon across the whole
    #: structure. A real ring of at most eight sp2 carbons never spans
    #: more than about 5 Å.
    MAX_RING_SPAN = 6.0

    def _draw_ring_faces(self, pos, offsets, keep) -> str:
        """Fill each ring, coloured by its size.

        This is the view that answers the question the ring colours were
        meant to answer and cannot: which rings are the pentagons. The
        atom colouring assigns each ATOM one ring size, and on a closed
        cage every atom is in a pentagon, so it says nothing.

        Hexagons are drawn faintly and everything else strongly, because
        the hexagons are the background and the 5s, 7s and 8s are the
        subject -- that is also why the ring filters exist.
        """
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        rings = self.atoms.info.get("rings", [])
        if not rings:
            return "no ring list — nothing to fill"

        polys, colours, dropped = [], [], 0
        for ring in rings:
            size = len(ring)
            if size in self.var_ring_filter and not self.var_ring_filter[size].get():
                continue
            if not all(keep[a] for a in ring):
                continue
            corners = pos[list(ring)]
            if float(np.ptp(corners, axis=0).max()) > self.MAX_RING_SPAN:
                dropped += 1
                continue
            for shift in offsets:
                polys.append(corners + shift)
                colours.append(RING_COLOURS.get(size, RING_COLOURS[6]))
        if not polys:
            return "no rings to fill at this filter"
        if len(polys) > PREVIEW_RING_FACE_LIMIT:
            stride = len(polys) // PREVIEW_RING_FACE_LIMIT + 1
            polys, colours = polys[::stride], colours[::stride]
        alphas = [0.18 if c == RING_COLOURS[6] else 0.55 for c in colours]
        collection = Poly3DCollection(
            polys, facecolors=colours, edgecolors="none")
        collection.set_alpha(None)
        collection.set_facecolor([
            (*_to_rgb(c), a) for c, a in zip(colours, alphas, strict=True)])
        self.ax.add_collection3d(collection)
        return (f"{dropped} rings cross the cell and are not filled"
                if dropped else "")

    def _redraw(self) -> None:
        if self.atoms is None:
            return
        pos = self.atoms.get_positions()
        offsets = self._offsets()
        ring_of = self._ring_of_atom()
        keep = np.array([bool(self.var_ring_filter[s].get())
                         if s in self.var_ring_filter else True
                         for s in ring_of])
        self.ax.clear()
        self._drawn_extent = None              # set again only if stubs are drawn

        note = ""
        if self.var_ring_faces.get():
            note = self._draw_ring_faces(pos, offsets, keep) or note

        if self.var_show_bonds.get():
            from mpl_toolkits.mplot3d.art3d import Line3DCollection

            # Every bond as the SHORT vector it is. A bond list built
            # under the minimum image convention names the pair and not
            # the cell the far atom is in, so drawing it from raw
            # coordinates gives a line straight across the structure --
            # 46 Å on the 1502-atom gyroid, 131 times over. Those lines
            # were the noise; they were never the bonds.
            cell = np.asarray(self.atoms.cell)
            shifts = self._bond_shifts()
            show_wrapped = self.var_show_wrapped.get()
            bonds, hidden = [], 0
            for index, (a, b) in enumerate(self.atoms.info.get("bonds", [])):
                if not (keep[a] and keep[b]):
                    continue
                crosses = bool(shifts[index].any())
                if crosses and not show_wrapped:
                    hidden += 1
                    continue
                bonds.append((pos[a], pos[b] - shifts[index] @ cell
                              if crosses else pos[b]))
            if len(bonds) > PREVIEW_BOND_LIMIT:
                stride = len(bonds) // PREVIEW_BOND_LIMIT + 1
                bonds = bonds[::stride]
                note = f"showing 1 bond in {stride}"
            if hidden:
                note = ", ".join(filter(None, [note, f"{hidden} edge bonds hidden"]))
            # A structure whose cell is barely bigger than its bonds has
            # a large share of them crossing, and each is drawn as a stub
            # reaching a full cell OUTSIDE the cluster. Heptanene is the
            # extreme: 29 of its 84 bonds cross a 6.2 Å cell, so the
            # stubs reach twice as far as the structure and the picture
            # is mostly stubs. Saying the share is the difference
            # between a confusing image and an explained one.
            elif show_wrapped:
                crossing = int(sum(1 for row in shifts if row.any()))
                total = max(1, len(shifts))
                if crossing / total > 0.2:
                    note = ", ".join(filter(None, [
                        note,
                        f"{100 * crossing / total:.0f}% of bonds cross the "
                        "cell — untick 'edge bonds' for a clearer view"]))
            segs = [(start + shift, end + shift)
                    for shift in offsets for start, end in bonds]
            self._drawn_extent = (
                np.array([p for seg in segs for p in seg])
                if segs else None)
            self._drawn_extent_of = self.atoms
            if segs:
                self.ax.add_collection3d(
                    Line3DCollection(segs, colors="#9aa3ad", linewidths=0.7)
                )

        shown = np.flatnonzero(keep)
        if shown.size:
            colours = self._atom_colours(ring_of)
            drawn = [colours[i] for i in shown]
            for shift in offsets:
                self.ax.scatter(
                    pos[shown, 0] + shift[0], pos[shown, 1] + shift[1],
                    pos[shown, 2] + shift[2],
                    c=drawn, s=16, depthshade=True,
                )
        hidden = len(pos) - shown.size
        self.lbl_preview.config(
            text=", ".join(filter(None, [
                f"{shown.size} of {len(pos)} atoms" if hidden else f"{len(pos)} atoms",
                note,
            ]))
        )

        if self.var_show_cell.get():
            self._draw_cell()

        self._apply_limits()
        self.ax.set_axis_off()
        self.figure.tight_layout()
        self.canvas.draw_idle()

    # ------------------------------------------------------------- readouts
    def on_analyse_file(self):
        """Read a structure someone else made, and say what it is.

        The report goes where a build's readout goes, because it answers
        the same question -- and the structure is loaded as the current
        one, so every other button (export, unit cell, render, grafting)
        applies to it as it would to something built here. A file from
        another code is a first-class structure, not a read-only guest.
        """
        from ..analyse import (
            analyse,
            attach_inferred_graph,
            format_report,
            read_structure,
        )

        path = filedialog.askopenfilename(
            title="Open a structure file",
            filetypes=[("Structures", "*.xyz *.extxyz *.cif *.xtl *.pdb *.vasp "
                                      "*.traj *.cube *.gen *.json"),
                       ("All files", "*.*")])
        if not path:
            return None

        try:
            atoms = read_structure(path)
            # Analyse FIRST, then annotate: `_recorded` reads `info`, so
            # attaching the inferred graph beforehand would make the
            # report claim the file supplied it.
            result = analyse(atoms)
            # An imported file has no sidecar, so no bonds and no rings.
            # Without this the preview draws a point cloud and ring
            # colouring has nothing to read, while the panel beside it
            # shows a full census -- the report right, the structure
            # empty. Flagged as inferred, never as recorded.
            attach_inferred_graph(atoms)
        except ValueError as exc:
            self._show_error("Could not read that file", str(exc))
            self.lbl_analyse.config(text=str(exc), foreground=BAD_RED)
            return None

        self.atoms = atoms
        self.last_saved_stem = None
        self._history.append((f"{len(self._history) + 1}. {Path(path).name} "
                              f"({len(atoms)} atoms)", atoms))
        del self._history[:-12]
        self.cmb_history["values"] = [name for name, _ in self._history]
        self.var_history.set(self.cmb_history["values"][-1])
        self._redraw()

        self.txt_info.configure(state="normal")
        self.txt_info.delete("1.0", "end")
        self.txt_info.insert("1.0", format_report(result, Path(path).name))
        self.txt_info.configure(state="disabled")

        shape = result["inferred"]["shape"]
        verdict = result["verdict"]
        colour = OK_GREEN if result["validation"]["ok"] else BAD_RED
        self.lbl_analyse.config(
            text=f"{shape['dimensionality']}D {shape['shape']}, "
                 f"{len(atoms)} atoms — {str(verdict['verdict']).upper()}. "
                 + ("Rings read from the file."
                    if result["inferred"]["rings_are_recorded"]
                    else f"Rings inferred by "
                         f"{result['inferred']['rings']['method']}."),
            foreground=colour)
        self._set_status(f"Analysed {Path(path).name}.")
        return result

    def _build_relax_panel(self, parent: ttk.Frame) -> None:
        """Clean the current structure's geometry, or ask a real code to.

        It sits under "Analyse a file" because that is where a structure
        from somewhere else arrives, and an imported structure is the
        main thing that needs this -- but it acts on whatever is current,
        built here or not.

        The relaxation goes through the same worker process a build does.
        That is not symmetry for its own sake: the valence field spends a
        minute inside L-BFGS on tens of thousands of atoms and checks no
        cancel flag, so running it on the Tk thread would freeze the
        window for exactly as long, with Cancel dead.
        """
        rlx = ttk.LabelFrame(parent, text="Relax geometry", padding=8)
        rlx.pack(fill="x", pady=(8, 0))
        self.btn_relax = ttk.Button(rlx, text="Relax the current structure",
                                    command=self.on_relax)
        self.btn_relax.pack(fill="x", ipady=3)
        ttk.Label(rlx, text="Valence force field: bond, a real angle term and "
                            "non-bonded repulsion. Seconds to a minute, and "
                            "the topology is FROZEN — it moves atoms and "
                            "cannot change a ring census. It also cannot say "
                            "which of two structures is more stable; for that "
                            "use the button below.",
                  foreground=MUTED, font=("TkDefaultFont", 8), wraplength=260,
                  justify="left").pack(anchor="w", pady=(4, 0))
        row = ttk.Frame(rlx)
        row.pack(fill="x", pady=(4, 0))
        ttk.Label(row, text="Bond (Å)").pack(side="left")
        self.var_relax_bond = tk.DoubleVar(value=1.42)
        ttk.Spinbox(row, from_=1.0, to=3.0, increment=0.01, width=7,
                    textvariable=self.var_relax_bond).pack(side="left",
                                                           padx=(6, 0))
        ttk.Button(rlx, text="Ask an external code instead…",
                   command=self.on_relax_request).pack(fill="x", pady=(6, 0),
                                                       ipady=3)
        ttk.Label(rlx, text="Writes a nanocarbon-dft/1 request folder for "
                            "DFTB+ or a DFT code. It writes the request only; "
                            "running it is a job for the machine that has the "
                            "code.",
                  foreground=MUTED, font=("TkDefaultFont", 8), wraplength=260,
                  justify="left").pack(anchor="w", pady=(4, 0))
        self.lbl_relax = ttk.Label(rlx, text="", foreground=MUTED,
                                   font=("TkDefaultFont", 8), wraplength=260,
                                   justify="left")
        self.lbl_relax.pack(anchor="w", pady=(4, 0))

    def on_relax(self) -> None:
        """Send the current structure to the worker for a valence relax."""
        if self._busy or self.atoms is None:
            return
        try:
            bond = float(self.var_relax_bond.get())
        except (tk.TclError, ValueError) as exc:
            self._show_error("Invalid bond length", str(exc))
            return

        self._busy = True
        self._task = "relax"
        self.btn_build.config(state="disabled")
        self.btn_relax.config(state="disabled")
        self.btn_cancel.config(state="normal")
        self.progress.start(12)
        self._clear_error()
        self._set_status(f"Relaxing {len(self.atoms)} atoms…")
        self._build_started = time.monotonic()
        self._tick_clock()
        try:
            self.worker.submit_relax(self.atoms, equilibrium=bond)
        except Exception as exc:  # noqa: BLE001 - reported to the user
            self._finish_build()
            self._show_error("Could not start the relaxation",
                             f"{exc}\n\n{traceback.format_exc()}")

    def _report_relax(self, atoms) -> None:
        """Put the before/after numbers where the build readout goes."""
        report = atoms.info.get("valence_relax")
        if not report:
            self.lbl_relax.config(text="Relaxed, but the structure carried no "
                                       "report — nothing to compare.",
                                  foreground=MUTED)
            return
        before, after = report["before"], report["after"]
        worst = max(abs(after["bond_min"] - report["equilibrium"]),
                    abs(after["bond_max"] - report["equilibrium"]))
        # Green on what this relaxer can actually promise -- sp2 bond
        # lengths and no overlaps -- and red when a wall is still folded
        # or two atoms still sit on each other, because then the answer
        # is an external code and not another pass of this.
        good = worst < 0.08 and after["n_close_contacts"] == 0
        self.lbl_relax.config(
            text=(f"bonds {before['bond_min']:.3f}–{before['bond_max']:.3f} → "
                  f"{after['bond_min']:.3f}–{after['bond_max']:.3f} Å,  "
                  f"angles {before['angle_min']:.0f}–{before['angle_max']:.0f} "
                  f"→ {after['angle_min']:.0f}–{after['angle_max']:.0f}°,  "
                  f"contacts {before['n_close_contacts']} → "
                  f"{after['n_close_contacts']},  largest move "
                  f"{report['largest_move']:.2f} Å"
                  + ("".join(f"\n⚠ {w}" for w in report["warnings"]))),
            foreground=OK_GREEN if good and not report["warnings"] else (
                MUTED if good else BAD_RED))

    def on_relax_request(self) -> None:
        """Write a nanocarbon-dft/1 folder for the current structure."""
        if self.atoms is None:
            return
        from ..exports import write_relaxation_request

        folder = filedialog.askdirectory(
            title="Empty folder for the relaxation request")
        if not folder:
            return
        try:
            written = write_relaxation_request(
                self.atoms, folder,
                reason="Written from the nanocarbon_lab window: the valence "
                       "force field cleans geometry but prices no energy.")
        except ValueError as exc:
            self._show_error("Could not write the request", str(exc))
            self.lbl_relax.config(text=str(exc), foreground=BAD_RED)
            return
        self.lbl_relax.config(
            text=f"Wrote {written.name}/solicitud.json for "
                 f"{len(self.atoms)} atoms. The Slater-Koster path is not "
                 f"set — add `skf_dir` to its `ajustes` on the machine that "
                 f"runs it.",
            foreground=MUTED)
        self._set_status(f"Relaxation request written to {written}.")

    def _build_actions(self, parent: ttk.Frame) -> None:
        info = ttk.LabelFrame(parent, text="Structure", padding=8)
        info.pack(fill="x")
        self.txt_info = tk.Text(info, height=15, width=34, wrap="word",
                                font=("TkFixedFont", 9), relief="flat",
                                background=self.root.cget("background"))
        self.txt_info.pack(fill="x")
        self.txt_info.configure(state="disabled")

        hist = ttk.LabelFrame(parent, text="Session history", padding=8)
        hist.pack(fill="x", pady=(8, 0))
        self.var_history = tk.StringVar()
        self.cmb_history = ttk.Combobox(hist, textvariable=self.var_history,
                                        values=[], state="readonly")
        self.cmb_history.pack(fill="x")
        self.cmb_history.bind("<<ComboboxSelected>>",
                              lambda _e: self.on_restore_history())
        ttk.Label(hist, text="Every build this session; pick one to bring it "
                             "back into the preview.",
                  foreground=MUTED, font=("TkDefaultFont", 8), wraplength=260,
                  justify="left").pack(anchor="w", pady=(4, 0))

        # The supercell control, duplicated from the bar under the canvas
        # and sharing its variables -- two views of one setting, not two
        # settings. It is here because this is the panel people are
        # looking at when they want a supercell to export, and an eight
        # character button in the view bar is not where they look.
        sup = ttk.LabelFrame(parent, text="Supercell", padding=8)
        sup.pack(fill="x", pady=(8, 0))
        row = ttk.Frame(sup)
        row.pack(fill="x")
        ttk.Label(row, text="copies:").pack(side="left")
        for axis in "xyz":
            ttk.Label(row, text=f"  {axis}").pack(side="left")
            ttk.Spinbox(row, from_=1, to=6, width=2,
                        textvariable=self.var_repeat[axis],
                        command=self._redraw).pack(side="left")
        ttk.Button(sup, text="Make supercell",
                   command=self.on_apply_repeat).pack(fill="x", pady=(6, 0),
                                                      ipady=3)
        ttk.Label(sup, text="Only directions that actually repeat are used; "
                            "a count on a vacuum direction is ignored. The "
                            "preview shows the copies as you change these; "
                            "the button makes them real, with the bonds and "
                            "the ring census carried over, so every export "
                            "below then writes the supercell.",
                  foreground=MUTED, font=("TkDefaultFont", 8), wraplength=260,
                  justify="left").pack(anchor="w", pady=(4, 0))

        exp = ttk.LabelFrame(parent, text="Export", padding=8)
        exp.pack(fill="x", pady=(8, 0))
        ttk.Button(exp, text="Save .xyz + .json bundle…",
                   command=self.on_export).pack(fill="x", ipady=3)
        ttk.Button(exp, text="Save unit cell (.cif) for DFT…",
                   command=self.on_export_cell).pack(fill="x", pady=(4, 0),
                                                     ipady=3)
        ttk.Button(exp, text="Copy equivalent CLI command",
                   command=self.on_copy_cli).pack(fill="x", pady=(4, 0))
        row = ttk.Frame(exp)
        row.pack(fill="x", pady=(4, 0))
        ttk.Button(row, text="Save params…",
                   command=self.on_save_settings).pack(side="left", expand=True,
                                                       fill="x")
        ttk.Button(row, text="Load params…",
                   command=self.on_load_settings).pack(side="left", expand=True,
                                                       fill="x", padx=(4, 0))
        self.lbl_cell = ttk.Label(exp, text="", foreground=MUTED,
                                  font=("TkDefaultFont", 8), wraplength=260,
                                  justify="left")
        self.lbl_cell.pack(anchor="w", pady=(4, 0))
        ttk.Label(exp, text="XYZ for any viewer; JSON carries bonds and ring "
                            "types for the Blender pipeline, plus a CIF for "
                            "periodic cells.",
                  foreground=MUTED, font=("TkDefaultFont", 8), wraplength=260,
                  justify="left").pack(anchor="w", pady=(4, 0))

        anl = ttk.LabelFrame(parent, text="Analyse a file", padding=8)
        anl.pack(fill="x", pady=(8, 0))
        ttk.Button(anl, text="Open structure file…",
                   command=self.on_analyse_file).pack(fill="x", ipady=3)
        ttk.Label(anl, text="Any file ASE reads — xyz, cif, POSCAR, pdb, a "
                            "relaxation output. Describes what it is and "
                            "loads it into the preview, so it can then be "
                            "exported, converted to a unit cell or "
                            "functionalised like anything else.",
                  foreground=MUTED, font=("TkDefaultFont", 8), wraplength=260,
                  justify="left").pack(anchor="w", pady=(4, 0))
        self.lbl_analyse = ttk.Label(anl, text="", foreground=MUTED,
                                     font=("TkDefaultFont", 8), wraplength=260,
                                     justify="left")
        self.lbl_analyse.pack(anchor="w", pady=(4, 0))

        self._build_relax_panel(parent)

        self._build_scene_panel(parent)

        ren = ttk.LabelFrame(parent, text="Blender render", padding=8)
        ren.pack(fill="x", pady=(8, 0))
        ttk.Label(ren, text="Style").pack(anchor="w")
        self.var_style = tk.StringVar(value=DEFAULT_BLENDER_STYLE)
        cmb_style = ttk.Combobox(ren, textvariable=self.var_style,
                                 values=BLENDER_STYLES, state="readonly")
        cmb_style.pack(fill="x", pady=(0, 2))
        cmb_style.bind("<<ComboboxSelected>>", self._on_style_change)
        # A preset is a bundle of a dozen choices and a name does not
        # say which, so the window prints them: backdrop, colour mode,
        # model, lens, samples and what effects it brings.
        self.txt_style = tk.Text(ren, height=11, width=34, wrap="word",
                                 font=("TkDefaultFont", 8), relief="flat",
                                 background=ren.winfo_toplevel().cget("bg"),
                                 foreground=MUTED, borderwidth=0)
        self.txt_style.pack(fill="x", pady=(0, 6))
        self.txt_style.configure(state="disabled")

        # Three independent axes, and keeping them apart is the point: a
        # style is the surfaces' character, the colour mode is what the
        # hue means, and the background is the backdrop. The pipeline
        # used to fuse all three into "a style", so ring colouring was
        # not optional and there was one backdrop per look.
        ttk.Label(ren, text="Colour by").pack(anchor="w")
        self.var_colour_by = tk.StringVar(value=STYLE_DEFAULT_LABEL)
        cmb_colour = ttk.Combobox(ren, textvariable=self.var_colour_by,
                                  values=RENDER_COLOUR_MODES,
                                  state="readonly")
        cmb_colour.pack(fill="x", pady=(0, 2))
        cmb_colour.bind("<<ComboboxSelected>>", self._on_style_change)

        ttk.Label(ren, text="Background").pack(anchor="w")
        self.var_background = tk.StringVar(value=STYLE_DEFAULT_LABEL)
        cmb_bg = ttk.Combobox(ren, textvariable=self.var_background,
                              values=RENDER_BACKGROUNDS, state="readonly")
        cmb_bg.pack(fill="x", pady=(0, 6))
        cmb_bg.bind("<<ComboboxSelected>>", self._on_style_change)

        self.var_floor = tk.BooleanVar(value=False)
        ttk.Checkbutton(ren, text="Floor plane (ground + contact shadow)",
                        variable=self.var_floor).pack(anchor="w")

        row_model = ttk.Frame(ren)
        row_model.pack(fill="x", pady=(0, 2))
        ttk.Label(row_model, text="Model").pack(side="left")
        self.var_model = tk.StringVar(value="style")
        cmb_model = ttk.Combobox(row_model, textvariable=self.var_model,
                                 values=RENDER_MODELS, state="readonly",
                                 width=10)
        cmb_model.pack(side="left", padx=(4, 0))
        cmb_model.bind("<<ComboboxSelected>>", self._on_style_change)
        ttk.Label(row_model, text="Seams").pack(side="left", padx=(8, 0))
        self.var_seams = tk.StringVar(value="stub")
        ttk.Combobox(row_model, textvariable=self.var_seams,
                     values=RENDER_SEAMS, state="readonly",
                     width=6).pack(side="left", padx=(4, 0))
        ttk.Label(row_model, text="Detail").pack(side="left", padx=(8, 0))
        self.var_detail = tk.StringVar(value="auto")
        ttk.Combobox(row_model, textvariable=self.var_detail,
                     values=RENDER_DETAILS, state="readonly",
                     width=7).pack(side="left", padx=(4, 0))
        ttk.Label(ren, text="auto = space-filling for metals and "
                            "ball-and-stick for everything else, in one "
                            "picture: a carbon-coated metal particle is a "
                            "solid core inside an open cage.",
                  foreground=MUTED, font=("TkDefaultFont", 8),
                  wraplength=260, justify="left").pack(anchor="w",
                                                       pady=(0, 6))

        row_fin = ttk.Frame(ren)
        row_fin.pack(fill="x", pady=(0, 6))
        ttk.Label(row_fin, text="Finish").pack(side="left")
        self.var_finish = tk.StringVar(value="style")
        ttk.Combobox(row_fin, textvariable=self.var_finish,
                     values=RENDER_FINISHES, state="readonly",
                     width=10).pack(side="left", padx=(4, 0))
        ttk.Label(row_fin, text="Engine").pack(side="left", padx=(8, 0))
        self.var_engine = tk.StringVar(value="cycles")
        ttk.Combobox(row_fin, textvariable=self.var_engine,
                     values=RENDER_ENGINES, state="readonly",
                     width=7).pack(side="left", padx=(4, 0))

        row_bond = ttk.Frame(ren)
        row_bond.pack(fill="x", pady=(0, 6))
        ttk.Label(row_bond, text="Bonds").pack(side="left")
        self.var_bond_finish = tk.StringVar(value="style")
        ttk.Combobox(row_bond, textvariable=self.var_bond_finish,
                     values=RENDER_FINISHES, state="readonly",
                     width=10).pack(side="left", padx=(4, 0))
        self.var_bond_colour = tk.StringVar(value="auto")
        ttk.Combobox(row_bond, textvariable=self.var_bond_colour,
                     values=RENDER_BOND_COLOURS, state="readonly",
                     width=8).pack(side="left", padx=(4, 0))
        ttk.Label(ren, text="The bonds' finish and colour are separate "
                            "from the atoms': glass atoms on a neutral "
                            "metal frame is two decisions.",
                  foreground=MUTED, font=("TkDefaultFont", 8),
                  wraplength=260, justify="left").pack(anchor="w",
                                                       pady=(0, 6))

        row_view = ttk.Frame(ren)
        row_view.pack(fill="x", pady=(0, 6))
        ttk.Label(row_view, text="Angle").pack(side="left")
        self.var_view = tk.StringVar(value="auto")
        ttk.Combobox(row_view, textvariable=self.var_view,
                     values=RENDER_VIEWS, state="readonly",
                     width=8).pack(side="left", padx=(4, 0))
        ttk.Label(row_view, text="auto = the angle that shows most",
                  foreground=MUTED,
                  font=("TkDefaultFont", 8)).pack(side="left", padx=(6, 0))

        # Effects are checkboxes at their defaults plus a free-text line
        # for parameters, rather than a panel of spinboxes per effect:
        # seven effects times ten parameters is seventy widgets, and the
        # catalogue is meant to grow.
        ttk.Label(ren, text="Effects").pack(anchor="w")
        self.var_effects = {}
        grid_fx = ttk.Frame(ren)
        grid_fx.pack(fill="x")
        for index, name in enumerate(RENDER_EFFECTS):
            var = tk.BooleanVar(value=False)
            self.var_effects[name] = var
            ttk.Checkbutton(grid_fx, text=name, variable=var).grid(
                row=index // 2, column=index % 2, sticky="w")
        self.var_effect_extra = tk.StringVar(value="")
        ttk.Entry(ren, textvariable=self.var_effect_extra).pack(
            fill="x", pady=(2, 0))
        ttk.Label(ren, text="Extra effects, one per line's worth: "
                            "laser:color=cyan,strength=80 — separate "
                            "several with a semicolon. “nanocarbon render "
                            "--list-effects” prints every parameter.",
                  foreground=MUTED, font=("TkDefaultFont", 8),
                  wraplength=260, justify="left").pack(anchor="w",
                                                       pady=(2, 6))
        self.var_style_effects = tk.BooleanVar(value=True)
        ttk.Checkbutton(ren, text="Also use the style's own effects",
                        variable=self.var_style_effects).pack(anchor="w",
                                                              pady=(0, 6))

        ttk.Label(ren, text="Representation").pack(anchor="w")
        self.var_render_mode = tk.StringVar(value="ballstick")
        ttk.Combobox(ren, textvariable=self.var_render_mode,
                     values=["ballstick", "surface", "both"],
                     state="readonly").pack(fill="x", pady=(0, 6))

        row_q = ttk.Frame(ren)
        row_q.pack(fill="x", pady=(0, 4))
        ttk.Label(row_q, text="Quality").pack(side="left")
        self.var_quality = tk.StringVar(value="custom")
        ttk.Combobox(row_q, textvariable=self.var_quality,
                     values=RENDER_QUALITIES, state="readonly",
                     width=9).pack(side="left", padx=(4, 0))
        ttk.Label(row_q, text="print = 300 dpi / column",
                  foreground=MUTED,
                  font=("TkDefaultFont", 8)).pack(side="left", padx=(6, 0))

        row_res = ttk.Frame(ren)
        row_res.pack(fill="x", pady=(0, 6))
        ttk.Label(row_res, text="Pixels").pack(side="left")
        self.var_res_x = tk.IntVar(value=1920)
        self.var_res_y = tk.IntVar(value=1920)
        ttk.Spinbox(row_res, from_=256, to=8192, increment=128, width=6,
                    textvariable=self.var_res_x).pack(side="left", padx=(4, 2))
        ttk.Label(row_res, text="x").pack(side="left")
        ttk.Spinbox(row_res, from_=256, to=8192, increment=128, width=6,
                    textvariable=self.var_res_y).pack(side="left", padx=(2, 0))

        row_samp = ttk.Frame(ren)
        row_samp.pack(fill="x", pady=(0, 6))
        ttk.Label(row_samp, text="Samples").pack(side="left")
        # 0 means "the style's own", which differs by style for a reason
        # -- glass_cryo needs 512 for its caustics and toon_schematic is
        # done at 96 -- so a number typed here is an override, not a
        # setting that has to be right.
        self.var_samples = tk.IntVar(value=0)
        ttk.Spinbox(row_samp, from_=0, to=4096, increment=32, width=6,
                    textvariable=self.var_samples).pack(side="left",
                                                        padx=(4, 0))
        ttk.Label(row_samp, text="0 = the style's own").pack(side="left",
                                                             padx=(4, 0))

        # Two ways out, side by side rather than one above the other,
        # because they are a choice and not a sequence: render here, or
        # go and finish it by hand.
        row_go = ttk.Frame(ren)
        row_go.pack(fill="x", pady=(2, 0))
        ttk.Button(row_go, text="Render here →",
                   command=self.on_render).pack(side="left", expand=True,
                                                fill="x", ipady=4)
        ttk.Button(row_go, text="Open in Blender →",
                   command=self.on_open_in_blender).pack(
                       side="left", expand=True, fill="x", padx=(4, 0),
                       ipady=4)
        ttk.Label(ren, text="Render here: everything above is applied and "
                            "the image is written, with no Blender window.  "
                            "Open in Blender: the same scene is assembled — "
                            "lights, camera, materials, background, effects "
                            "— the .blend is saved beside the bundle, and "
                            "the live window is handed to you to adjust and "
                            "render yourself. That one needs the Blender "
                            "application; the bpy module has no window.",
                  foreground=MUTED, font=("TkDefaultFont", 8), wraplength=260,
                  justify="left").pack(anchor="w", pady=(4, 0))
        ttk.Button(ren, text="Locate Blender…",
                   command=self.on_locate_blender).pack(fill="x", pady=(4, 0))
        self.lbl_blender = ttk.Label(ren, text="", foreground=MUTED,
                                     font=("TkDefaultFont", 8), wraplength=260,
                                     justify="left")
        self.lbl_blender.pack(anchor="w", pady=(4, 0))
        self._check_blender()
        self._on_style_change()

        self.status = ttk.Label(parent, text="Ready", foreground="#555",
                                wraplength=280, justify="left")
        self.status.pack(anchor="w", pady=(10, 0))

        # Errors land here rather than in a modal dialog: a modal blocks
        # the event loop, and it throws away whatever the user was about
        # to change to fix the problem.
        self.frame_error = ttk.LabelFrame(parent, text="Message", padding=6)
        self.txt_error = tk.Text(self.frame_error, height=7, width=34,
                                 wrap="word", font=("TkFixedFont", 8),
                                 relief="flat")
        self.txt_error.pack(fill="both", expand=True)
        ttk.Button(self.frame_error, text="Dismiss",
                   command=self._clear_error).pack(fill="x", pady=(4, 0))

    # --------------------------------------------------------- composition
    def _build_scene_panel(self, parent: ttk.Frame) -> None:
        """Collect several finished structures into one illustration.

        Deliberately an *action*, in the right-hand column beside export
        and render, rather than a build mode on the left. Nothing here
        builds anything: it arranges results that already exist, and what
        comes out is an illustration rather than a structure -- no
        relaxed interface between any two items, so nothing about the
        gaps is physics. Composing replaces the preview, so the existing
        export and render buttons then apply to the composition without
        any of them needing to know it is one.
        """
        self.scene_items: list = []

        sc = ttk.LabelFrame(parent, text="Composition (several structures)",
                            padding=8)
        sc.pack(fill="x", pady=(8, 0))

        self.lst_scene = tk.Listbox(sc, height=5, exportselection=False,
                                    font=("TkFixedFont", 8))
        self.lst_scene.pack(fill="x")
        self.lst_scene.bind("<<ListboxSelect>>", self._on_scene_select)

        row = ttk.Frame(sc)
        row.pack(fill="x", pady=(4, 0))
        ttk.Button(row, text="Add current",
                   command=self.on_scene_add_current).pack(
                       side="left", expand=True, fill="x")
        ttk.Button(row, text="Add file…",
                   command=self.on_scene_add_file).pack(
                       side="left", expand=True, fill="x", padx=(4, 0))
        row2 = ttk.Frame(sc)
        row2.pack(fill="x", pady=(4, 0))
        ttk.Button(row2, text="Remove",
                   command=self.on_scene_remove).pack(
                       side="left", expand=True, fill="x")
        ttk.Button(row2, text="Clear",
                   command=self.on_scene_clear).pack(
                       side="left", expand=True, fill="x", padx=(4, 0))

        # Per item, and applied to whichever row is selected. The
        # rotation is about the item's own centre, which is the only
        # useful origin for a figure -- about the scene origin it would
        # also move the item, and the layout has just placed it.
        grid = ttk.Frame(sc)
        grid.pack(fill="x", pady=(6, 0))
        self.var_scene_pos = []
        self.var_scene_rot = []
        ttk.Label(grid, text="", width=6).grid(row=0, column=0)
        for column, axis in enumerate("xyz"):
            ttk.Label(grid, text=axis, width=6, anchor="center").grid(
                row=0, column=column + 1)
        ttk.Label(grid, text="Move Å").grid(row=1, column=0, sticky="w")
        ttk.Label(grid, text="Turn °").grid(row=2, column=0, sticky="w")
        for column in range(3):
            pos = tk.DoubleVar(value=0.0)
            rot = tk.DoubleVar(value=0.0)
            self.var_scene_pos.append(pos)
            self.var_scene_rot.append(rot)
            ttk.Spinbox(grid, from_=-500, to=500, increment=1.0, width=6,
                        textvariable=pos).grid(row=1, column=column + 1,
                                               padx=1)
            ttk.Spinbox(grid, from_=-360, to=360, increment=5.0, width=6,
                        textvariable=rot).grid(row=2, column=column + 1,
                                               padx=1)
        # scale and repeat are Item fields and were reachable only from
        # Python, so the window could place an item and not resize or
        # tile it -- a control that exists and cannot be clicked.
        extra = ttk.Frame(sc)
        extra.pack(fill="x", pady=(4, 0))
        ttk.Label(extra, text="Scale").pack(side="left")
        self.var_scene_scale = tk.DoubleVar(value=1.0)
        ttk.Spinbox(extra, from_=0.1, to=10.0, increment=0.1, width=5,
                    textvariable=self.var_scene_scale).pack(side="left",
                                                            padx=(4, 0))
        ttk.Label(extra, text="Repeat").pack(side="left", padx=(8, 0))
        self.var_scene_repeat = []
        for _ in range(3):
            times = tk.IntVar(value=1)
            self.var_scene_repeat.append(times)
            ttk.Spinbox(extra, from_=1, to=20, increment=1, width=3,
                        textvariable=times).pack(side="left", padx=1)

        ttk.Button(sc, text="Apply to selected item",
                   command=self.on_scene_apply_transform).pack(fill="x",
                                                               pady=(4, 0))

        row3 = ttk.Frame(sc)
        row3.pack(fill="x", pady=(6, 0))
        ttk.Label(row3, text="Layout").pack(side="left")
        self.var_scene_layout = tk.StringVar(value="row")
        ttk.Combobox(row3, textvariable=self.var_scene_layout,
                     values=list(scene_mod.describe_layouts()),
                     state="readonly", width=8).pack(side="left", padx=(4, 0))
        ttk.Label(row3, text="gap Å").pack(side="left", padx=(6, 0))
        self.var_scene_gap = tk.DoubleVar(value=8.0)
        ttk.Spinbox(row3, from_=0.0, to=200.0, increment=1.0, width=5,
                    textvariable=self.var_scene_gap).pack(side="left",
                                                          padx=(4, 0))
        ttk.Button(sc, text="Arrange",
                   command=self.on_scene_arrange).pack(fill="x", pady=(4, 0))
        ttk.Button(sc, text="Compose → preview",
                   command=self.on_scene_compose).pack(fill="x", pady=(4, 0),
                                                       ipady=3)
        self.lbl_scene = ttk.Label(sc, text="", foreground=MUTED,
                                   font=("TkDefaultFont", 8), wraplength=260,
                                   justify="left")
        self.lbl_scene.pack(anchor="w", pady=(4, 0))
        self._update_scene_hint()

    def _refresh_scene_list(self) -> None:
        selection = self.lst_scene.curselection()
        self.lst_scene.delete(0, "end")
        for index, item in enumerate(self.scene_items, start=1):
            offset = item.translation
            self.lst_scene.insert(
                "end",
                f"{index}. {item.label[:14]:<14s} {len(item.atoms):>5d} at "
                f"({offset[0]:.0f}, {offset[1]:.0f}, {offset[2]:.0f})")
        if selection and selection[0] < len(self.scene_items):
            self.lst_scene.selection_set(selection[0])
        self._update_scene_hint()

    def _selected_scene_item(self):
        selection = self.lst_scene.curselection()
        if not selection:
            return None
        return self.scene_items[selection[0]]

    def _on_scene_select(self, event=None) -> None:
        """Load the selected item's own placement into the spinboxes.

        Without this the boxes read whatever the last item was set to,
        so clicking a row and pressing Apply would move it to somebody
        else's position -- silently, since both are legitimate numbers.
        """
        del event
        item = self._selected_scene_item()
        if item is None:
            return
        for var, value in zip(self.var_scene_pos, item.translation,
                              strict=True):
            var.set(round(float(value), 2))
        for var, value in zip(self.var_scene_rot, item.rotation, strict=True):
            var.set(round(float(value), 2))

    def on_scene_add_current(self) -> None:
        if self.atoms is None:
            self._show_error("Nothing to add", "Build a structure first.")
            return
        label = str(self.atoms.info.get("structure_type", "structure"))
        # A copy, because the preview's atoms keep being replaced by the
        # next build and an item holding a live reference would silently
        # change under the composition.
        self.scene_items.append(
            scene_mod.Item(atoms=self.atoms.copy(),
                           label=f"{label}-{len(self.scene_items) + 1}"))
        self._refresh_scene_list()
        self._set_status(f"Added {label} to the composition "
                         f"({len(self.scene_items)} items).")

    def on_scene_add_file(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Add structures to the composition",
            filetypes=[("Structure files", "*.xyz *.cif *.extxyz *.pdb *.vasp"),
                       ("All files", "*.*")])
        if not paths:
            return
        try:
            self.scene_items.extend(scene_mod.items_from_files(paths))
        except (OSError, ValueError) as exc:
            self._show_error("Could not read a file", str(exc))
            return
        self._refresh_scene_list()
        self._set_status(f"Composition now has {len(self.scene_items)} items.")

    def on_scene_remove(self) -> None:
        selection = self.lst_scene.curselection()
        if not selection:
            return
        del self.scene_items[selection[0]]
        self._refresh_scene_list()

    def on_scene_clear(self) -> None:
        self.scene_items = []
        self._refresh_scene_list()

    def on_scene_apply_transform(self) -> None:
        item = self._selected_scene_item()
        if item is None:
            self._show_error("Nothing selected",
                             "Pick an item in the list first.")
            return
        item.translation = tuple(float(var.get())
                                 for var in self.var_scene_pos)
        item.rotation = tuple(float(var.get()) for var in self.var_scene_rot)
        item.scale = float(self.var_scene_scale.get())
        # Repeating an aperiodic direction raises rather than obeying --
        # the copies would sit inside each other -- so the refusal is
        # reported where the user clicked rather than as a traceback.
        wanted = tuple(max(1, int(var.get()))
                       for var in self.var_scene_repeat)
        if wanted != tuple(item.repeat):
            try:
                item.repeat = wanted
                item.source()
            except Exception as exc:                # noqa: BLE001
                item.repeat = (1, 1, 1)
                self._show_error("Cannot repeat that item", str(exc))
        self._refresh_scene_list()

    def on_scene_arrange(self) -> None:
        if not self.scene_items:
            return
        self.scene_items = scene_mod.arrange(
            self.scene_items, layout=self.var_scene_layout.get(),
            gap=float(self.var_scene_gap.get()))
        self._refresh_scene_list()
        self._on_scene_select()

    def on_scene_compose(self) -> None:
        """Build the composition and put it in the preview.

        It becomes the current structure, so Export and Render apply to
        it with no further wiring -- and the sidecar then carries
        ``item_per_atom``, which is what ``--colour-by structure``
        reads. It is marked an illustration, so the readout says so
        rather than quoting a geometry nobody relaxed.
        """
        if len(self.scene_items) < 1:
            self._show_error("Nothing to compose",
                             "Add at least one structure first.")
            return
        try:
            atoms, report = scene_mod.compose(self.scene_items)
        except ValueError as exc:
            self._show_error("Could not compose", str(exc))
            return
        self.atoms = atoms
        self.last_saved_stem = None
        self._redraw()
        self._update_info()
        self._refresh_scene_list()
        worst = (f", closest approach {report.clearances[0][2]:.2f} Å"
                 if report.clearances else "")
        self._set_status(f"Composed {len(self.scene_items)} items, "
                         f"{len(atoms)} atoms{worst}.")

    def _update_scene_hint(self) -> None:
        if not self.scene_items:
            self.lbl_scene.config(
                text="Add structures — the one in the preview, or files from "
                     "disk — then arrange and compose. The result is an "
                     "ILLUSTRATION for VESTA or Blender: the items are "
                     "placed where they look right, there is no relaxed "
                     "interface between any two of them, and nothing about "
                     "the gaps is physics. Colour it by “structure” to give "
                     "each item its own hue.")
            return
        total = sum(len(item.atoms) for item in self.scene_items)
        self.lbl_scene.config(
            text=f"{len(self.scene_items)} items, {total} atoms. Arrange "
                 f"spaces them by bounding box, so items of different sizes "
                 f"get the same gap; Move and Turn then adjust one item on "
                 f"top of that, about its own centre.")

    def _mark_preview_stale(self) -> None:
        """Say that what is on screen is NOT what was just asked for.

        When a build fails, the preview, the readout and the structure
        panel all keep showing the previous structure, unchanged and
        unmarked -- and the user reads that as "it built and nothing
        updated". It is the opposite: nothing was built, so nothing
        updated. The one thing that must not happen is the old numbers
        passing for the new ones, so they are labelled where they are
        read.
        """
        if self.atoms is None:
            return
        self.lbl_preview.config(
            text=self.lbl_preview.cget("text").split("  —  ")[0]
            + "  —  previous structure; the last build failed")
        self.txt_info.configure(state="normal")
        self.txt_info.insert(
            "1.0", "THE LAST BUILD FAILED — everything below describes the\n"
                   "previous structure, not the one you just asked for.\n\n")
        self.txt_info.configure(state="disabled")

    def _show_error(self, title: str, detail: str, error: bool = True) -> None:
        """Put a message in the panel. Never opens a dialog.

        The text is left editable so a traceback can be selected and
        copied -- the whole point of showing one is that it can be pasted
        into a bug report.
        """
        self.frame_error.configure(text=title[:60])
        self.txt_error.delete("1.0", "end")
        self.txt_error.insert("1.0", detail)
        self.txt_error.configure(
            foreground=BAD_RED if error else "#333333")
        self.frame_error.pack(fill="both", expand=True, pady=(8, 0))

    def _clear_error(self) -> None:
        self.frame_error.pack_forget()

    def _update_info(self) -> None:
        a = self.atoms
        if str(a.info.get("structure_type", "")).startswith("tmd"):
            self._update_tmd_info(a)
            return
        if a.info.get("structure_type") in ("twisted_bilayer", "vdw_stack"):
            self._update_stack_info(a)
            return
        if a.info.get("structure_type") in ("nanoparticle",
                                            "encapsulated nanoparticle"):
            self._update_particle_info(a)
            return
        # Not every structure carries these: a file read from another
        # code has no ring census, and a builder that places atoms on an
        # exact lattice has no measured geometry to report. Missing
        # metadata must read as "not available" rather than as a
        # traceback, because the window offers to open foreign files.
        g = a.info.get("geometry")
        counts = a.info.get("ring_counts", {})
        rings_txt = "\n".join(
            f"  {RING_LABELS[s].split(' (')[0]:<10s} {counts.get(s, 0):>5d}"
            for s in (5, 6, 7, 8) if counts.get(s)
        )
        deficit = sum((6 - s) * c for s, c in counts.items())
        # Euler's budget is 12 per closed sphere-like shell. A schwarzite
        # with handles is legitimately negative (genus g gives 12(1-g)),
        # and an assembly of n disjoint shells owes 12 per shell.
        components = int(a.info.get("n_shells", a.info.get("n_tubes", 1)))
        # A builder may state its own budget. The genus formula below
        # assumes a closed shell, which a tube periodic along its axis and
        # a ribbon with two free edges are not: both owe nothing, and
        # judging them by the closed-shell rule reported every pristine
        # one as BROKEN.
        expected = int(a.info.get(
            "euler_expected",
            components * (12 - 12 * int(a.info.get("genus", 0))),
        ))
        # `.get`, not `[...]`: this method runs after the redraw, so a
        # missing key here leaves the new structure on screen beside the
        # PREVIOUS structure's numbers. Heptanene shipped without
        # `n_close_contacts` and did exactly that.
        clash = g.get("n_close_contacts", 0) if g else 0

        lines = [f"atoms        {len(a):>6d}"]
        if "formula" in a.info:
            lines.append(f"formula      {a.info['formula']:>9s}")
        # Each field is reported on its own presence. Keying a whole block
        # off one field assumed a radius meant a tube, and a fullerene has
        # a radius but no length, shape or path strain.
        if "radius" in a.info:
            lines.append(f"radius       {a.info['radius']:>6.2f} Å")
        if "length" in a.info:
            lines.append(f"length       {a.info['length']:>6.1f} Å")
        if "shape" in a.info:
            lines.append(f"shape        {a.info['shape']:>6s}")
        if "path_strain" in a.info:
            lines.append(f"path strain  {a.info['path_strain']:>5.1%}")
        if "junction_kind" in a.info:
            lines.append(f"junction     {a.info['junction_kind']:>6s}")
        if "schwarzite_kind" in a.info:
            lines.append(f"surface      {a.info['schwarzite_kind']:>9s}")
        if "genus" in a.info:
            lines.append(f"genus        {a.info['genus']:>6d}")
        # Which axes repeat, not just whether all three do: a tube is
        # periodic along one, a sheet along two, and saying "periodic" of
        # neither -- which is what the all() test did -- hid exactly the
        # fact a plane-wave calculation turns on.
        pbc = list(a.get_pbc())
        if any(pbc):
            lengths = a.cell.lengths()
            spans = ", ".join(f"{name} {lengths[index]:.1f} Å"
                              for index, name in enumerate("xyz") if pbc[index])
            lines.append(f"periodic     {sum(pbc)}D — {spans}")
        if "n_shells" in a.info:
            lines.append(f"shells       {a.info['n_shells']:>6d}")
        # A multi-wall tube calls it wall spacing, an onion shell spacing --
        # a cage has no walls. Report whichever the builder recorded.
        for key, label in (("wall_spacing", "wall spacing"),
                           ("shell_spacing", "shell spacing")):
            if key in a.info:
                lines.append(f"{label:<12s} {a.info[key]:>6.2f} Å")
        if "n_tubes" in a.info:
            lines.append(f"tubes        {a.info['n_tubes']:>6d}")
        if "achieved_coil_radius" in a.info:
            lines.append(f"coil radius  {a.info['achieved_coil_radius']:>6.1f} Å")
            pitch = a.info.get("achieved_pitch", float("nan"))
            lines.append(
                "coil pitch      n/a (needs >1 turn)" if np.isnan(pitch)
                else f"coil pitch   {pitch:>6.1f} Å"
            )
        sep = a.info.get("geometry", {}).get("min_wall_separation")
        if sep is not None and not np.isnan(sep):
            lines.append(f"wall gap     {sep:>6.2f} Å")
        symbols = a.get_chemical_symbols()
        if set(symbols) != {"C"}:
            from collections import Counter

            by_element = Counter(symbols)
            lines.append("composition  " + " ".join(
                f"{el}{by_element[el]}" for el in sorted(by_element)))

        # sp2/sp3 is the question asked of every real sample in this
        # field, and here it can be measured rather than inferred from a
        # D/G ratio. It is NOT a restatement of the ring census: a flat
        # haeckelite is full of pentagons and heptagons and reads 360.0
        # deg, exactly sp2.
        hyb = ""
        if a.info.get("bonds") is not None and len(a) >= 4:
            try:
                from ..analyse.hybridisation import hybridisation_report

                report = hybridisation_report(
                    a.positions, a.info.get("bonds", []), np.asarray(a.cell))
                if report["n_measured"]:
                    hyb = (f"  sp3        {100 * report['sp3_fraction']:>5.1f}% "
                           f"of {report['n_measured']} C\n"
                           f"  angle sum  {report['angle_sum_min']:.1f}"
                           f"-{report['angle_sum_max']:.1f}° "
                           f"(360 flat, 328 sp3)")
                    # A collapse is invisible to the bond and contact checks,
                    # which are local. This is the only line that would have
                    # caught a coil whose tube pinched shut while every bond
                    # stayed 1.28-1.54 A and no contact fired.
                    from ..analyse.hybridisation import collapsed_wall

                    if collapsed_wall(report):
                        hyb += ("\n  WALL COLLAPSED - past tetrahedral, "
                                "which no carbon reaches")
            except Exception:  # noqa: BLE001 - a reading, never fatal
                hyb = ""

        lines += [
            "",
            "rings",
            rings_txt,
            (f"  Euler sum  {deficit:>5d}  "
             f"{'OK' if deficit == expected else 'BROKEN'}"),
            *(["", "hybridisation", hyb] if hyb else []),
            "",
            "geometry",
        ]
        if g:
            lines += [
                f"  bond   {g['bond_min']:.3f}–{g['bond_max']:.3f} Å",
                f"  angle  {g['angle_min']:.1f}–{g['angle_max']:.1f}°",
                f"  contacts <2Å  {clash}  {'OK' if clash == 0 else 'CHECK'}",
            ]
            # Zero clashes is not the same as a physical structure: an
            # over-tight coil keeps its atoms apart while stretching its
            # bonds past any real C-C. Say so in words, next to the
            # numbers.
            # Judged against the window the builder nominates: a lattice
            # whose non-hexagons are deliberate (a haeckelite, or anything
            # carrying a requested defect) has angles the pristine sp2
            # window calls broken and a specialist would call correct.
            verdict, why = sp2_quality(g, a.info.get("quality_family", "sp2"))
            lines += ["", f"sp2 verdict  {verdict.upper()}", f"  {why}"]
        # Whether the disclinations sit where the curvature puts them: a
        # pentagon is a +60 deg disclination and a heptagon a -60 deg one,
        # so pentagons belong in positive Gaussian curvature and
        # heptagons in negative. This was computed on every meshed build
        # and shown nowhere, which left the census on screen with no way
        # to tell an ordered wall from a disordered one.
        check = a.info.get("disclination_check")
        if check and check.get("agreement") is not None:
            lines += ["", "disclinations",
                      f"  {100 * check['agreement']:.0f}% on the curvature "
                      f"side they belong on",
                      f"  ({check['n_correct']}/{check['n_scored']} "
                      "non-hexagonal rings)"]
            for size, row in sorted(check["sizes"].items()):
                want = ("wants +" if size < 6
                        else "wants −" if size > 6 else "flat    ")
                lines.append(f"  {size}-ring  n={row['count']:<4d} "
                             f"mean sign {row['mean_sign']:+.2f}  {want}")
        else:
            # An exact-lattice builder has nothing to measure against: the
            # geometry is ideal by construction, which is a different
            # statement from "measured and found to be ideal" and is said
            # differently here rather than being faked into the same shape.
            lines.append("  ideal by construction — placed on the lattice, "
                         "not relaxed, so there is nothing measured to report")

        self.txt_info.configure(state="normal")
        self.txt_info.delete("1.0", "end")
        self.txt_info.insert("1.0", "\n".join(lines))
        self.txt_info.configure(state="disabled")

    def _update_stack_info(self, a) -> None:
        """Readout for a stack. No rings and no Euler budget -- what
        matters is which layers, how far apart, at what twist, and how
        much strain the common cell cost."""
        from ..validation.checks import run_basic_checks

        info = a.info
        report = run_basic_checks(a)
        lines = [
            f"atoms        {len(a):>6d}",
            f"formula      {a.get_chemical_formula():>9s}",
        ]
        if info["structure_type"] == "twisted_bilayer":
            m, n = info["commensurate_index"]
            lines += [
                f"stack        {info['bottom_layer']} / {info['top_layer']}",
                f"twist        {info['twist_angle']:>7.4f}°  (asked "
                f"{info['requested_angle']:.2f}°)",
                f"index        (m,n) = ({m},{n})",
                f"moire        {info['moire_period']:>6.1f} Å period",
                f"cells/layer  {info['cells_per_layer']:>6d}",
            ]
        else:
            lines += [
                "stack        " + " / ".join(info["layers"]),
                f"supercell    {info['supercell'][0]} x {info['supercell'][1]}",
            ]
        lines.append(f"gap          {info['interlayer_gap']:>6.2f} Å")
        strain = info.get("imposed_strain", 0.0)
        worst = (max(abs(v) for v in strain) if isinstance(strain, list)
                 else abs(strain))
        lines.append(f"strain       {worst:>6.2%} imposed to share one cell")
        lengths = a.cell.lengths()
        lines.append(f"cell         {lengths[0]:.2f} x {lengths[1]:.2f} Å")
        pbc = list(a.get_pbc())
        spans = ", ".join(f"{name} {lengths[index]:.1f} Å"
                          for index, name in enumerate("xyz") if pbc[index])
        lines.append(f"periodic     {sum(pbc)}D — {spans}")
        if info["structure_type"] == "twisted_bilayer":
            # The commensurate cell is the answer to "can I get a unit
            # cell out of this": tiling it reproduces the moire exactly,
            # with no strain imposed on either layer, so it goes straight
            # into a plane-wave code at this size.
            lines.append("             tiles exactly — the moiré is the cell, "
                         "not an approximant")
        for message in report.errors[:3]:
            lines.append(f"  {message}")

        self.txt_info.configure(state="normal")
        self.txt_info.delete("1.0", "end")
        self.txt_info.insert("1.0", "\n".join(lines))
        self.txt_info.configure(state="disabled")


    def _update_particle_info(self, a) -> None:
        """Readout for a particle cut out of an imported crystal.

        Its own, for the same reason the dichalcogenide has its own:
        there is no ring census on a metal core and no sp2 window that
        means anything there. What matters instead is the composition,
        the surface fraction, the coordination against the bulk's, and --
        when there is a shell -- the shell's census and how far off the
        core it ended up.

        The numbers are read out of the reports the build recorded, never
        recomputed here. A panel that re-derives what it displays is a
        second implementation that can disagree with the first.
        """
        info = a.info
        particle = info.get("nanoparticle", {})
        crystal = info.get("crystal", {})
        lines = [
            f"atoms        {len(a):>6d}",
            f"formula      {a.get_chemical_formula(mode='hill'):>9s}",
        ]
        if crystal:
            lines += [
                f"crystal      {crystal.get('formula', '?'):>9s}",
                f"lattice      {crystal.get('lattice_system', '?')}",
                f"density      {crystal.get('density', 0.0):>6.3f} g/cm³",
            ]
        if particle:
            lines += [
                "",
                f"shape        {particle.get('shape_label', '?')}",
                f"centred on   {particle.get('centre', '?')}",
                f"core atoms   {particle.get('n_atoms', 0):>6d}",
                f"d (equiv.)   {particle.get('equivalent_diameter', 0.0):>6.1f} Å",
                f"surface      {particle.get('surface_atoms', 0):>6d} "
                f"({particle.get('surface_fraction', 0.0):>4.0%})",
                f"coordination {particle.get('mean_coordination', 0.0):>6.2f}"
                f"  (bulk " + ", ".join(
                    f"{element} {value:.1f}" for element, value
                    in sorted(particle.get('bulk_coordination', {}).items())
                ) + ")",
                f"closest      {particle.get('min_distance', 0.0):>6.3f} Å",
            ]
            if len(particle.get("composition", {})) > 1:
                lines.append(
                    f"stoichiometry off by "
                    f"{particle.get('stoichiometry_deviation', 0.0):>4.1%}")
            if particle.get("trimmed_loose"):
                lines.append(
                    f"trimmed      {particle['trimmed_loose']:>6d} loose")
            if particle.get("atoms_on_the_cut"):
                lines.append(
                    f"on the cut   {particle['atoms_on_the_cut']:>6d} atoms")
            if particle.get("facets"):
                lines.append("facets       " + ", ".join(
                    f"{face} {count}" for face, count
                    in sorted(particle["facets"].items())))
        coating = info.get("coating")
        if coating:
            lines += [
                "",
                f"shells       {coating['n_shells']:>6d} "
                f"({', '.join(str(n) for n in coating['shell_atoms'])} C)",
                f"gap          {coating['achieved_gap_mean']:>6.2f} Å mean, "
                f"{coating['achieved_gap_p5']:.2f} p5, "
                f"{coating['achieved_gap_min']:.2f} min "
                f"(asked {coating['requested_gap']:.2f})",
            ]
            for index, counts in enumerate(coating["ring_counts"]):
                deficit, expected = coating["ring_budget"][index]
                flag = "ok" if deficit == expected else "MISMATCH"
                lines.append(
                    f"  shell {index + 1}   rings " + ", ".join(
                        f"{size}:{count}" for size, count
                        in sorted(counts.items()))
                    + f"; sum(6-n) {deficit} (6·χ = {expected}) {flag}")
                if coating.get("bond_p95"):
                    lines.append(
                        f"             bonds p95 "
                        f"{coating['bond_p95'][index]:.3f} / max "
                        f"{coating['bond_max'][index]:.3f} Å")
            if coating.get("dopant"):
                lines.append(
                    f"dopant       {coating['dopant']} at "
                    f"{coating['dopant_fraction']:.1%} of the shell")
            if coating.get("graft"):
                lines.append(
                    f"graft        {coating['graft_count']} × "
                    f"{coating['graft']} on the outer face")

        verdict = info.get("particle_verdict", "")
        if verdict:
            lines += ["", f"verdict      {verdict.upper()}",
                      f"  {info.get('particle_verdict_why', '')}"]
        for text in (list(crystal.get("warnings", []))
                     + list(particle.get("warnings", []))
                     + list((coating or {}).get("warnings", []))):
            lines += ["", f"! {text}"]
        self.txt_info.configure(state="normal")
        self.txt_info.delete("1.0", "end")
        self.txt_info.insert("1.0", "\n".join(lines))
        self.txt_info.configure(state="disabled")

    def _update_tmd_info(self, a) -> None:
        """Readout for a dichalcogenide.

        Shares no rows with the carbon one beyond the atom count: there
        are no rings to count and no Euler budget to check, and what
        matters instead is coordination, stoichiometry and -- for a tube
        -- how hard the roll had to strain the sandwich.
        """
        report = tmd_geometry_report(a)
        info = a.info
        lines = [
            f"atoms        {len(a):>6d}",
            f"formula      {a.get_chemical_formula():>9s}",
            f"material     {info['material']:>9s}",
            f"phase        {info['phase']:>9s}",
            f"coordination {info['coordination']:>18s}",
        ]
        if info.get("stacking", "n/a") != "n/a":
            lines.append(f"stacking     {info['stacking']:>9s} "
                         f"({info['n_layers']} layers)")
        if all(a.get_pbc()):
            lengths = a.cell.lengths()
            lines.append(f"periodic     3D, a={lengths[0]:.3f} c={lengths[2]:.3f} Å")
        if "edge" in info:
            lines.append(f"edge         {info['edge']:>9s} / {info['termination']}")
            lines.append(f"width        {info['width_angstrom']:>6.1f} Å")
        # Per field, not per block: a coil has chiral indices and a roll
        # strain but no single radius or diameter, and keying the whole
        # group off one field is what produced the KeyError last time.
        if "chiral_indices" in info:
            n, m = info["chiral_indices"]
            lines.append(f"tube         ({n},{m}) {info['chirality']}")
        if "radius" in info:
            lines.append(f"radius       {info['radius']:>6.2f} Å")
        if "diameter" in info:
            lines.append(f"diameter     {info['diameter']:>6.2f} Å")
        if "tube_radius" in info:
            lines.append(f"tube radius  {info['tube_radius']:>6.2f} Å")
        if "coil_radius" in info:
            lines.append(f"coil radius  {info['coil_radius']:>6.1f} Å")
            lines.append(f"pitch        {info['pitch']:>6.1f} Å")
            lines.append(f"turns        {info['turns']:>6.2f} "
                         f"({info['periods']} periods)")
        if "junction_kind" in info:
            lines.append(f"junction     {info['junction_kind']:>9s}")
            lines.append(f"tube radius  {info['tube_radius']:>6.1f} Å")
            lines.append(f"arm length   {info['arm_length']:>6.1f} Å")
        if "junction_kind" in info or "schwarzite_kind" in info:
            if "schwarzite_kind" in info:
                lines.append(f"surface      {info['schwarzite_kind']:>9s}")
            lines.append(f"genus        {info['genus']:>6d}")
            counts = info["ring_counts"]
            lines.append("rings        " + ", ".join(
                f"{k}:{v}" for k, v in sorted(counts.items())))
            expected = 6 * info["euler"]
            flag = "ok" if info["ring_deficit"] == expected else "MISMATCH"
            lines.append(f"sum(6-n)     {info['ring_deficit']:>6d}  "
                         f"(6·χ = {expected}) {flag}")
            lines.append(f"parity       {info['parity']:>9s} "
                         f"({info['odd_rings']} odd rings)")
            lines.append(f"antiphase    {info['antiphase_fraction']:>5.1%} "
                         f"({info['antiphase_bonds']} bonds M–M or X–X)")
            lines.append(f"M–X spread   {info['bond_deviation_p95']:>5.1%} p95, "
                         f"{info['bond_deviation_max']:.1%} worst")
        if "roll_strain" in info:
            lines.append(f"roll strain  {info['roll_strain']:>5.1%}")
        if "bend_strain" in info:
            lines.append(f"bend strain  {info['bend_strain']:>5.1%}")
            lines.append(f"total strain {info['total_strain']:>5.1%}")
        lines += [
            "",
            "geometry",
            (f"  M–X    {report['bond_min']:.3f}–{report['bond_max']:.3f} Å"
             f"  (ideal {report['bond_ideal']:.3f})"),
            (f"  metal coord   {report['metal_coordination_min']}–"
             f"{report['metal_coordination_max']}"),
            (f"  chalcogen     {report['chalcogen_coordination_min']}–"
             f"{report['chalcogen_coordination_max']}"),
            f"  X/M ratio     {report['stoichiometry']:.3f}",
        ]
        if info.get("structure_type") in ("tmd_schwarzite", "tmd_junction"):
            # Distance-based coordination is wrong on a saddle: the 2.4 Å
            # bond's cutoff reaches 3.0 Å and sweeps up non-bonded
            # neighbours. The builder kept the real bond graph, so use it.
            lines += [
                "",
                (f"  metal coord   {info['graph_metal_coordination'][0]}–"
                 f"{info['graph_metal_coordination'][1]} (bond graph)"),
                (f"  chalcogen     {info['graph_chalcogen_coordination'][0]}–"
                 f"{info['graph_chalcogen_coordination'][1]} (bond graph)"),
            ]
            from ..tmd.curved import schwarzite_quality

            verdict, why = schwarzite_quality(a)
            lines += ["", f"verdict      {verdict.upper()}", f"  {why}"]
            self.txt_info.configure(state="normal")
            self.txt_info.delete("1.0", "end")
            self.txt_info.insert("1.0", "\n".join(lines))
            self.txt_info.configure(state="disabled")
            return

        # A deliberately terminated ribbon is off-stoichiometry on purpose.
        stoichiometric = info.get("termination", "mixed") == "mixed"
        verdict, why = tmd_quality(report, expect_stoichiometric=stoichiometric,
                                   structure_type=info.get("structure_type"))
        lines += ["", f"verdict      {verdict.upper()}", f"  {why}"]
        if "phase_note" in info:
            lines += ["", f"  {info['phase_note']}"]

        self.txt_info.configure(state="normal")
        self.txt_info.delete("1.0", "end")
        self.txt_info.insert("1.0", "\n".join(lines))
        self.txt_info.configure(state="disabled")

    def _set_status(self, text: str) -> None:
        self.status.config(text=text)

    # ---------------------------------------------------------------- export
    def on_export(self) -> Path | None:
        if self.atoms is None:
            self._show_error("Nothing to export", "Build a structure first.")
            return None
        path = filedialog.asksaveasfilename(
            title="Save render bundle",
            defaultextension=".xyz",
            filetypes=[("XYZ structure", "*.xyz"), ("All files", "*.*")],
            initialfile=f"{self.var_mode_kind.get().replace(' ', '_')}.xyz",
        )
        if not path:
            return None
        stem = Path(path).with_suffix("")
        xyz_path, json_path = write_render_bundle(self.atoms, stem)
        self.last_saved_stem = stem
        extra = " (+ .cif)" if all(self.atoms.get_pbc()) else ""
        self._set_status(f"Saved {xyz_path.name} and {json_path.name}{extra}")
        return stem

    def on_export_cell(self) -> Path | None:
        """Save the structure as a periodic unit cell for a DFT code.

        A separate button from the render bundle because it answers a
        different question. The bundle is for looking at; this is for
        computing with, and the conversion it applies -- vacuum on every
        direction the structure does not repeat in, ``pbc`` true on all
        three -- is what a plane-wave code and a periodic viewer both
        require and what neither can infer.
        """
        if self.atoms is None:
            self._show_error("Nothing to export", "Build a structure first.")
            return None
        path = filedialog.asksaveasfilename(
            title="Save unit cell",
            defaultextension=".cif",
            filetypes=[("Crystallographic Information File", "*.cif"),
                       ("All files", "*.*")],
            initialfile=f"{self.var_mode_kind.get().replace(' ', '_')}.cif",
        )
        if not path:
            return None
        # 3D for the file, whatever the viewer is showing: CIF has no way
        # to say "periodic along z only", so a reader given a 0D or 1D
        # flag either rejects it or invents its own answer. The vacuum in
        # the open directions is what makes that honest, and it is there.
        converted = to_unit_cell(self.atoms, mark="3D")
        written = write_cif(converted, Path(path))
        report = cell_report(converted)
        self._describe_cell(report)
        self._set_status(f"Saved {written.name}")
        return written

    def _describe_cell(self, report: dict) -> None:
        """Show the cell and whether its vacuum is enough to trust."""
        a, b, c = report["lengths"]
        separation = report["image_separation"]
        if separation is None:
            note = "bulk crystal — no vacuum direction to converge"
            colour = OK_GREEN
        elif report["converged"]:
            shown = ">= 20" if separation >= 20.0 else f"{separation:.1f}"
            note = f"images {shown} Å apart across vacuum"
            colour = OK_GREEN
        else:
            note = (f"images only {separation:.1f} Å apart — below "
                    f"{MIN_IMAGE_SEPARATION:.0f} Å they interact")
            colour = WARN_AMBER
        self.lbl_cell.config(
            text=(f"{report['periodicity']} cell {a:.2f} × {b:.2f} × {c:.2f} Å; "
                  f"{note}."),
            foreground=colour)

    # --------------------------------------------------------------- blender
    def _check_blender(self) -> None:
        if self.blender_exe and Path(self.blender_exe).exists():
            return  # a path the user picked by hand wins over auto-detection
        self.blender_exe = find_blender()
        if self.blender_exe:
            self.lbl_blender.config(text=f"Found: {self.blender_exe}")
        elif has_bpy():
            self.lbl_blender.config(
                text="Using the installed bpy module — no separate Blender "
                     "application needed."
            )
        else:
            self.lbl_blender.config(
                text="Blender not found automatically — use “Locate Blender…”, "
                     "or `pip install bpy` to render without installing "
                     "Blender at all."
            )

    def on_locate_blender(self) -> None:
        """Let the user point at blender.exe / the Blender binary directly.

        Needed mainly on Windows, where the installer does not add Blender
        to ``PATH``, and for portable/Steam installations anywhere.
        """
        if os.name == "nt":
            types = [("Blender executable", "blender.exe"), ("All files", "*.*")]
        else:
            types = [("All files", "*.*")]
        path = filedialog.askopenfilename(title="Locate the Blender executable",
                                          filetypes=types)
        if not path:
            return
        self.blender_exe = path
        self.lbl_blender.config(text=f"Using: {path}")
        self._set_status("Blender location set for this session.")

    # ------------------------------------------------------------ render
    def _effective_style(self):
        """The style as it will actually be used, backdrop included.

        A background chosen here replaces the style's own, and that
        changes what the floor checkbox should read -- so the three
        controls are resolved together rather than each assuming the
        others are at their defaults.
        """
        style = _STYLE_DEFS.get_style(self.var_style.get())
        background = self.var_background.get()
        if background != STYLE_DEFAULT_LABEL:
            style = _STYLE_DEFS.with_background(style, background)
        return style

    def _effective_colour_by(self) -> str:
        chosen = self.var_colour_by.get()
        if chosen == STYLE_DEFAULT_LABEL:
            return self._effective_style().default_colour_by
        return chosen

    def _on_style_change(self, event=None) -> None:
        """Describe the chosen combination, and re-sync the floor.

        The floor is a checkbox over a tri-state question -- some styles
        ship one and most do not -- so it is *initialised from the
        style* every time the style or the background changes rather
        than defaulting to off. Left at off it would silently strip
        ``clay_studio`` of the floor the style exists for.
        """
        del event
        style = self._effective_style()
        colour_by = self._effective_colour_by()
        self.var_floor.set(bool(style.background.has_floor))

        summary = _STYLE_DEFS.style_summary(style)
        chosen = []
        if self.var_colour_by.get() != STYLE_DEFAULT_LABEL:
            chosen.append(f"colour by {colour_by} -- "
                          + HELP_LINES.get(f"colour:{colour_by}", ""))
        model = self.var_model.get()
        if model != "style":
            chosen.append(f"model {model} -- "
                          + HELP_LINES.get(f"model:{model}", ""))
        background = self.var_background.get()
        if background != STYLE_DEFAULT_LABEL:
            chosen.append(f"backdrop {background} -- "
                          + HELP_LINES.get(f"background:{background}", ""))
        if chosen:
            summary += "\n\nYou have overridden:\n  " + "\n  ".join(chosen)

        self.txt_style.configure(state="normal")
        self.txt_style.delete("1.0", "end")
        self.txt_style.insert("1.0", summary)
        self.txt_style.configure(state="disabled")

    def on_render(self) -> None:
        stem = self._render_bundle()
        if stem is None:
            return
        out_png = filedialog.asksaveasfilename(
            title="Save rendered image",
            defaultextension=".png",
            filetypes=[("PNG image", "*.png")],
            initialfile=f"{stem.name}_{self.var_style.get()}.png",
        )
        if not out_png:
            return
        cmd = self._render_command(stem, out_png)
        if cmd is None:
            return
        self._set_status("Rendering in Blender (this can take a while)…")
        self.root.update_idletasks()

        def render_worker():
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True,
                                      timeout=3600, check=False)
                ok = proc.returncode == 0 and Path(out_png).exists()
                self._queue_render_result(ok, proc.stderr or proc.stdout, out_png)
            except Exception as exc:  # noqa: BLE001 - reported to the user
                self._queue_render_result(False, str(exc), out_png)

        threading.Thread(target=render_worker, daemon=True).start()

    def on_open_in_blender(self) -> None:
        """Assemble the scene and hand the live Blender window over.

        Not a render: the lights, camera, materials and background are
        built from the style and then the session is the user's, which is
        what adjusting a figure actually needs -- no amount of style
        presets replaces moving the camera by hand. The ``.blend`` is
        saved beside the bundle first, so the session can be reopened
        after it is closed.

        Launched with ``Popen`` rather than ``run``: an interactive
        Blender lives as long as the user wants it to, and waiting for it
        in a thread would leave the GUI reporting a render that is not
        happening.
        """
        stem = self._render_bundle()
        if stem is None:
            return
        blend = stem.with_suffix(".blend")
        cmd = self._render_command(stem, stem.with_suffix(".png"),
                                   interactive=True, render=False,
                                   save_blend=blend)
        if cmd is None:
            return
        try:
            subprocess.Popen(cmd)
        except OSError as exc:
            self._show_error("Could not start Blender", str(exc))
            return
        self._set_status(f"Opened Blender; the scene is saved at "
                         f"{blend.name}.")

    def _render_bundle(self) -> Path | None:
        """Make sure there is a bundle on disk to render, and return it."""
        if self.atoms is None:
            self._show_error("Nothing to render", "Build a structure first.")
            return None
        stem = self.last_saved_stem or self.on_export()
        return stem

    def _render_command(self, stem: Path, out_png, *, interactive: bool = False,
                        render: bool = True, save_blend=None):
        """Build the Blender command line, or report why it cannot be.

        The construction itself is :func:`nanocarbon_lab.render.render_command`
        -- shared with the CLI, so the window and ``nanocarbon render``
        cannot drift -- and this is only the part that needs a window:
        which Blender was located, and how to say so if none was.
        """
        self._check_blender()
        colour_by = (None if self.var_colour_by.get() == STYLE_DEFAULT_LABEL
                     else self.var_colour_by.get())
        background = (None if self.var_background.get() == STYLE_DEFAULT_LABEL
                      else self.var_background.get())
        samples = int(self.var_samples.get() or 0)
        effects = [name for name, var in self.var_effects.items()
                   if var.get()]
        extra = self.var_effect_extra.get().strip()
        effects += [chunk.strip() for chunk in extra.split(";")
                    if chunk.strip()]
        try:
            return render_support.render_command(
                stem.with_suffix(".xyz"), out_png,
                json_path=stem.with_suffix(".json"),
                style=self.var_style.get(),
                mode=self.var_render_mode.get(),
                colour_by=colour_by,
                background=background,
                floor=bool(self.var_floor.get()),
                resolution=(int(self.var_res_x.get()),
                            int(self.var_res_y.get())),
                samples=samples or None,
                save_blend=save_blend,
                render=render,
                blender=self.blender_exe or None,
                interactive=interactive,
                view=self.var_view.get(),
                finish=self.var_finish.get(),
                model=self.var_model.get(),
                detail=(None if self.var_detail.get() == "auto"
                        else self.var_detail.get()),
                seams=self.var_seams.get(),
                bond_finish=self.var_bond_finish.get(),
                bond_colour=self.var_bond_colour.get(),
                engine=self.var_engine.get(),
                quality=(None if self.var_quality.get() == "custom"
                         else self.var_quality.get()),
                effects=effects,
                style_effects=bool(self.var_style_effects.get()),
            )
        except RuntimeError as exc:
            self._show_error(
                "Blender not found" if not interactive
                else "Cannot open Blender",
                f"{exc}\n\nOr export the bundle and run it yourself:\n"
                f"  blender -b -P nanocarbon_lab/blender/render_cnt.py -- "
                f"--xyz {stem.with_suffix('.xyz')} "
                f"--json {stem.with_suffix('.json')} "
                f"--style {self.var_style.get()} --out <image>.png",
            )
            return None

    def _queue_render_result(self, ok: bool, log: str, out_png: str) -> None:
        def report():
            if ok:
                self._set_status(f"Rendered → {Path(out_png).name}")
                self._show_error("Render complete", f"Wrote {out_png}", error=False)
            else:
                self._set_status("Render failed — see the message.")
                self._show_error("Render failed", log[-3000:] or "Unknown error.")

        self.root.after(0, report)

    # ----------------------------------------------------------------- close
    def on_close(self) -> None:
        """Shut the worker down before the window goes away.

        Without this the build subprocess outlives the GUI: it is a daemon
        of the parent interpreter, but the parent does not exit until Tk's
        main loop returns, and a half-finished coil would keep a core busy
        with nothing to report to.
        """
        try:
            self.worker.shutdown()
        finally:
            self.root.destroy()


def main() -> int:
    """Entry point for ``nanocarbon-gui``."""
    # Required before any process is spawned when this is bundled into a
    # frozen executable (PyInstaller and friends); a no-op otherwise.
    multiprocessing.freeze_support()
    root = tk.Tk()
    NanocarbonGUI(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

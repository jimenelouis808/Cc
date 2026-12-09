"""Article figures of the 204-atom coil: structure, XPS site map, mode displacements.

Reads only versioned files: the relaxed structures in ``validation/legion/xps_coil204``
(the geometries every comparison uses) and ``validation/coil204_xps_tb.json``; the mode
figure also needs the Hessians in ``out/doped_raman`` (``doped_raman hessian``)::

    python -m tbkit.recipes.coil_figures estructura     # docs/figuras/coil_estructura.png
    python -m tbkit.recipes.coil_figures xps            # docs/figuras/coil_xps_mapa.png
    python -m tbkit.recipes.coil_figures modos          # docs/figuras/coil_modos_*.png

Two periods are drawn along the axis (z) so the helix reads as a helix; atoms are sorted
by depth and shaded by it. Colours follow docs/GRAFICOS.md (categorical order fixed).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

STRUCTURES = Path("validation/legion/xps_coil204")
XPS = Path("validation/coil204_xps_tb.json")
FIGURES = Path("docs/figuras")
#: The amine's rebuilt geometry was never finished (its Hessian check failed twice), so the
#: figures show the two coils whose rebuild reproduced the published numbers.
NAMES = {"pristine": "sin dopar", "N": "N grafítico"}
ENV_COLOURS = {"pentágono": "#eb6834", "heptágono": "#2a78d6", "solo hexágonos": "#b9b8b0",
               "fuera de anillos": "#b9b8b0"}
ELEMENT_COLOURS = {"N": "#7a3fb5", "H": "#ffffff"}
INK, GRID, SURFACE = "#0b0b0b", "#e1e0d9", "#fcfcfb"
VIEW = (np.array([1.0, 0.35, 0.0]), np.array([0.0, 0.0, 1.0]))   # (viewing direction, up)


# --- Datos: estructura, entornos de anillos y desplazamientos XPS de la coil -------------
def _plt():
    from .validation_figures import _plt as base

    return base()


def structure(name: str):
    from ase.io import read

    return read(STRUCTURES / name / "structure.extxyz")


def environments(name: str) -> dict[int, str]:
    rows = json.loads(XPS.read_text())["structures"][name]["rows"]
    return {m: r["environment"] for r in rows for m in r["members"]}


def shifts(name: str) -> dict[int, float]:
    rows = json.loads(XPS.read_text())["structures"][name]["rows"]
    return {m: r["shift_eV"] for r in rows for m in r["members"] if r["element"] == "C"}


# --- Dibujo: marco de la vista, enlaces, átomos con flechas y caras de anillos coloreadas -
def _frame(d=None):
    up = VIEW[1]
    d = VIEW[0] if d is None else np.asarray(d, float)
    d = d / np.linalg.norm(d)
    right = np.cross(up, d)
    right /= np.linalg.norm(right)
    return d, right, np.cross(d, right)


def _bonds(atoms, cutoff=1.75):
    from ase.neighborlist import neighbor_list

    i, j, offsets = neighbor_list("ijS", atoms, cutoff)
    keep = i < j
    return i[keep], j[keep], offsets[keep]


def draw(ax, atoms, colours, periods=2, size=34.0, edge=None, arrows=None, arrow_scale=1.0):
    """Atoms of ``periods`` cells along z, bonds, optional per-atom arrows (Å)."""
    d, right, up = _frame()
    cell_z = atoms.cell[2]
    centre = atoms.positions.mean(axis=0)
    pts, cols, depth, which = [], [], [], []
    for p in range(periods):
        shift = cell_z * (p - (periods - 1) / 2)
        pos = atoms.positions - centre + shift
        pts.append(np.c_[pos @ right, pos @ up])
        depth.append(pos @ d)
        cols += list(colours)
        which.append(np.arange(len(atoms)))
    xy = np.vstack(pts)
    depth = np.concatenate(depth)
    which = np.concatenate(which)
    i, j, off = _bonds(atoms)
    for p in range(periods):
        shift = cell_z * (p - (periods - 1) / 2)
        a = atoms.positions[i] - centre + shift
        b = atoms.positions[j] - centre + shift + off @ atoms.cell
        for u, v in zip(a, b):
            ax.plot([u @ right, v @ right], [u @ up, v @ up], color="#8f8e88", lw=0.6,
                    zorder=1, solid_capstyle="round")
    norm = (depth - depth.min()) / np.ptp(depth)
    order = np.argsort(-depth)          # far first
    ax.scatter(xy[order, 0], xy[order, 1], s=size * (0.55 + 0.45 * (1 - norm[order])),
               c=[cols[k] for k in order], edgecolors=edge or "#3d3c38", linewidths=0.4,
               alpha=None, zorder=2)
    if arrows is not None:
        for p in range(periods):
            shift = cell_z * (p - (periods - 1) / 2)
            pos = atoms.positions - centre + shift
            v = arrows * arrow_scale
            ax.quiver(pos @ right, pos @ up, v @ right, v @ up, angles="xy",
                      scale_units="xy", scale=1.0, width=0.0035, color=INK, zorder=3)
    ax.set_aspect("equal")
    ax.axis("off")
    return xy, which


RING_COLOURS = {5: "#eb6834", 6: "#d9d8d0", 7: "#2a78d6"}


def facing(atoms, index: int):
    """Viewing direction that puts atom ``index`` on the near wall (seen from outside)."""
    r = atoms.positions[index] - atoms.positions.mean(axis=0)
    r[2] = 0.0
    return -r / np.linalg.norm(r)


def draw_faces(ax, atoms, periods=2, highlight=(), view=None):
    """Rings as filled polygons (5 orange, 6 grey, 7 blue), far ones first and paler;
    heteroatoms and H as dots on top, larger."""
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Polygon

    from ..sites import ring_cycles

    d, right, up = _frame(view)
    cell = np.asarray(atoms.cell)
    centre = atoms.positions.mean(axis=0)
    faces = []
    for path, offsets in ring_cycles(atoms, 7):
        pos = atoms.positions[list(path)] + np.asarray(offsets) @ cell
        for p in range(periods):
            q = pos - centre + cell[2] * (p - (periods - 1) / 2)
            faces.append((float((q @ d).mean()), len(path), np.c_[q @ right, q @ up]))
    depths = np.array([f[0] for f in faces])
    lo, hi = depths.min(), depths.max()
    for depth, size, xy in sorted(faces, key=lambda f: -f[0]):
        t = (depth - lo) / (hi - lo)            # 0 near, 1 far
        rgb = np.array(to_rgb(RING_COLOURS.get(size, "#d9d8d0")))
        rgb = rgb + (1 - rgb) * 0.55 * t        # far rings fade toward white
        ax.add_patch(Polygon(xy, closed=True, fc=rgb, ec="#3d3c38", lw=0.5,
                             joinstyle="round", zorder=1))
    symbols = atoms.get_chemical_symbols()
    extra = [k for k, sym in enumerate(symbols) if sym != "C"] + list(highlight)
    i, j, off = _bonds(atoms)
    for p in range(periods):
        shift = cell[2] * (p - (periods - 1) / 2)
        for a, b, o in zip(i, j, off):
            if a in extra or b in extra:
                u = atoms.positions[a] - centre + shift
                v = atoms.positions[b] - centre + shift + o @ cell
                ax.plot([u @ right, v @ right], [u @ up, v @ up], color=INK, lw=1.4, zorder=3)
        for k in extra:
            u = atoms.positions[k] - centre + shift
            ax.scatter([u @ right], [u @ up], s=60 if symbols[k] != "H" else 30,
                       c=ELEMENT_COLOURS.get(symbols[k], INK), edgecolors=INK,
                       linewidths=0.8, zorder=4)
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.axis("off")


# --- Figura 1: la estructura con los anillos por tamaño ----------------------------------
def figure_structure(plt, out: Path = FIGURES / "coil_estructura.png") -> Path:
    fig, axes = plt.subplots(1, len(NAMES), figsize=(4 * len(NAMES), 6.2), constrained_layout=True)
    reference = structure("N")
    view = facing(reference, reference.get_chemical_symbols().index("N"))
    for ax, (name, label) in zip(axes, NAMES.items()):
        atoms = structure(name)
        if name == "amine":
            view = facing(atoms, atoms.get_chemical_symbols().index("N"))
        draw_faces(ax, atoms, view=view)
        ax.set_title(label, loc="left")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [Patch(fc=RING_COLOURS[5], ec="#3d3c38", label="pentágono"),
               Patch(fc=RING_COLOURS[6], ec="#3d3c38", label="hexágono"),
               Patch(fc=RING_COLOURS[7], ec="#3d3c38", label="heptágono"),
               *[Line2D([], [], marker="o", ls="", ms=8, mfc=c, mec=INK, label=k)
                 for k, c in (("N", ELEMENT_COLOURS["N"]), ("H", ELEMENT_COLOURS["H"]))]]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


# --- Figura 2: mapa de desplazamientos C 1s sobre la pared cercana ----------------------
def figure_xps(plt, out: Path = FIGURES / "coil_xps_mapa.png") -> Path:
    """Rings in grey, every C of the near wall coloured by its C 1s shift."""
    from matplotlib import colormaps
    from matplotlib.colors import TwoSlopeNorm

    cmap = colormaps["RdBu_r"]
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-1.0, vmax=1.0)
    fig, axes = plt.subplots(1, len(NAMES), figsize=(4 * len(NAMES), 6.6), constrained_layout=True)
    reference = structure("N")
    view = facing(reference, reference.get_chemical_symbols().index("N"))
    saved = dict(RING_COLOURS)
    RING_COLOURS.update({5: "#f1f0ea", 6: "#f1f0ea", 7: "#f1f0ea"})
    try:
        for ax, (name, label) in zip(axes, NAMES.items()):
            atoms = structure(name)
            if name == "amine":
                view = facing(atoms, atoms.get_chemical_symbols().index("N"))
            draw_faces(ax, atoms, view=view)
            d, right, up = _frame(view)
            centre = atoms.positions.mean(axis=0)
            s_ = shifts(name)
            for p in range(2):
                pos = atoms.positions - centre + atoms.cell[2] * (p - 0.5)
                depth = pos @ d
                near = [k for k in s_ if depth[k] < np.median(depth)]
                ax.scatter(pos[near] @ right, pos[near] @ up, s=26,
                           c=[cmap(norm(np.clip(s_[k], -1, 1))) for k in near],
                           edgecolors="#3d3c38", linewidths=0.4, zorder=5)
            ax.set_title(label, loc="left")
    finally:
        RING_COLOURS.clear()
        RING_COLOURS.update(saved)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    bar = fig.colorbar(sm, ax=axes, orientation="horizontal", fraction=0.035, pad=0.02,
                       aspect=50)
    bar.set_label("C 1s respecto a la media sin dopar (eV); tbkit, método del hueco, sin "
                  "calibrar; solo la pared frontal")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


# --- Figura 3: los modos que vale la pena dibujar y sus desplazamientos ------------------
def pick_modes(name: str) -> list[tuple[str, int]]:
    """(label, mode index) of the modes worth drawing, chosen from doped_raman's results:
    the strongest Raman line at 2.33 eV (G region), the strongest breathing-weighted line in
    1100-1450 cm⁻¹ (what the D estimate is made of) and, with a dopant, the mode with the
    largest share on it (N, its H and the C bonded to it) above 300 cm⁻¹."""
    from . import doped_raman as dr

    result = dr.raman(name)
    vib = dr.vibrations(name)
    report = json.loads((dr.WORK / "report.json").read_text())[name]
    f = np.asarray(result.frequencies)
    act = np.asarray(result.activities[list(dr.LASERS_EV).index(2.33)])
    b = np.asarray(report["breathing_B"])
    modes = np.asarray(result.mode_indices)
    out = [(f"más intensa a 2,33 eV · {f[np.argmax(act)]:.0f} cm⁻¹", int(modes[np.argmax(act)]))]
    window = (f > 1100) & (f < 1450)
    k = np.argmax(np.where(window, act * b, -1))
    out.append((f"región D, más respiración × intensidad · {f[k]:.0f} cm⁻¹", int(modes[k])))
    symbols = vib.atoms.get_chemical_symbols()
    hetero = [i for i, sym in enumerate(symbols) if sym != "C"]
    if hetero:
        from ase.neighborlist import neighbor_list

        i, j = neighbor_list("ij", vib.atoms, 1.6)
        group = sorted(set(hetero) | {int(b_) for a_, b_ in zip(i, j) if a_ in hetero})
        e = np.asarray(vib.eigenvectors)
        share = (e[:, group] ** 2).sum(axis=(1, 2)) / (e ** 2).sum(axis=(1, 2))
        freqs = np.asarray(vib.frequencies)
        share[freqs < 300] = 0
        if name == "amine":
            share[freqs > 1700] = 0         # the X-H stretches are the obvious ones
        m = int(np.argmax(share))
        out.append((f"más localizado en el dopante ({share[m]:.0%}) · {freqs[m]:.0f} cm⁻¹", m))
    return out


def figure_modes(plt, names=("pristine", "N"),
                 out: Path = FIGURES / "coil_modos_flechas.png") -> Path:
    """Each mode seen from the side of its largest displacement: atoms of the near wall
    coloured and sized by amplitude (e/√m, max = 1), arrows where it exceeds 0.3 (largest
    arrow 1.8 Å, projected on the page)."""
    from . import doped_raman as dr

    names = [n for n in names if (dr.WORK / n / "hessian.npy").exists()]
    rows = [(n, pick_modes(n)) for n in names]
    ncol = max(len(m) for _, m in rows)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(4.0 * ncol, 4.6 * len(rows)),
                             constrained_layout=True, squeeze=False)
    saved = dict(RING_COLOURS)
    RING_COLOURS.update({5: "#f6d2c0", 6: "#f1f0ea", 7: "#cfe0f5"})
    try:
        for (name, modes), row in zip(rows, axes):
            vib = dr.vibrations(name)
            atoms = vib.atoms
            for ax, (label, m) in zip(row, modes):
                u = np.asarray(vib.modes[m]).reshape(-1, 3)
                amp = np.linalg.norm(u, axis=1)
                view = facing(atoms, int(np.argmax(amp)))
                draw_faces(ax, atoms, periods=1, view=view)
                d, right, up = _frame(view)
                centre = atoms.positions.mean(axis=0)
                pos = atoms.positions - centre
                near = pos @ d < np.median(pos @ d)
                amp = amp / amp.max()
                ax.scatter((pos @ right)[near], (pos @ up)[near], s=10 + 70 * amp[near],
                           c=amp[near], cmap="Oranges", vmin=0, vmax=1, edgecolors="#3d3c38",
                           linewidths=0.3, zorder=5)
                big = near & (amp > 0.3)
                v = u / np.linalg.norm(u, axis=1).max() * 1.8
                ax.quiver((pos @ right)[big], (pos @ up)[big], (v @ right)[big], (v @ up)[big],
                          angles="xy", scale_units="xy", scale=1.0, width=0.007,
                          color=INK, zorder=6)
                ax.set_title(f"{NAMES[name]}\n{label}", loc="left", fontsize=9)
            for ax in row[len(modes):]:
                ax.axis("off")
    finally:
        RING_COLOURS.clear()
        RING_COLOURS.update(saved)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


# --- Programa principal ---------------------------------------------------------------------
def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("figura", choices=("estructura", "xps", "modos", "todas"))
    args = parser.parse_args(argv)
    plt = _plt()
    if args.figura in ("estructura", "todas"):
        print(figure_structure(plt))
    if args.figura in ("xps", "todas"):
        print(figure_xps(plt))
    if args.figura in ("modos", "todas"):
        print(figure_modes(plt))


if __name__ == "__main__":
    main()

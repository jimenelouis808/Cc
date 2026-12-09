"""Figures of the CO2 report: depth-shaded ball-and-stick renders (matplotlib only).

    python figuras.py finalistas | grupos | instantanea

finalistas.png: C168, Goldberg P GC(2,0) and the D knee down a cell axis (catalogo/xyz).
grupos.png: the ten DFT fragments with their group (tbkit/estudios/pared_co2/fragmentos,
read as files). instantanea_c168.png: the last GCMC configuration of C168 at 1 bar
(cribado_CO2/configuraciones, not versioned: rerun gcmc_humos.py to regenerate it).
There is no ray tracer in the cloud container, so this is a painter's-algorithm render.
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from ase.io import read  # noqa: E402

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
COL = {"C": (0.42, 0.42, 0.44), "H": (0.93, 0.93, 0.93), "N": (0.19, 0.31, 0.97),
       "O": (0.90, 0.10, 0.10), "B": (1.00, 0.55, 0.55)}
RAD = {"C": 0.38, "H": 0.25, "N": 0.40, "O": 0.40, "B": 0.42}
BOND = {frozenset(p): d for p, d in [(("C", "C"), 1.75), (("C", "H"), 1.25), (("C", "O"), 1.6),
                                      (("O", "H"), 1.15), (("C", "N"), 1.6), (("C", "B"), 1.75),
                                      (("N", "H"), 1.15), (("B", "O"), 1.6)]}


def rot_to(v, target=np.array([0.0, 1.0, 0.0])):
    v = v / np.linalg.norm(v)
    a = np.cross(v, target)
    s, c = np.linalg.norm(a), v @ target
    if s < 1e-8:
        return np.eye(3)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]) / s
    ang = np.arctan2(s, c)
    return np.eye(3) + np.sin(ang) * k + (1 - np.cos(ang)) * k @ k


def rx(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def draw(ax, pos, sym, hi=(), scale=1.0, fade=0.55, bonds=True, wall_alpha=1.0, lw=1.2):
    """pos already rotated: x right, y up, z toward viewer."""
    pos = np.asarray(pos)
    z = pos[:, 2]
    zn = (z - z.min()) / (np.ptp(z) + 1e-9)
    hi = set(hi)
    items = []
    if bonds:
        d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
        n = len(pos)
        for i in range(n):
            for j in range(i + 1, n):
                cut = BOND.get(frozenset((sym[i], sym[j])))
                if cut and d[i, j] < cut:
                    items.append(((z[i] + z[j]) / 2 - 0.01, "b", i, j))
    for i in range(len(pos)):
        items.append((z[i], "a", i, None))
    items.sort(key=lambda t: t[0])
    for _, kind, i, j in items:
        if kind == "b":
            shade = fade + (1 - fade) * (zn[i] + zn[j]) / 2
            for k, (a, b) in enumerate(((i, j), (j, i))):
                mid = (pos[a] + pos[b]) / 2
                c = np.array(COL[sym[a]]) * shade
                emph = a in hi or b in hi
                ax.plot([pos[a, 0], mid[0]], [pos[a, 1], mid[1]], color=c, lw=lw * (1.8 if emph else 1),
                        solid_capstyle="round", zorder=1, alpha=1 if emph else wall_alpha)
        else:
            shade = fade + (1 - fade) * zn[i]
            r = RAD[sym[i]] * scale * (1.35 if i in hi else 1)
            base = np.array(COL[sym[i]])
            c = base * shade + (1 - shade) * 0.15
            alpha = 1 if (i in hi or sym[i] != "C") else wall_alpha
            ax.add_patch(plt.Circle(pos[i, :2], r, color=np.clip(c, 0, 1), ec=(0.1, 0.1, 0.1, 0.6 * alpha),
                                    lw=0.4, zorder=2, alpha=alpha))
            ax.add_patch(plt.Circle(pos[i, :2] + r * np.array([-0.3, 0.3]), r * 0.35,
                                    color=(1, 1, 1, 0.35 * alpha), lw=0, zorder=2))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.autoscale_view()


def finalists():
    names = [("goldberg-diamond_m1n1", "C168", "S0 = 16.3 · LCD 6.6 Å", (1, 1, 1), 9.0),
             ("goldberg-primitive_m2n0", "Goldberg P GC(2,0)", "S0 = 11.3 · LCD 9.2 Å", (2, 2, 1), None),
             ("knee-schwarzite-diamond_k18_r5", "rodilla D k18", "S0 = 13.1 · LCD 11.2 Å", (1, 1, 1), 12.0)]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.6))
    for ax, (n, title, sub, rep, slab) in zip(axes, names):
        a = read(ROOT / "catalogo" / "xyz" / f"{n}.xyz")
        a.wrap()
        a = a.repeat(rep)
        p = a.get_positions()
        view = a.cell.array[2] / np.linalg.norm(a.cell.array[2])
        R = rx(np.radians(6)) @ ry(np.radians(6)) @ rot_to(view, np.array([0.0, 0.0, 1.0]))
        p = (p - p.mean(0)) @ R.T
        sym = a.get_chemical_symbols()
        if slab:
            keep = np.abs(p[:, 2] - np.median(p[:, 2])) < slab / 2
            p, sym = p[keep], [s for s, k in zip(sym, keep) if k]
        draw(ax, p, sym, scale=0.8, fade=0.08, bonds=True, lw=0.6)
        if slab:
            ax.text(0.5, -0.02, f"lámina de {slab:.0f} Å", transform=ax.transAxes, ha="center", fontsize=10, color="0.4")
        ax.set_title(f"{title}\n{sub}", fontsize=12)
        print(n, len(a))
    fig.tight_layout()
    fig.savefig(OUT / "finalistas.png", dpi=150, facecolor="white")


def groups():
    frag = ROOT / "packages" / "tbkit" / "estudios" / "pared_co2" / "fragmentos"
    chems = [("Npir", "N piridínico"), ("OH", "–OH"), ("COOH", "–COOH"), ("epoxi", "epóxido"),
             ("B", "B sustitucional")]
    walls = [("C168", "C168"), ("GoldbergP", "Goldberg P")]
    fig, axes = plt.subplots(2, 5, figsize=(16, 7.0))
    for r, (w, wl) in enumerate(walls):
        for c, (ch, cl) in enumerate(chems):
            f = next(frag.glob(f"{w}_{ch}_*.extxyz"))
            a = read(f)
            p = a.get_positions()
            sym = a.get_chemical_symbols()
            mod = list(a.info["modificacion"])
            # Atoms of the group: the modification plus its non-C neighbours.
            hi = set(mod)
            for i in mod:
                for j in range(len(a)):
                    if sym[j] != "C" and sym[j] != "H" and np.linalg.norm(p[i] - p[j]) < 1.7:
                        hi.add(j)
                    if sym[j] == "H" and sym[i] in "ON" and np.linalg.norm(p[i] - p[j]) < 1.15:
                        hi.add(j)
            if ch in ("Npir", "B"):
                # A substitution sits in the wall: tilt so its ring faces the viewer.
                normal = p[mod].mean(0) - p.mean(0)
                R = rx(np.radians(-55)) @ rot_to(normal)
            else:
                normal = p[mod].mean(0) - p.mean(0)
                R = rx(np.radians(-20)) @ rot_to(normal)
            q = (p - p[mod].mean(0)) @ R.T
            keep = np.linalg.norm(q[:, :2], axis=1) < 7.5
            idx = np.flatnonzero(keep)
            remap = {int(i): k for k, i in enumerate(idx)}
            draw(axes[r, c], q[idx], [sym[i] for i in idx], hi=[remap[i] for i in hi if i in remap],
                 scale=1.0, fade=0.35, wall_alpha=0.75, lw=1.4)
            axes[r, c].set_title(f"{wl} · {cl}", fontsize=12)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", ms=11, mfc=COL[e], mec="0.2", label=lab)
               for e, lab in [("C", "C"), ("H", "H (tapa o grupo)"), ("N", "N"), ("O", "O"), ("B", "B")]]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "grupos.png", dpi=150, facecolor="white")


def snapshot():
    cfg = ROOT / "packages" / "carbonforge" / "cribado_CO2" / "configuraciones" / "goldberg-diamond_m1n1_steele_1bar.json"
    mols = json.loads(cfg.read_text())
    a = read(ROOT / "catalogo" / "xyz" / "goldberg-diamond_m1n1.xyz").repeat((2, 2, 2))
    wall = a.get_positions()
    sites = [(m["species"], np.array(m["sites"])) for m in mols]
    cell = a.cell.array
    view = cell[0] / np.linalg.norm(cell[0])
    R = rot_to(view, np.array([0.0, 0.0, 1.0]))
    w = wall @ R.T
    zc = np.median(w[:, 2])
    half = 6.0
    sel = np.abs(w[:, 2] - zc) < half
    pos, sym, hi = list(w[sel]), ["C"] * int(sel.sum()), []
    nco2 = nn2 = 0
    for sp, s in sites:
        q = s @ R.T
        if abs(q.mean(0)[2] - zc) > half:
            continue
        if sp == "CO2":
            nco2 += 1
            for k, e in enumerate(("O", "C", "O")):
                hi.append(len(pos))
                pos.append(q[k])
                sym.append(e if k != 1 else "Cm")
        else:
            nn2 += 1
            for k in range(len(q)):
                if len(q) == 3 and k == 1:
                    continue
                hi.append(len(pos))
                pos.append(q[k])
                sym.append("Nm")
    COL["Cm"] = (0.15, 0.15, 0.15)
    RAD["Cm"] = 0.42
    COL["Nm"] = (0.19, 0.31, 0.97)
    RAD["Nm"] = 0.45
    BOND[frozenset(("Cm", "O"))] = 1.3
    BOND[frozenset(("Nm",))] = 1.3
    pos = np.array(pos)
    fig, ax = plt.subplots(figsize=(8, 8))
    draw(ax, pos, sym, hi=hi, scale=1.0, fade=0.3, wall_alpha=0.35, lw=0.8)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", ms=11, mfc=COL["O"], mec="0.2", label="CO₂ (O rojo, C negro)"),
               Line2D([], [], marker="o", ls="", ms=11, mfc=COL["Nm"], mec="0.2", label="N₂"),
               Line2D([], [], marker="o", ls="", ms=9, mfc=COL["C"], mec="0.2", alpha=0.4, label="pared de C168")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, frameon=False, fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "instantanea_c168.png", dpi=150, facecolor="white")
    print("slab molecules: CO2", nco2, "N2", nn2, "of", len(mols))


if __name__ == "__main__":
    {"finalistas": finalists, "grupos": groups, "instantanea": snapshot}[sys.argv[1]]()

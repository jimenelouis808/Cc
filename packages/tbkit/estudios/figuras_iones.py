"""Figuras de estructuras del estudio de Na, K y Ca en carbones curvos (paso 4).

    ../../.venv/bin/python estudios/figuras_iones.py estudios/dft_iones estudios/figuras_iones

Dibuja con matplotlib (sin POV-Ray): carbono en gris con sus enlaces, el metal como esfera
grande con su color CPK. En las celdas 3D se recorta una esfera alrededor del metal para que
la cavidad se vea; el sombreado por profundidad da el relieve.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from ase.io import read  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

# --- Colores y radios de dibujo (CPK de Jmol para los metales) -------------------------------
COLOR = {"C": "#909090", "Na": "#AB5CF2", "K": "#8F40D4", "Ca": "#3DCC00"}
RADIUS = {"C": 0.32, "Na": 0.95, "K": 1.15, "Ca": 1.0}
BOND = 1.8


def geometry(folder):
    """Última geometría DFT de una carpeta (la relajada si existe, si no la de partida)."""
    final = ROOT / folder / "tareas" / "relax" / "final.extxyz"
    return read(final if final.exists() else ROOT / folder / "estructura.extxyz")


def rotation(view, up=(0, 0, 1)):
    """Matriz que pone la dirección de vista en -z de pantalla y 'up' hacia arriba."""
    w = np.asarray(view, float)
    w /= np.linalg.norm(w)
    u = np.cross(up, w)
    if np.linalg.norm(u) < 1e-6:
        u = np.cross((0, 1, 0), w)
    u /= np.linalg.norm(u)
    v = np.cross(w, u)
    return np.array([u, v, w])


# --- Recorte: átomos a menos de R del metal, con la imagen mínima -----------------------------
def around_metal(atoms, radius):
    metal = len(atoms) - 1
    d = atoms.get_distances(metal, range(len(atoms)), mic=True, vector=True)
    keep = np.linalg.norm(d, axis=1) < radius
    pos = atoms.positions[metal] + d[keep]
    sym = np.array(atoms.get_chemical_symbols())[keep]
    return pos - atoms.positions[metal], sym


# --- Dibujo de una escena: enlaces y esferas de atrás hacia adelante --------------------------
def draw(ax, pos, sym, view, up=(0, 0, 1), extra=(), title="", label_metal=None, crad=None, lw=1.6):
    rot = rotation(view, up)
    p = pos @ rot.T
    depth = p[:, 2]
    span = max(np.ptp(depth), 1e-6)
    shade = 0.45 + 0.55 * (depth - depth.min()) / span        # cerca = claro, lejos = oscuro
    carbons = np.where(sym == "C")[0]
    # enlaces C-C por distancia en las posiciones ya desenvueltas
    cp = pos[carbons]
    dist = np.linalg.norm(cp[:, None] - cp[None], axis=2)
    i, j = np.where(np.triu((dist < BOND) & (dist > 0.5)))
    order = np.argsort((depth[carbons[i]] + depth[carbons[j]]) / 2)
    for k in order:
        a, b = carbons[i[k]], carbons[j[k]]
        g = 0.75 - 0.45 * (shade[a] + shade[b]) / 2
        ax.plot(p[[a, b], 0], p[[a, b], 1], color=(g, g, g), lw=lw, zorder=depth[[a, b]].mean())
    for n in np.argsort(depth):
        s = sym[n]
        r = RADIUS.get(s, 0.5) if (s != "C" or crad is None) else crad
        if s == "C":
            g = 0.78 - 0.4 * shade[n]
            col = (g, g, g)
        else:
            col = COLOR.get(s, "#cc3333")
        ax.add_patch(Circle(p[n, :2], r, facecolor=col, edgecolor="#333333", lw=0.6,
                            zorder=depth[n] + (50 if s != "C" else 0)))
        if s != "C" and label_metal:
            ax.text(p[n, 0], p[n, 1], label_metal, ha="center", va="center", color="white",
                    fontsize=9, weight="bold", zorder=200)
    for xyz, col, r, text in extra:                           # puntos añadidos (sitios, caminos)
        q = rotation(view, up) @ np.asarray(xyz)
        ax.add_patch(Circle(q[:2], r, facecolor=col, edgecolor="#222222", lw=0.6, zorder=150))
        if text:
            ax.text(q[0], q[1], text, ha="center", va="center", color="white", fontsize=8,
                    weight="bold", zorder=201)
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.axis("off")
    ax.set_title(title, fontsize=10)


def save(fig, name):
    fig.savefig(OUT / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("escrita", OUT / name)


def nearest(atoms):
    metal = len(atoms) - 1
    return atoms.get_distances(metal, range(metal), mic=True).min()


# --- Figura 1: validación, M sobre grafeno y en P GC(1,0) ------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(10, 7))
for col, m in enumerate(["Na", "K", "Ca"]):
    a = geometry(f"grafeno_4x4_{m}")
    a = a.repeat((1, 1, 1))
    pos, sym = around_metal(a, 6.5)
    draw(axes[0, col], pos, sym, view=(0.0, -1.0, 0.45), title=f"grafeno 4×4 + {m}\nM–C {nearest(a):.2f} Å")
    folder = "P_GC10_Na_s1" if m == "Na" else f"P_GC10_{m}_s1_dist"
    a = geometry(folder)
    pos, sym = around_metal(a, 6.0)
    draw(axes[1, col], pos, sym, view=(1, 0.8, 0.6), title=f"P GC(1,0) + {m}\nM–C {nearest(a):.2f} Å")
save(fig, "fig1_validacion.png")

# --- Figura 2: celda de diamond GC(1,0) con los sitios s1, s2 y se del Na ---------------------
host = geometry("Dtb_GC10")
cell_pos = host.positions - host.cell.sum(axis=0) / 2
sites = {}
for s in ("s1", "s2", "se"):
    a = geometry(f"Dtb_GC10_Na_{s}")
    sites[s] = a.positions[-1] - host.cell.sum(axis=0) / 2
fig, ax = plt.subplots(figsize=(7.5, 7.5))
extra = [(sites["s1"], COLOR["Na"], 0.9, "s1"), (sites["s2"], "#5c8de0", 0.9, "s2"),
         (sites["se"], "#e07b39", 0.9, "se")]
draw(ax, cell_pos, np.array(host.get_chemical_symbols()), view=(1, -1, 0.15), up=(1, 1, 1),
     extra=extra, crad=0.2, lw=1.0,
     title="diamond GC(1,0), 224 C: sitios del Na (DFT relajado)\n(s1 y s2 en la diagonal del cubo; se en el otro laberinto)")
save(fig, "fig2_diamond_sitios.png")

# --- Figura 3: entorno de cada sitio en diamond GC(1,0) (Na s1, s2, se; K s1) ----------------
fig, axes = plt.subplots(1, 4, figsize=(14, 4))
for ax, folder, lab in zip(axes, ["Dtb_GC10_Na_s1", "Dtb_GC10_Na_s2", "Dtb_GC10_Na_se",
                                  "Dtb_GC10_K_s1"],
                           ["Na en s1", "Na en s2", "Na en se", "K en s1"]):
    a = geometry(folder)
    pos, sym = around_metal(a, 6.5)
    draw(ax, pos, sym, view=(1, 1, 1), up=(0, 0, 1),
         title=f"{lab}\nM–C mín {nearest(a):.2f} Å")
save(fig, "fig3_diamond_entornos.png")

# --- Figura 4: caminos NEB dentro del canal (Na s1→s2→s1′ y K s1→s1′) -------------------------
neb = ROOT / "neb"
paths = {"Na": [], "K": []}
for sub in ("s1-s2", "s2-s1b"):
    paths["Na"] += [img.positions[-1] for img in read(neb / sub / "camino_final.extxyz", ":")]
paths["K"] = [img.positions[-1] for img in read(neb / "K_s1-K_s1b" / "camino_final.extxyz", ":")]
centre = (paths["Na"][0] + paths["Na"][-1]) / 2
vec = host.positions - centre
vec -= np.round(vec @ np.linalg.inv(host.cell)) @ host.cell
keep = np.linalg.norm(vec, axis=1) < 8.0
fig, axes = plt.subplots(1, 2, figsize=(12, 6))
for ax, m, col in zip(axes, ["Na", "K"], [COLOR["Na"], COLOR["K"]]):
    last = len(paths[m]) - 1
    names = {0: "s1", last: "s1′", last // 2: "s2"}
    extra = [(p - centre, col, 0.55 if n not in names else 0.85, names.get(n, ""))
             for n, p in enumerate(paths[m])]
    barrier = {"Na": "0.34", "K": "1.27"}[m]
    draw(ax, vec[keep], np.array(["C"] * keep.sum()), view=(1, -1, 0), up=(1, 1, 1),
         extra=extra, title=f"NEB del {m} por el canal s1 → s2 → s1′ (barrera {barrier} eV)")
save(fig, "fig4_caminos_neb.png")

# --- Figura 5: goldberg-primitive m2n1, sitios s1 y s2 (puntos simples) ----------------------
fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
for ax, s in zip(axes, ["s2", "s1"]):
    a = geometry(f"Ptb_GC21_Na_{s}")
    pos, sym = around_metal(a, 7.0)
    draw(ax, pos, sym, view=(1, 1, 1), title=f"m2n1 (336 C), Na en {s}\nNa–C mín {nearest(a):.2f} Å")
save(fig, "fig5_m2n1.png")

# --- Figura opcional: Ca en diamond GC(1,0), si ya hay geometría relajada ---------------------
# s1d es el mínimo verdadero del Ca, desplazado de s1 hacia s2 (relajado desde el NEB).
CA_LABEL = {"s1": "Ca en s1 (centro)", "s1d": "Ca en su mínimo (s1 → s2)", "s2": "Ca en s2 (paso)"}
done = [s for s in ("s1", "s1d", "s2")
        if (ROOT / f"Dtb_GC10_Ca_{s}" / "tareas" / "relax" / "final.extxyz").exists()]
if done:
    fig, axes = plt.subplots(1, len(done), figsize=(4.5 * len(done), 4.5), squeeze=False)
    for ax, s in zip(axes[0], done):
        a = geometry(f"Dtb_GC10_Ca_{s}")
        pos, sym = around_metal(a, 6.5)
        draw(ax, pos, sym, view=(1, 1, 1), title=f"{CA_LABEL[s]}\nCa–C mín {nearest(a):.2f} Å")
    save(fig, "fig6_diamond_ca.png")

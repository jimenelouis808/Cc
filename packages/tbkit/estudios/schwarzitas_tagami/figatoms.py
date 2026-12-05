"""Lee las figuras .fig de MATLAB del material suplementario de Tagami (2014) y extrae los
átomos (centro de cada esfera), los enlaces y los anillos; guarda los átomos en *_atoms.npy."""
import sys, glob, json
import numpy as np
from scipy.io import loadmat
from collections import Counter

# --- Recorre el árbol de objetos de la figura: esfera = átomo, línea 3D = enlace,
# polígono = anillo (por su número de vértices) ------------------------------------------
def walk(n, out):
    t = getattr(n, "type", "?"); p = getattr(n, "properties", None)
    if p is not None:
        names = p._fieldnames
        if t == "graph3d.surfaceplot":
            out["atoms"].append([np.mean(getattr(p, k)) for k in ("XData", "YData", "ZData")])
            out["radius"].append(np.ptp(getattr(p, "XData")) / 2)
        elif t == "graph2d.lineseries" and "ZData" in names:
            out["bonds"].append(np.array([getattr(p, k) for k in ("XData", "YData", "ZData")]).T)
        elif t == "patch":
            out["rings"].append(np.asarray(getattr(p, "Vertices")).shape[0])
    ch = getattr(n, "children", None)
    if ch is None: return
    for c in (ch.ravel() if isinstance(ch, np.ndarray) else [ch]): walk(c, out)

# --- Cada figura: extrae, resume (átomos, longitudes de enlace, anillos) y guarda ----------
for f in sorted(glob.glob(sys.argv[1] + "/*.fig")):
    out = {"atoms": [], "bonds": [], "rings": [], "radius": []}
    walk(loadmat(f, squeeze_me=True, struct_as_record=False)["hgS_070000"], out)
    A = np.array(out["atoms"]); B = np.array(out["bonds"])
    bl = np.linalg.norm(B[:, 0] - B[:, 1], axis=1)
    print(f.split("-")[-1], "atoms", len(A), "ext", np.round(A.min(0), 2), np.round(A.max(0), 2), "bonds", len(B), "len", round(bl.min(), 3), round(bl.mean(), 3), round(bl.max(), 3), "rings", dict(Counter(out["rings"])))
    np.save(f.replace(".fig", "_atoms.npy"), A)

"""Bandas de las schwarzitas de Tagami con el modelo π o Xu: gap (camino Γ-X-R-M-Γ-R más una
malla 7×7×7) y dónde están el máximo de valencia y el mínimo de conducción.

    python tagami_bands.py {xu|pi} 6-1-1-p 8-4-2-p ..."""
import sys, json
import numpy as np
from ase.io import read
from tbkit.params import pi_model, xu_carbon
from tbkit.hamiltonian import System
from tbkit.solver import diagonalise
S = "/tmp/claude-0/-home-user-Cc/0495242d-7cd2-5e51-b6e4-d3296f40ec00/scratchpad/elec/"
model_name = sys.argv[1]
# --- Camino de puntos k (16 por tramo) y malla para no perder extremos fuera del camino ---
pts = {"G": [0, 0, 0], "X": [0, 0.5, 0], "R": [0.5, 0.5, 0.5], "M": [0.5, 0.5, 0]}
path = ["G", "X", "R", "M", "G", "R"]
ks, labels = [], []
for a, b in zip(path[:-1], path[1:]):
    for t in np.linspace(0, 1, 16, endpoint=False):
        ks.append((1 - t) * np.array(pts[a]) + t * np.array(pts[b])); labels.append(a if t == 0 else "")
ks.append(pts[path[-1]]); labels.append(path[-1])
mesh = np.array([[i, j, k] for i in np.linspace(0, 0.5, 7) for j in np.linspace(0, 0.5, 7) for k in np.linspace(0, 0.5, 7)])
# --- Cada estructura: diagonaliza en el camino y la malla, gap = CBM − VBM ---------------
out = {}
for name in sys.argv[2:]:
    at = read(S + f"tagami_{name}.extxyz")
    model = xu_carbon() if model_name == "xu" else pi_model()
    nel = 4 * len(at) if model_name == "xu" else len(at)
    s = System.build(at, model)
    E = diagonalise(s, np.array(ks), None, vectors_too=False)[0]
    Em = diagonalise(s, mesh, None, vectors_too=False)[0]
    E.sort(axis=1); Em.sort(axis=1)
    h = nel // 2
    vbm = max(E[:, h - 1].max(), Em[:, h - 1].max()); cbm = min(E[:, h].min(), Em[:, h].min())
    iv = int(E[:, h - 1].argmax()); ic = int(E[:, h].argmin())
    gap = cbm - vbm
    where = lambda i: next((labels[j] for j in range(i, -1, -1) if labels[j]), "?") + f"+{i % 16}/16"
    print(f"{model_name:2s} {name}: gap {gap:+.3f} eV (negative = overlapping bands, metal); path VBM at {where(iv)}, CBM at {where(ic)}; "
          f"direct gap min on path {np.min(E[:, h] - E[:, h - 1]):.3f} eV", flush=True)
    out[name] = {"gap": float(gap), "path_E": (E[:, h - 4:h + 4] - (vbm + cbm) / 2).tolist(), "labels": labels}
json.dump(out, open(S + f"tagami_bands_{model_name}.json", "w"))

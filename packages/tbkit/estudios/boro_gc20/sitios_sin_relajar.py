"""B substitution energy by site class in Goldberg D GC(2,0) (224-atom primitive), tbkit xu_chnob SCC."""
import time
import json
import numpy as np
from ase.io import read
from tbkit.params import load_parameters
from tbkit.calculator import TBCalculator

# --- Estructura sin dopar, clase de cada sitio y modelo ---------------------------------
S = str(__import__("pathlib").Path(__file__).resolve().parent) + "/"
base = read(S + "gc20_primitiva.extxyz")
sig = np.load(S + "gc20_clase_de_sitio.npy")
model = load_parameters("xu_chnob")
# Energía SCC de una estructura (punto simple, sin relajar).
def energy(atoms):
    atoms = atoms.copy()
    atoms.calc = TBCalculator(model, kpts=1, kT=0.05, scc=True)
    return atoms.get_potential_energy()
# --- 12 sitios al azar por clase: B en su lugar y punto simple ---------------------------
rng = np.random.default_rng(0)
rows = []
t = time.time()
e0 = energy(base)
print("pristine", round(e0, 4), f"{time.time()-t:.0f}s", flush=True)
for cls in ("(6, 6, 6)", "(6, 6, 7)"):
    idx = np.where(sig == cls)[0]
    for i in rng.choice(idx, size=min(12, len(idx)), replace=False):
        a = base.copy()
        sym = a.get_chemical_symbols()
        sym[i] = "B"
        a.set_chemical_symbols(sym)
        e = energy(a)
        rows.append({"site": int(i), "class": cls, "E": e})
        print(cls, i, round(e, 4), flush=True)
# --- Guarda y muestra el rango de energías dentro de cada clase ------------------------
json.dump({"pristine": e0, "rows": rows}, open(S + "sitios_sin_relajar.json", "w"), indent=1)
for cls in ("(6, 6, 6)", "(6, 6, 7)"):
    es = [r["E"] for r in rows if r["class"] == cls]
    print(cls, "min", round(min(es), 4), "max", round(max(es), 4), "spread", round(max(es) - min(es), 4))

"""B in Goldberg D GC(2,0): pristine relaxed in xu_chnob, then each B site relaxed (fixed cell, SCC)."""
import json
import time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from ase.io import read, write
from ase.optimize import BFGS

S = str(__import__("pathlib").Path(__file__).resolve().parent) + "/"
FMAX = 0.05

# --- Calculador TB (xu_chnob, Γ, kT 0.05 eV) y relajación BFGS a celda fija -------------
def calc(scc=True):
    from tbkit.params import load_parameters
    from tbkit.calculator import TBCalculator
    return TBCalculator(load_parameters("xu_chnob"), kpts=1, kT=0.05, scc=scc)

def relax(atoms, log=None, steps=1000, scc=True):
    atoms = atoms.copy()
    atoms.calc = calc(scc)
    opt = BFGS(atoms, logfile=log, maxstep=0.1)
    opt.run(fmax=FMAX, steps=steps)
    f = float(np.abs(atoms.get_forces()).max())
    return atoms, float(atoms.get_potential_energy()), f, opt.get_number_of_steps()

# --- Un sitio: cambia el C i por B, relaja y guarda energía y distancias B–C ------------
def site(args):
    i, cls = args
    base = read(S + "gc20_pristino_relajado.extxyz")
    a = base.copy()
    s = a.get_chemical_symbols()
    s[i] = "B"
    a.set_chemical_symbols(s)
    t = time.time()
    r, e, f, n = relax(a)
    d = r.get_distances(i, [j for j in range(len(r)) if j != i], mic=True)
    nb = np.sort(d)[:3]
    write(S + f"gcd20_B{i}.extxyz", r)
    return {"site": i, "class": cls, "E": e, "fmax": f, "steps": n, "B_C": [round(x, 3) for x in nb],
            "seconds": round(time.time() - t)}

if __name__ == "__main__":
    import os
    # Primero la estructura sin dopar: relajada sin SCC y luego con SCC (una sola vez).
    if not os.path.exists(S + "gc20_pristino_relajado.extxyz"):
        r, e, f, n = relax(read(S + "gc20_primitiva.extxyz"), log=S + "pristine_bfgs0.log", scc=False)
        r, e, f, n = relax(r, log=S + "pristine_bfgs.log")
        write(S + "gc20_pristino_relajado.extxyz", r)
        json.dump({"E": e, "fmax": f, "steps": n}, open(S + "pristine_relaxed.json", "w"))
        print("pristine", e, f, n, flush=True)
    old = json.load(open(S + "sitios_sin_relajar.json"))["rows"]
    # Six per class: the three lowest and three highest unrelaxed energies, the
    # extremes being what relaxation has to confirm or close.
    jobs = []
    for cls in ("(6, 6, 6)", "(6, 6, 7)"):
        rows = sorted((r for r in old if r["class"] == cls), key=lambda r: r["E"])
        jobs += [(r["site"], cls) for r in rows[:3] + rows[-3:]]
    # Relaja los sitios elegidos en 4 procesos; sitios_relajados.json se reescribe tras cada uno.
    out = []
    with ProcessPoolExecutor(4) as pool:
        for row in pool.map(site, jobs):
            out.append(row)
            json.dump(out, open(S + "sitios_relajados.json", "w"), indent=1)
            print(row, flush=True)

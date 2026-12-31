"""Carga creciente de Na en diamond GC(1,0): solicitudes DFT con 2 a 16 Na en la celda de 224 C.

    uv run python estudios/iones_carga.py estudios/dft_iones

Con un Na por celda el estudio solo da la inserción diluida. El perfil de voltaje necesita varias
cargas: V(n1 → n2) = −[E(n2) − E(n1) − (n2 − n1)·μ_Na] / (n2 − n1), con μ_Na la energía por átomo
del Na bcc (``ref_Na_bulk``).

Sitios: las copias por simetría de s1 y se del Na relajado en DFT (``Dtb_GC10_Na_s1``, ``_se``).
En la celda hay 8 de cada uno, cada familia en una red tipo diamante (vecinos a 5.58 Å) y cada
s1 a 5.57 Å del se más cercano. s2 no entra: está a 2.8 Å de dos s1, entre ellos. Con las 96
operaciones de simetría del anfitrión quedan pocas configuraciones distintas por carga (2 para
n = 2, 4 para n = 4, 1 para n = 8 y n = 16), así que se eligen a mano, sin cribado TB: con 3ob
cada paso de relajación de esta celda (k 2x2x2) tarda tanto como uno de DFT en Γ.

Carpetas en ``dft_iones/carga/`` (fuera de la raíz, para que ``iones_analizar.py`` no las tome por
anfitriones). Las corre ``carga/correr_carga.sh`` y las analiza ``iones_carga_analizar.py``. Mismos
ajustes que ``Dtb_GC10_Na_s1`` (PBE + D3(BJ), LCAO dzp, Γ, espín, cada Na arranca con 1 μB),
desde el anfitrión relajado en DFT con los Na en las posiciones de sus sitios relajados.
"""
import itertools
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from ase import Atom
from ase.geometry import get_distances
from ase.io import read
from scipy.spatial import cKDTree

from tbkit.dft_exchange import write_request

# --- Rutas: carpetas DFT de entrada (anfitrión y Na en s1, se) y de salida ------------------
ROOT = Path(sys.argv[1])
OUT = ROOT / "carga"
TEMPLATE = ROOT / "Dtb_GC10_Na_s1"   # ajustes, tareas y run_dft.py


def relaxed(name):
    return read(ROOT / name / "tareas" / "relax" / "final.extxyz")


host = relaxed("Dtb_GC10")
cell = host.cell
frac = host.get_scaled_positions() % 1

# --- Operaciones de simetría del anfitrión: rotaciones cúbicas con la traslación que encaja --
tree = cKDTree(frac, boxsize=1.0)
ops = []
for perm in itertools.permutations(range(3)):
    for signs in itertools.product((1, -1), repeat=3):
        rot = np.zeros((3, 3))
        for row, (col, sign) in enumerate(zip(perm, signs)):
            rot[row, col] = sign
        for k in range(len(frac)):
            shift = (frac[k] - rot @ frac[0]) % 1
            if tree.query((frac @ rot.T + shift) % 1)[0].max() < 0.01:
                ops.append((rot, shift))


# --- Copias por simetría de un sitio relajado (coordenadas fraccionarias) --------------------
def orbit(name):
    point = relaxed(name).get_scaled_positions()[-1] % 1
    copies = []
    for rot, shift in ops:
        q = (rot @ point + shift) % 1
        if all(np.linalg.norm(((q - c + 0.5) % 1 - 0.5) @ cell) > 0.3 for c in copies):
            copies.append(q)
    return np.array(copies)


sites = np.vstack([orbit("Dtb_GC10_Na_s1"), orbit("Dtb_GC10_Na_se")])
S1, SE = list(range(8)), list(range(8, 16))
assert len(sites) == 16, len(sites)
dist = get_distances(sites @ cell, cell=cell, pbc=True)[1]

# Cada operación como permutación de los 16 sitios, para reconocer configuraciones equivalentes.
site_tree = cKDTree(sites, boxsize=1.0)
perms = {tuple(site_tree.query((sites @ rot.T + shift) % 1)[1]) for rot, shift in ops}


def classes(pool, n, fixed=()):
    """Una configuración por clase de simetría: n sitios de pool, más los fijos."""
    seen, reps = set(), []
    for comb in itertools.combinations(pool, n):
        chosen = sorted(set(comb) | set(fixed))
        key = min(tuple(sorted(p[i] for i in chosen)) for p in perms)
        if key not in seen:
            seen.add(key)
            reps.append(chosen)
    return reps


def repulsion(chosen):
    """Suma de 1/r entre los Na elegidos: menor = más separados."""
    pairs = itertools.combinations(chosen, 2)
    return sum(1.0 / dist[i, j] for i, j in pairs)


def spread(reps):
    """La clase más separada y la más agrupada."""
    ordered = sorted(reps, key=repulsion)
    return ordered[0], ordered[-1]


# --- Qué se calcula: carga, etiqueta, sitios y motivo; en el orden en que conviene correrlas --
n2_far, n2_near = spread(classes(S1, 2))
n4_far, n4_near = spread(classes(S1, 4))
n12_far, _ = spread(classes(SE, 4, fixed=S1))
JOBS = [
    ("Na08_s1", S1, "8 Na: todos los s1 ocupados (NaC28)"),
    ("Na16_s1se", S1 + SE, "16 Na: todos los s1 y se ocupados (NaC14)"),
    ("Na04_lejos", n4_far, "4 Na en s1, la configuración más separada"),
    ("Na02_lejos", n2_far, "2 Na en s1, lo más separados posible"),
    ("Na12_lejos", n12_far, "12 Na: 8 s1 y 4 se, los se lo más separados posible"),
    ("Na02_vecinos", n2_near, "2 Na en s1 vecinos (5.58 Å), contraste de interacción"),
    ("Na04_juntos", n4_near, "4 Na en s1, la configuración más agrupada, contraste"),
]

# --- Ajustes, tareas y recursos copiados de la solicitud del Na en s1 -----------------------
template = json.loads((TEMPLATE / "solicitud.json").read_text(encoding="utf-8"))
settings, tasks = template["ajustes"], template["tareas"]
resources = template.get("recursos")

# --- Escribir cada carpeta: anfitrión DFT + los Na; una carpeta ya escrita no se toca --------
OUT.mkdir(exist_ok=True)
order = []
for name, chosen, why in JOBS:
    order.append(name)
    folder = OUT / name
    if (folder / "solicitud.json").exists():
        print(f"{name}: ya existe, se deja como está")
        continue
    atoms = host.copy()
    atoms.calc = None
    for i in chosen:
        atoms.append(Atom("Na", sites[i] @ cell))
    magmoms = np.where(np.array(atoms.get_chemical_symbols()) == "Na", 1.0, 0.0)
    atoms.set_initial_magnetic_moments(magmoms)
    nearest = min((dist[i, j] for i, j in itertools.combinations(chosen, 2)), default=np.nan)
    write_request(folder, atoms, [dict(t) for t in tasks], code="gpaw", settings=settings,
                  resources=resources, name=name,
                  why=f"{why}; Na–Na mín {nearest:.2f} Å, sitios {chosen}")
    shutil.copy(TEMPLATE / "run_dft.py", folder / "run_dft.py")
    print(f"{name}: {len(atoms)} átomos, {len(chosen)} Na, Na–Na mín {nearest:.2f} Å")

# Orden de ejecución para correr_carga.sh.
(OUT / "orden.txt").write_text("\n".join(order) + "\n", encoding="utf-8")

"""Carga creciente de Na o K en diamond GC(1,0): solicitudes DFT con 2 a 16 iones en la celda de 224 C.

    uv run python estudios/iones_carga.py estudios/dft_iones        # Na, en carga/
    uv run python estudios/iones_carga.py estudios/dft_iones K      # K, en carga_K/

El texto de abajo habla del Na; con K es lo mismo con ``ref_K_bulk`` y ``Dtb_GC10_K_s1`` como
plantilla. Los sitios son los mismos centros de simetría (los del Na relajado), y como el K no se
relajó en se, la tanda de K empieza con un K solo en se desplazado 0.1 Å del centro
(``K01_se``): si se no es un mínimo para el K, la relajación lo saca de ahí.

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

# --- Rutas: carpetas DFT de entrada (anfitrión y Na en s1, se), ion y carpeta de salida ------
ROOT = Path(sys.argv[1])
ION = sys.argv[2] if len(sys.argv) > 2 else "Na"
OUT = ROOT / ("carga" if ION == "Na" else f"carga_{ION}")
TEMPLATE = ROOT / f"Dtb_GC10_{ION}_s1"   # ajustes, tareas y run_dft.py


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
    (f"{ION}08_s1", S1, f"8 {ION}: todos los s1 ocupados ({ION}C28)"),
    (f"{ION}16_s1se", S1 + SE, f"16 {ION}: todos los s1 y se ocupados ({ION}C14)"),
    (f"{ION}04_lejos", n4_far, f"4 {ION} en s1, la configuración más separada"),
    (f"{ION}02_lejos", n2_far, f"2 {ION} en s1, lo más separados posible"),
    (f"{ION}12_lejos", n12_far, f"12 {ION}: 8 s1 y 4 se, los se lo más separados posible"),
    (f"{ION}02_vecinos", n2_near, f"2 {ION} en s1 vecinos (5.58 Å), contraste de interacción"),
    (f"{ION}04_juntos", n4_near, f"4 {ION} en s1, la configuración más agrupada, contraste"),
]
# El Na se relajó en se (Dtb_GC10_Na_se); otro ion no: primero un ion solo en se, fuera del
# centro, para ver si se es un mínimo (en el centro la simetría anula la fuerza).
OFFSET = {}
if ION != "Na":
    JOBS.insert(0, (f"{ION}01_se", [SE[0]], f"1 {ION} en se, 0.1 Å fuera del centro: ¿es un mínimo?"))
    OFFSET[f"{ION}01_se"] = 0.1 * np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
# El mínimo del Ca no está en el centro de s1 sino desplazado hacia s2 (Dtb_GC10_Ca_s1d): cada
# Ca sale 0.15 Å fuera del centro, en una dirección al azar (semilla fija), para que la
# relajación pueda bajar a su mínimo; en el centro la simetría anula la fuerza.
JITTER = 0.15 if ION == "Ca" else 0.0
rng = np.random.default_rng(0)


def jitter():
    """Desplazamiento al azar de longitud JITTER (cero para Na y K)."""
    v = rng.normal(size=3)
    return JITTER * v / np.linalg.norm(v)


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
        atoms.append(Atom(ION, sites[i] @ cell + OFFSET.get(name, 0.0) + jitter()))
    magmoms = np.where(np.array(atoms.get_chemical_symbols()) == ION, 1.0, 0.0)
    atoms.set_initial_magnetic_moments(magmoms)
    nearest = min((dist[i, j] for i, j in itertools.combinations(chosen, 2)), default=np.nan)
    write_request(folder, atoms, [dict(t) for t in tasks], code="gpaw", settings=settings,
                  resources=resources, name=name,
                  why=f"{why}; {ION}–{ION} mín {nearest:.2f} Å, sitios {chosen}")
    shutil.copy(TEMPLATE / "run_dft.py", folder / "run_dft.py")
    print(f"{name}: {len(atoms)} átomos, {len(chosen)} {ION}, {ION}–{ION} mín {nearest:.2f} Å")

# Orden de ejecución para correr_carga.sh.
(OUT / "orden.txt").write_text("\n".join(order) + "\n", encoding="utf-8")

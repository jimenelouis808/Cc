"""Write the nanocarbon-dft/1 requests for Na, K and Ca in curved carbons (GPAW, laptop).

    uv run python estudios/iones_escribir.py estudios/dft_iones

Step 4 of the plan: how strongly an alkali or alkaline-earth atom binds inside the small
cells of the catalogue, against graphene and against its own bulk metal. tbkit has no
parameters for these elements, so every number here is DFT, run on the laptop with the
driver carbonforge copies in (``run_dft.py``); this script only writes the folders.

What each folder answers, and the energy that comes out of it:

* ``ref_<M>_atomo``: the free atom (spin-polarised, 14 Å box). E_b = E(host+M) - E(host) -
  E(M atom) is the binding the adsorption literature quotes.
* ``ref_<M>_metal``: the bulk metal at its experimental lattice constant (bcc Na, bcc K,
  fcc Ca), 30 Å k rule (hosts use 20 Å, see HOST_K_LENGTH). E(host+M) - E(host) - E(M metal) < 0 means M inserts rather than
  plating out as metal: the battery criterion.
* ``grafeno_4x4`` and ``grafeno_4x4_<M>``: M over a hollow of a 4x4 sheet, the validation
  against the published PBE-D3 numbers before anything curved is trusted.
* ``<host>`` and ``<host>_<M>_s<k>``: each host relaxed alone, then with M at the centre of
  its ``k``-th distinct cavity (a local maximum of the distance to the nearest carbon with
  room for M-C >= 2.4 Å; cavities whose free distance differs by under 0.05 Å are taken as
  equivalent and only the first is kept). In a cavity wider than 3.2 Å the metal starts
  2.7 Å from the nearest carbon, on the line to the centre: at the centre the forces vanish
  by symmetry and the relaxation would leave it floating.

Settings: PBE + D3(BJ), LCAO dzp, h 0.2 Å, Fermi-Dirac 0.05 eV, spin-polarised everywhere
(Na and K carry an unpaired electron; Ca is run the same way for one consistent reference).
The metal starts with 1 μB. Cells are held fixed (``relajar`` moves atoms only).
"""
import sys
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk, graphene
from ase.io import read
from scipy import ndimage
from scipy.spatial import cKDTree

from tbkit.dft_exchange import kpts_for, write_request

# --- Rutas, recursos de la portátil y ajustes comunes de GPAW -----------------------------
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(sys.argv[1])
LAPTOP = {"mpi": 4, "hilos": 1, "memoria_gb": 24}
SETTINGS = {"xc": "PBE", "modo": "lcao", "base": "dzp", "h": 0.2,
            "ensanchamiento_ev": 0.05, "espin": True, "carga": 0, "vdw_corr": "dft-d3bj"}
# La relajación termina con un punto simple sobre la geometría final: su energía es la que
# se usa, sin tarea aparte.
RELAX = [{"id": "relax", "tipo": "relajar", "fmax": 0.05, "pasos": 300}]
SINGLE = [{"id": "sp", "tipo": "punto_simple"}]

# --- Metales: red experimental del metal (Å) y altura inicial sobre grafeno ---------------
METALS = {"Na": ("bcc", 4.23), "K": ("bcc", 5.23), "Ca": ("fcc", 5.58)}
START_HEIGHT = 2.5          # Å sobre el hueco del grafeno; la relajación la ajusta
MIN_ROOM = 2.4              # Å: distancia mínima M-C para que una cavidad cuente
WALL_START = 2.7            # Å: en cavidades grandes el metal arranca a esta distancia del C
SITES_PER_HOST = 2
# Anfitriones: k con la regla de 20 Å, no 30. Con 30 Å P GC(1,0) pedía 5³ con espín (250 puntos k
# por espín) y GPAW se quedó sin memoria (15 GB, 18 min por evaluación de fuerzas). TB lee la misma
# malla de cada solicitud, así que la comparación TB/DFT no cambia de criterio.
HOST_K_LENGTH = 20.0

# --- Anfitriones curvos: celdas pequeñas del catálogo (archivos, no import) --------------
HOSTS = {
    "P_GC10": ROOT / "catalogo/xyz/goldberg-primitive_m1n0.xyz",
    "P_GC11": ROOT / "catalogo/xyz/goldberg-primitive_m1n1.xyz",
    "P_GC20": ROOT / "catalogo/xyz/goldberg-primitive_m2n0.xyz",
    "D_GC10": ROOT / "catalogo/xyz/goldberg-diamond_m1n0.xyz",
}


def with_metal(host: Atoms, symbol: str, position) -> Atoms:
    """``host`` plus one ``symbol`` atom at ``position``, starting at 1 μB."""
    atoms = host.copy()
    atoms.append(symbol)
    atoms.positions[-1] = position
    moments = np.zeros(len(atoms))
    moments[-1] = 1.0
    atoms.set_initial_magnetic_moments(moments)
    return atoms


def cavity_sites(atoms: Atoms, spacing: float = 0.2) -> list[tuple[np.ndarray, float]]:
    """Centres of the distinct cavities: local maxima of the distance to the nearest C."""
    # Rejilla periódica de la celda y distancia de cada punto al carbono más cercano.
    cell = np.diag(np.asarray(atoms.cell))
    tree = cKDTree(np.mod(atoms.get_positions(), cell), boxsize=cell)
    counts = np.ceil(cell / spacing).astype(int)
    axes = [np.linspace(0.0, c, n, endpoint=False) for c, n in zip(cell, counts)]
    mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    dist = tree.query(mesh)[0].reshape(counts)
    # Máximos locales con la caja periódica (mode="wrap") y espacio para el metal.
    peak = (dist == ndimage.maximum_filter(dist, size=5, mode="wrap")) & (dist >= MIN_ROOM)
    found = sorted(((float(dist[i]), mesh.reshape(*counts, 3)[i])
                    for i in zip(*np.nonzero(peak))), key=lambda t: -t[0])
    # Una por clase de distancia libre (cavidades equivalentes por simetría).
    sites: list[tuple[np.ndarray, float]] = []
    for room, point in found:
        if all(abs(room - r) > 0.05 for _, r in sites):
            sites.append((point, room))
    return [(_towards_wall(tree, point, room, cell), room)
            for point, room in sites[:SITES_PER_HOST]]


def _towards_wall(tree, point, room, cell):
    """In a cavity wider than the metal needs, start the metal near a wall: at the centre
    the forces vanish by symmetry and a relaxation would leave it floating there."""
    if room <= WALL_START + 0.5:
        return point
    _, j = tree.query(point)
    vector = tree.data[j] - point
    vector -= cell * np.round(vector / cell)
    return point + vector * (1.0 - WALL_START / np.linalg.norm(vector))


def request(name: str, atoms: Atoms, tasks, settings=None, why=""):
    """One folder, skipped if it already holds a request (never mixed)."""
    folder = OUT / name
    if (folder / "solicitud.json").exists():
        print(f"{name}: ya existe")
        return
    write_request(folder, atoms, tasks, code="gpaw", settings={**SETTINGS, **(settings or {})},
                  resources=LAPTOP, name=name, why=why)
    print(f"{name}: {len(atoms)} átomos")


# --- Grupo 1: referencias del metal (átomo libre y metal en volumen) ----------------------
for symbol, (lattice, a) in METALS.items():
    atom = Atoms(symbol, positions=[[7.0, 7.0, 7.0]], cell=[14.0] * 3, pbc=False)
    atom.set_initial_magnetic_moments([1.0])
    request(f"ref_{symbol}_atomo", atom, SINGLE, {"kpts": [1, 1, 1]},
            "átomo libre: referencia de E_enlace")
    metal = bulk(symbol, lattice, a=a, cubic=True)
    metal.set_initial_magnetic_moments(np.zeros(len(metal)))
    request(f"ref_{symbol}_metal", metal, SINGLE, {"kpts": kpts_for(metal)},
            "metal en volumen a la red experimental: criterio de inserción frente a depósito")

# --- Grupo 2: validación en grafeno 4x4 (M sobre el centro de un hexágono) ---------------
sheet = graphene(a=2.46, vacuum=10.0).repeat((4, 4, 1))
sheet.pbc = (True, True, True)
# Un solo punto k en el eje del vacío.
sheet_kpts = [*kpts_for(sheet)[:2], 1]
request("grafeno_4x4", sheet, RELAX, {"kpts": sheet_kpts}, "lámina sola")
# Centro del hexágono: en la celda primitiva de ASE los C están en (0,0) y (2/3,1/3)
# fraccionario, y el hueco en (1/3,2/3).
prim = sheet.cell[:2, :2] / 4
hollow = np.array([*(prim[0] / 3 + 2 * prim[1] / 3),
                   sheet.positions[:, 2].mean() + START_HEIGHT])
for symbol in METALS:
    request(f"grafeno_4x4_{symbol}", with_metal(sheet, symbol, hollow), RELAX,
            {"kpts": sheet_kpts}, f"{symbol} sobre hueco de grafeno: validación")

# --- Grupo 3: anfitriones curvos, solos y con M en cada cavidad distinta -----------------
for host_name, path in HOSTS.items():
    host = read(path)
    host.info = {}
    host.pbc = (True, True, True)
    kpts = kpts_for(host, HOST_K_LENGTH)
    request(host_name, host, RELAX, {"kpts": kpts}, "anfitrión solo")
    for k, (point, room) in enumerate(cavity_sites(host), start=1):
        for symbol in METALS:
            request(f"{host_name}_{symbol}_s{k}", with_metal(host, symbol, point), RELAX,
                    {"kpts": kpts},
                    f"{symbol} en la cavidad {k} (distancia libre {room:.2f} Å a los C)")

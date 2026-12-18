"""Phase 2 of step 4: Na in every 3D carbon of the catalogue up to ~1000 atoms, with 3ob in tbkit.

    uv run python estudios/iones_tb/cribado_na.py [STEM ...]      # default: HOSTS below
    uv run python estudios/iones_tb/cribado_na.py --tabla         # writes cribado_na.md

Phase 1 (``comparar.py``) accepted 3ob for Na only: insertion energies against the bulk metal
within 0.08 (graphene) and 0.19 eV (P_GC10) of GPAW. K misses by 0.37 eV in P_GC10 and Ca
by 1.4 eV on graphene, so this screens Na alone. The numbers rank hosts and sites; they are
not final energies, and the best candidates go to DFT (phase 3).

For each host (a catalogue file, every axis crossed by bonds, all carbon):

* The bare host is relaxed from a slightly rattled start (0.02 Å, fixed seed). The perfect
  catalogue geometry can be a symmetric stationary point that is not a minimum: P_GC10 sits
  2.6 eV (DFT) above the framework a Na distorts it into, and a relaxation that starts
  exactly on it stays there.
* Na goes into each distinct cavity of the relaxed host, found as in ``iones_escribir.py``
  (local maxima of the distance to the nearest C with room for Na-C >= 2.4 Å, one per class
  of free distance, the SITES (2) widest classes s1, s2 and the narrowest one, se; the metal
  2.7 Å from a wall in a wide cavity), and the whole cell is relaxed again.
  ``--solo-estrecho`` adds only se to hosts already screened.
* E_ins = E(host + Na) - E(host) - μ_Na, with μ_Na the TB bulk metal of ``tb_iones.py``;
  E_ins < 0 means Na enters rather than plating out.

Same model and settings as phase 1 (``tb_iones.MODEL``, kT 0.05 eV, BFGS to 0.05 eV/Å, cell
fixed) and the DFT requests' 20 Å k rule. P_GC10, P_GC11, P_GC20 and D_GC10 are already in
phase 1 (``tb_iones.py``) and are taken from there in the table; ``--solo-anfitrion`` relaxes
their bare hosts from the rattled start too (phase 1 started them from the catalogue geometry),
and the table takes the lower host.

Resumable: one JSON per structure in ``resultados_cribado/``, and a relaxation keeps its
trajectory and BFGS state, so a relaunch continues where it stopped.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from ase.io import read, write
from ase.io.trajectory import Trajectory
from ase.optimize import BFGS
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tb_iones import KT, MODEL, OUT as PHASE1  # noqa: E402

from tbkit.calculator import TBCalculator  # noqa: E402
from tbkit.dft_exchange import kpts_for  # noqa: E402

# --- Rutas, anfitriones y ajustes del cribado ---------------------------------------------
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CATALOGUE = ROOT / "catalogo" / "xyz"
OUT = HERE / "resultados_cribado"
# Carbonos 3D del catálogo (todos los ejes cruzados por enlaces) de 300 a 1000 átomos, de menor
# a mayor; los cuatro más pequeños ya están en la fase 1.
HOSTS = ["goldberg-primitive_m2n1", "goldberg-primitive_m3n0", "super-cubic_m2n0_f2_r1_w1",
         "knee-schwarzite-primitive_k20_r7", "goldberg-primitive_m2n2",
         "goldberg-primitive_m3n1", "goldberg-diamond_m1n1", "super-cubic_m1n0_f6_r1_w4",
         "goldberg-primitive_m4n0", "goldberg-diamond_m2n0", "knee-schwarzite-primitive_k20_r9"]
PHASE1_HOSTS = {"goldberg-primitive_m1n0": "P_GC10", "goldberg-primitive_m1n1": "P_GC11",
                "goldberg-primitive_m2n0": "P_GC20", "goldberg-diamond_m1n0": "D_GC10"}
K_LENGTH = 20.0        # Å: regla de k de las solicitudes DFT de los anfitriones
RATTLE = 0.02          # Å: sacudida inicial del anfitrión, para salir de un punto simétrico
SITES = 2              # clases de cavidad por anfitrión (como la fase 1)
MIN_ROOM = 2.4         # Å: distancia mínima Na-C para que una cavidad cuente
WALL_START = 2.7       # Å: en cavidades anchas el Na arranca a esta distancia del C
FMAX, STEPS = 0.05, 300


# --- Cavidades: máximos locales de la distancia al C más cercano (como iones_escribir) -----
def cavity_sites(atoms, spacing: float = 0.2, narrow: bool = False):
    """The SITES widest cavity classes as (start point, free radius); with ``narrow``, only
    the narrowest class instead (an empty list if it is already among the widest)."""
    cell = np.diag(np.asarray(atoms.cell))
    tree = cKDTree(np.mod(atoms.get_positions(), cell), boxsize=cell)
    counts = np.ceil(cell / spacing).astype(int)
    axes = [np.linspace(0.0, c, n, endpoint=False) for c, n in zip(cell, counts)]
    mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    dist = tree.query(mesh)[0].reshape(counts)
    peak = (dist == ndimage.maximum_filter(dist, size=5, mode="wrap")) & (dist >= MIN_ROOM)
    found = sorted(((float(dist[i]), mesh.reshape(*counts, 3)[i])
                    for i in zip(*np.nonzero(peak))), key=lambda t: -t[0])
    sites = []
    for room, point in found:
        if all(abs(room - r) > 0.05 for _, r in sites):
            sites.append((point, room))
    chosen = sites[:SITES]
    if narrow:
        chosen = sites[-1:] if len(sites) > SITES else []
    out = []
    for point, room in chosen:
        # En una cavidad ancha el Na arranca cerca de una pared: en el centro las fuerzas se
        # anulan por simetría y la relajación lo dejaría flotando.
        if room > WALL_START + 0.5:
            _, j = tree.query(point)
            vector = tree.data[j] - point
            vector -= cell * np.round(vector / cell)
            point = point + vector * (1.0 - WALL_START / np.linalg.norm(vector))
        out.append((point, room))
    return out


# --- Relajación reanudable (trayectoria y estado de BFGS en disco) ------------------------
def relax(name: str, atoms, kpts) -> dict:
    path = OUT / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text())
    OUT.mkdir(exist_ok=True)
    atoms.calc = TBCalculator(MODEL, kpts=kpts, kT=KT)
    traj, state = OUT / f"{name}.traj", OUT / f"{name}_bfgs.json"
    done = 0
    if traj.exists() and traj.stat().st_size > 0:
        frames = read(traj, ":")
        done = len(frames)
        atoms.positions = frames[-1].positions
    start = time.time()
    with Trajectory(traj, "a", atoms) as log:
        optimizer = BFGS(atoms, logfile=None, restart=str(state), trajectory=log)
        converged = bool(optimizer.run(fmax=FMAX, steps=max(STEPS - done, 1)))
    row = {"nombre": name, "energia_eV": float(atoms.get_potential_energy()),
           "atomos": len(atoms), "kpts": list(kpts), "convergida": converged,
           "pasos": done + optimizer.nsteps, "segundos": round(time.time() - start, 1)}
    if atoms[-1].symbol == "Na":
        row["carga_Na"] = float(atoms.get_charges()[-1])
        row["NaC_min_A"] = float(atoms.get_distances(len(atoms) - 1, range(len(atoms) - 1),
                                                     mic=True).min())
    write(OUT / f"{name}.extxyz", atoms, format="extxyz")
    path.write_text(json.dumps(row, indent=1))
    return row


def mu_na() -> float:
    row = json.loads((PHASE1 / "ref_Na_metal.json").read_text())
    return row["energia_eV"] / row["atomos"]


# --- Un anfitrión: relajarlo sacudido, y Na en cada clase de cavidad ----------------------
def screen(stem: str, sites: bool = True, only_narrow: bool = False) -> None:
    host = read(CATALOGUE / f"{stem}.xyz")
    host.info = {}
    host.pbc = (True, True, True)
    kpts = tuple(kpts_for(host, K_LENGTH))
    host.rattle(RATTLE, seed=0)
    bare = relax(stem, host, kpts)
    print(f"{stem}: anfitrión {bare['energia_eV']:.4f} eV, {bare['pasos']} pasos, "
          f"k {kpts}", flush=True)
    if not sites:
        return
    relaxed = read(OUT / f"{stem}.extxyz")
    # Las SITES cavidades más anchas (s1, s2) y la más estrecha (se): en la fase 2b el sitio
    # estrecho de m2n1 (4.1 Å) fue el mejor de su celda, y las celdas grandes tienen cavidades
    # de 2.4-3 Å que las dos más anchas no prueban.
    wide = [] if only_narrow else [(f"s{k}", *site) for k, site in
                                   enumerate(cavity_sites(relaxed), start=1)]
    for label, point, room in wide + [("se", *site) for site in
                                      cavity_sites(relaxed, narrow=True)]:
        name = f"{stem}_Na_{label}"
        atoms = relaxed.copy()
        atoms.calc = None
        atoms.append("Na")
        atoms.positions[-1] = point
        row = relax(name, atoms, kpts)
        if "hueco_A" not in row:
            row["hueco_A"] = room
            row["E_ins_eV"] = row["energia_eV"] - bare["energia_eV"] - mu_na()
            (OUT / f"{name}.json").write_text(json.dumps(row, indent=1))
        print(f"  {name}: E_ins {row['E_ins_eV']:+.2f} eV, Na-C {row['NaC_min_A']:.2f} Å, "
              f"q {row['carga_Na']:+.2f}, hueco {room:.2f} Å", flush=True)


# --- Tabla: este cribado y las celdas pequeñas de la fase 1 -------------------------------
def phase1_lowest(*names):
    """The lowest finished phase-1 row among several starts (as comparar.lowest), or None."""
    found = [json.loads(p.read_text()) for n in names if (p := PHASE1 / f"{n}.json").exists()]
    return min(found, key=lambda r: r["energia_eV"]) if found else None


def screened_rows() -> list[tuple]:
    """(stem, C atoms, site, E_ins, Na-C, q Na) for every finished Na site, sorted by E_ins."""
    mu = mu_na()
    rows = []
    for stem, short in PHASE1_HOSTS.items():
        host = phase1_lowest(short, f"{short}_dist")
        rattled = OUT / f"{stem}.json"
        if rattled.exists() and host:
            # El mismo anfitrión relajado desde un arranque sacudido: el menor de los dos.
            host = min(host, json.loads(rattled.read_text()), key=lambda r: r["energia_eV"])
        for path in sorted(PHASE1.glob(f"{short}_Na_s?.json")):
            site = path.stem
            got = phase1_lowest(site, f"{site}_dist", f"{site}_desde_dft")
            if host and got:
                rows.append((stem, host["atomos"], site[-2:],
                             got["energia_eV"] - host["energia_eV"] - mu,
                             got.get("MC_min_A"), got.get("carga_metal")))
    for path in sorted(OUT.glob("*_Na_s?.json")):
        row = json.loads(path.read_text())
        stem = row["nombre"].rsplit("_Na_", 1)[0]
        rows.append((stem, row["atomos"] - 1, row["nombre"][-2:], row["E_ins_eV"],
                     row["NaC_min_A"], row["carga_Na"]))
    rows.sort(key=lambda r: r[3])
    return rows


def table() -> None:
    rows = screened_rows()
    lines = ["# Cribado de Na con 3ob (tbkit, DFTB2)", "",
             "Generado por `cribado_na.py --tabla`. E_ins frente al Na metálico (TB), eV por Na; "
             "negativo: el Na entra en vez de depositarse. Error de 3ob frente a GPAW en la "
             "fase 1: +0.08 (grafeno) y +0.19 eV (P_GC10). Cribado, no energías finales.", "",
             "| anfitrión | átomos C | sitio | E_ins | Na-C (Å) | q Na |", "|---|---|---|---|---|---|"]
    for stem, n, site, e, d, q in rows:
        d = "–" if d is None else f"{d:.2f}"
        q = "–" if q is None else f"{q:+.2f}"
        lines.append(f"| {stem} | {n} | {site} | {e:+.2f} | {d} | {q} |")
    (HERE / "cribado_na.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cribado de Na con 3ob (fase 2 del paso 4)")
    parser.add_argument("stems", nargs="*", help="archivos del catálogo (sin .xyz)")
    parser.add_argument("--tabla", action="store_true", help="solo escribir cribado_na.md")
    parser.add_argument("--solo-estrecho", action="store_true",
                        help="solo el sitio más estrecho (se) de cada anfitrión")
    parser.add_argument("--solo-anfitrion", action="store_true",
                        help="solo el anfitrión sacudido (las celdas de la fase 1: "
                             "goldberg-primitive_m1n1, goldberg-primitive_m2n0, goldberg-diamond_m1n0)")
    args = parser.parse_args()
    if args.tabla:
        table()
    else:
        for stem in args.stems or HOSTS:
            screen(stem, sites=not args.solo_anfitrion, only_narrow=args.solo_estrecho)

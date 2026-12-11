"""ΔSCF C 1s / N 1s de la hélice de 480 dopada con GPAW (L4). Se corre dentro de la carpeta
de cada estructura (pristine, g024, ...), que tiene su structure.extxyz:

    python ../gpaw_dscf.py setups          # setups y bases con hueco 1s, una vez, sin MPI
    python ../gpaw_dscf.py ground          # celda neutra, una vez por estructura
    python ../gpaw_dscf.py site INDICE     # un hueco 1s en INDICE (un archivo por sitio)

LCAO dzp, PBE, h 0.2 Å, k (1,1,2), Fermi-Dirac 0.05 eV: los ajustes del ΔSCF de la coil de 204
(``xps_coil204``), comprobados en LCAO dzp contra el ΔSCF FD de la validación de tbkit (CO,
C2H2, C2H6 frente a CH4: 0.17, 0.04 y 0.01 eV). El setup con hueco ({INDICE: "1s1ch"}) ya
lleva la carga +1: no se pone ``charge=1``.

GPAW no resuelve una celda cargada con bordes mixtos (periódico en z, cero en x e y), así que
la celda se hace periódica en las tres direcciones (~44 Å de vacío entre copias en x e y). El
hueco se repite cada 8.219 Å a lo largo del eje y GPAW neutraliza con un fondo uniforme: la
misma constante en todas las estructuras, que tienen la misma celda. tbkit hace lo mismo
(Ewald sin el término G = 0), así que la comparación es de igual a igual; solo las
diferencias entre sitios tienen sentido.

Cada resultado (ground.json, site_*.json) lleva la huella de structure.extxyz: si la
geometría cambia (un git pull), los resultados viejos se mueven a superseded/ y se rehacen.
Un trabajo cortado no deja resultado y se repite desde su inicio.
"""
# --- Módulos ---------------------------------------------------------------------------
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import gpaw
import numpy as np
from ase.io import read
from gpaw import GPAW, FermiDirac

# --- Ajustes del cálculo -----------------------------------------------------------------
STRUCTURE = Path("structure.extxyz")                 # en la carpeta de la estructura
SETUPS = Path(__file__).resolve().with_name("setups")  # compartidos por todas
SETTINGS = dict(mode="lcao", basis="dzp", xc="PBE", h=0.2, kpts=(1, 1, 2),
                occupations=FermiDirac(0.05), convergence={"density": 1e-5})


# --- Huella de la geometría: resultados de otra geometría nunca se mezclan ----------------
def fingerprint():
    # parallel=False: con MPI, read() de ASE lee en el rango 0 y hace bcast a todos, y
    # check_results() solo corre en el rango 0 (el otro espera en barrier: bloqueo). Así cada
    # rango lee el archivo por su cuenta y fingerprint() vale dentro o fuera de un "if rank".
    a = read(STRUCTURE, parallel=False)
    h = hashlib.sha256()
    h.update(np.asarray(a.numbers, np.int64).tobytes())
    h.update((np.round(a.positions, 4) + 0.0).astype(np.float64).tobytes())
    h.update((np.round(np.asarray(a.cell), 4) + 0.0).astype(np.float64).tobytes())
    return h.hexdigest()[:16]


def check_results():
    # Si la geometría guardada no es la actual, los resultados pasan a superseded/HUELLA.
    current = fingerprint()
    stamp = Path("geometry.json")
    stamped = json.loads(stamp.read_text())["fingerprint"] if stamp.exists() else current
    if stamped != current:
        old = Path("superseded") / stamped
        old.mkdir(parents=True, exist_ok=True)
        for p in list(Path(".").glob("site_*")) + list(Path(".").glob("ground.*")):
            p.rename(old / p.name)
        print(f"resultados de otra geometría movidos a {old}: se recalculan", flush=True)
    stamp.write_text(json.dumps({"fingerprint": current}))


def done(path):
    return path.exists() and json.loads(path.read_text()).get("fingerprint") == fingerprint()


# --- Setups con hueco 1s (C y N): se generan una vez con las herramientas de GPAW --------
def make_setups():
    SETUPS.mkdir(exist_ok=True)
    exe = Path(sys.executable).with_name("gpaw")
    for element in ("C", "N"):
        if not (SETUPS / f"{element}.1s1ch.PBE").exists():
            subprocess.run([str(exe), "dataset", element, "-f", "PBE", "--core-hole=1s,1.0",
                            "-t", "1s1ch", "-w"], cwd=SETUPS, check=True)
        if not (SETUPS / f"{element}.1s1ch.dzp.basis").exists():
            subprocess.run([str(exe), "basis", f"{element}.1s1ch.PBE", "-t", "dzp"],
                           cwd=SETUPS, check=True)
            (SETUPS / f"{element}.dzp.basis").rename(SETUPS / f"{element}.1s1ch.dzp.basis")


def use_setups():
    if not any(SETUPS.glob("*.1s1ch.dzp.basis")):
        sys.exit("faltan los setups: corre primero  python ../gpaw_dscf.py setups  (sin mpiexec)")
    gpaw.setup_paths.insert(0, str(SETUPS))


# --- Energía total con los setups dados (celda periódica en las tres direcciones) ---------
def energy(setups, txt):
    atoms = read(STRUCTURE)
    atoms.pbc = True
    atoms.calc = GPAW(setups=setups, txt=txt, **SETTINGS)
    return atoms.get_potential_energy()


# --- Programa: setups | ground | site INDICE ---------------------------------------------
def main():
    step = sys.argv[1]
    if step == "setups":
        make_setups()
        return
    use_setups()
    from gpaw.mpi import world
    if world.rank == 0:
        check_results()
    world.barrier()
    stamp = fingerprint()
    if step == "ground":
        # Estado base neutro: la referencia de todos los huecos de esta estructura.
        if done(Path("ground.json")):
            return
        e = energy({}, "ground.txt")
        if world.rank == 0:
            Path("ground.json").write_text(json.dumps({"energy_eV": e, "fingerprint": stamp}))
    elif step == "site":
        # Hueco 1s en un átomo: energía de ionización = E(hueco) − E(base).
        i = int(sys.argv[2])
        out = Path(f"site_{i:04d}.json")
        if done(out):
            return
        symbol = read(STRUCTURE)[i].symbol
        e = energy({i: "1s1ch"}, f"site_{i:04d}.txt")
        if world.rank == 0:
            out.write_text(json.dumps({"index": i, "element": symbol, "energy_eV": e,
                                       "fingerprint": stamp}))


if __name__ == "__main__":
    main()

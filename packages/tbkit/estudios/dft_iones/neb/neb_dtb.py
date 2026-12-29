"""Barrera de difusión del Na entre dos sitios de la diamond GC(1,0) con NEB en DFT (GPAW, Γ).

    mpiexec --allow-run-as-root --oversubscribe -n 3 gpaw python neb_dtb.py s1 s2
    mpiexec --allow-run-as-root --oversubscribe -n 3 gpaw python neb_dtb.py K_s1 K_s2

Un sitio sin metal delante (``s1``) es el del Na; con él (``K_s1``) es la relajación
``Dtb_GC10_K_s1``. El metal es el último átomo de cada estructura.

Extremos: las geometrías finales de las relajaciones DFT ``Dtb_GC10_Na_<sitio>`` (mismos
ajustes que su ``solicitud.json``: PBE+D3(BJ), LCAO dzp, h 0.2 Å, Fermi-Dirac 0.05 eV, espín,
Γ). Imágenes intermedias por IDPP con imagen mínima, NEB con imagen trepadora (climbing image)
y FIRE hasta fmax 0.1 eV/Å.

Memoria: un GPAW de 225 átomos en Γ ocupa ~2 GB en serie y tres en un solo proceso no caben,
así que cada imagen intermedia vive en su propio rango MPI (GPAW en serie, ``communicator``) y
conserva sus funciones de onda entre pasos: N rangos = N imágenes. Se usa el GPAW antiguo
(``gpaw.calculator.GPAW``) porque es el que acepta un comunicador por imagen; los extremos se
recalculan con él para que la barrera no mezcle dos implementaciones.

Reanudable: la trayectoria ``<a>-<b>/neb.traj`` guarda cada paso y un relanzamiento sigue desde
las últimas imágenes; las energías de los extremos se guardan en ``extremos.json``. Al terminar
escribe ``<a>-<b>/resultado.json`` (energías de las imágenes, barrera en los dos sentidos).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from ase.io import read, write
from ase.io.trajectory import Trajectory
from ase.mep import NEB
from ase.optimize import FIRE
from ase.parallel import parprint, world

HERE = Path(__file__).resolve().parent
DFT = HERE.parent

# --- Opciones: sitios de los extremos, número de imágenes intermedias y criterio ------------
parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("inicio", help="sitio de partida (s1, s2, se; K_s1 para otro metal)")
parser.add_argument("fin", help="sitio de llegada")
parser.add_argument("--fmax", type=float, default=0.1, help="criterio de fuerza NEB (eV/Å)")
parser.add_argument("--pasos", type=int, default=200, help="pasos máximos de FIRE")
# Posicional y no opción: `gpaw python` se queda con las opciones que siguen al script.
parser.add_argument("fin_archivo", nargs="?", default=None,
                    help="extxyz del extremo final en vez de la relajación DFT de 'fin' (p. ej. "
                         "s1b.extxyz, un sitio equivalente por simetría de sitio_equivalente.py)")
args = parser.parse_args()
NIMAGES = world.size                     # una imagen intermedia por rango
WORK = HERE / f"{args.inicio}-{args.fin}"
WORK.mkdir(exist_ok=True)


# --- Carpeta DFT de un sitio: «s1» es el Na en s1; «K_s1», el K en s1 -----------------------
def folder(site):
    return DFT / ("Dtb_GC10_" + (site if "_" in site else f"Na_{site}"))


SETTINGS = json.loads((folder(args.inicio) / "solicitud.json")
                      .read_text(encoding="utf-8"))["ajustes"]


# --- Comunicadores de un rango: crearlos es colectivo, así que todos los rangos crean todos -
SOLO = [world.new_communicator(np.array([i])) for i in range(world.size)]


# --- Calculador: los ajustes de la solicitud DFT, GPAW en el rango dado, más D3(BJ) --------
def calculator(rank, label):
    from ase.calculators.mixing import SumCalculator
    from dftd3.ase import DFTD3
    from gpaw import FermiDirac
    from gpaw.calculator import GPAW
    dft = GPAW(mode="lcao", basis=SETTINGS["base"], xc=SETTINGS["xc"], h=SETTINGS["h"],
               kpts=tuple(SETTINGS["kpts"]), occupations=FermiDirac(SETTINGS["ensanchamiento_ev"]),
               spinpol=SETTINGS["espin"], charge=SETTINGS["carga"], symmetry="off",
               communicator=SOLO[rank], txt=str(WORK / f"{label}.txt"))
    return SumCalculator([dft, DFTD3(method=SETTINGS["xc"], damping="d3bj")])


# --- Extremos: geometrías finales DFT; momento inicial 1 en el Na como en las relajaciones --
def endpoint(site, path=None):
    atoms = read(path or folder(site) / "tareas" / "relax" / "final.extxyz")
    magmoms = np.zeros(len(atoms))
    magmoms[-1] = 1.0
    atoms.set_initial_magnetic_moments(magmoms)
    return atoms


first, last = endpoint(args.inicio), endpoint(args.fin, args.fin_archivo and HERE / args.fin_archivo)

# --- Energías de los extremos con el mismo GPAW (en paralelo: un extremo por rango) --------
cache = WORK / "extremos.json"
if cache.exists():
    ends = json.loads(cache.read_text(encoding="utf-8"))
else:
    ends = {}
    for i, (name, atoms) in enumerate(((args.inicio, first), (args.fin, last))):
        rank = i % world.size
        if world.rank == rank:
            single = atoms.copy()
            single.calc = calculator(rank, f"extremo_{name}")
            ends[name] = single.get_potential_energy()
            del single                    # libera la memoria antes de crear la imagen

    gathered = {}
    for i, name in enumerate((args.inicio, args.fin)):
        value = np.array([ends.get(name, 0.0)])
        world.broadcast(value, i % world.size)
        gathered[name] = float(value[0])
    ends = gathered
    if world.rank == 0:
        cache.write_text(json.dumps(ends, indent=1), encoding="utf-8")
    world.barrier()
parprint("extremos (eV):", ends, flush=True)

# --- Los extremos llevan su energía guardada y fuerza cero (son mínimos relajados): el NEB
# de ASE les pide fuerzas en cada paso y no deben recalcularse.
from ase.calculators.singlepoint import SinglePointCalculator  # noqa: E402

for atoms, name in ((first, args.inicio), (last, args.fin)):
    atoms.calc = SinglePointCalculator(atoms, energy=ends[name], forces=np.zeros((len(atoms), 3)))

# --- Imágenes: desde la trayectoria si existe (reanudar), si no por IDPP con imagen mínima --
traj_path = WORK / "neb.traj"
nframes = len(Trajectory(str(traj_path))) if traj_path.exists() else 0
if nframes >= NIMAGES + 2:
    frames = read(str(traj_path), index=f"-{NIMAGES + 2}:")
    images = [first] + [frame.copy() for frame in frames[1:-1]] + [last]
    parprint(f"reanudando desde {traj_path.name} ({nframes} cuadros)", flush=True)
else:
    images = [first] + [first.copy() for _ in range(NIMAGES)] + [last]
    NEB(images).interpolate("idpp", mic=True)
for image in images[1:-1]:
    image.set_initial_magnetic_moments(first.get_initial_magnetic_moments())

# --- Calculadores: la imagen intermedia i vive en el rango i ---------------------------------
for i, image in enumerate(images[1:-1]):
    if world.rank == i:
        image.calc = calculator(i, f"imagen_{i + 1}")

# --- NEB paralelo: el de ASE difunde el diccionario de resultados de cada imagen con un
# Bcast de buffers, que el MPI de GPAW rechaza (TypeError); aquí se difunden energía y fuerzas
# (arreglos) y cada rango arma el diccionario con ellas.
class ImageNEB(NEB):
    def _evaluate_images_mpi(self, energies, forces, results):
        mine = self.world.rank * (self.nimages - 2) // self.world.size + 1
        try:
            forces[mine - 1] = self.images[mine].get_forces()
            energies[mine] = self.images[mine].get_potential_energy()
        except Exception:
            self.world.sum_scalar(1.0)        # que los demás rangos también fallen
            raise
        if self.world.sum_scalar(0.0):
            raise RuntimeError("NEB paralelo: falló otra imagen")
        for i in range(1, self.nimages - 1):
            root = (i - 1) * self.world.size // (self.nimages - 2)
            self.world.broadcast(energies[i:i + 1], root)
            self.world.broadcast(forces[i - 1], root)
            results[i] = {"energy": float(energies[i]), "forces": forces[i - 1].copy()}


# --- NEB con imagen trepadora y FIRE; cada paso se añade a la trayectoria ------------------
neb = ImageNEB(images, climb=True, parallel=True, allow_shared_calculator=False)
optimizer = FIRE(neb, trajectory=str(traj_path), append_trajectory=nframes > 0,
                 logfile=str(WORK / "neb.log") if world.rank == 0 else None)
converged = optimizer.run(fmax=args.fmax, steps=args.pasos)

# --- Resultado: energías relativas al inicio, barrera en los dos sentidos -------------------
energies = [ends[args.inicio]] + [float(e) for e in neb.energies[1:-1]] + [ends[args.fin]]
relative = [e - energies[0] for e in energies]
metal = images[0].get_chemical_symbols()[-1]
na = [image.positions[-1].tolist() for image in images]
result = {"inicio": args.inicio, "fin": args.fin, "imagenes_intermedias": NIMAGES,
          "fmax": args.fmax, "convergido": bool(converged), "pasos": optimizer.nsteps,
          "energias_eV": energies, "relativas_eV": relative,
          "barrera_ida_eV": max(relative), "barrera_vuelta_eV": max(relative) - relative[-1],
          f"posiciones_{metal}": na, "ajustes": SETTINGS}
if world.rank == 0:
    (WORK / "resultado.json").write_text(json.dumps(result, indent=1, ensure_ascii=False),
                                         encoding="utf-8")
    write(str(WORK / "camino_final.extxyz"), images, parallel=False)
parprint(json.dumps({k: result[k] for k in ("relativas_eV", "barrera_ida_eV",
                                            "barrera_vuelta_eV", "convergido")}), flush=True)
raise SystemExit(0 if converged else 1)

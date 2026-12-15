"""Na, K and Ca in curved carbons with tbkit and the 3ob .skf set (DFTB2), mirroring dft_iones.

    uv run python estudios/iones_tb/tb_iones.py [NAME ...] [NAME@dft ...]

Phase 1 of step 4: the same structures as the DFT requests of ``estudios/dft_iones`` (read
from their ``estructura.extxyz``, so both start from the same geometry), relaxed with tbkit
on the 3ob integrals and repulsion, to see whether a tight-binding model is good enough to
screen the whole catalogue before anything else is computed with it.

What it is and is not:

* **3ob was made for DFTB3**; tbkit runs it as DFTB2 (second-order SCC, one Hubbard U per
  atom, no Hubbard derivatives). Whatever this gets wrong against DFT may be that, the set
  (fitted to cation-ligand chemistry, not to a metal giving charge to a π network) or both.
* **No spin.** The free Na and K atoms are spin-polarised in DFT and not here, so E_b
  against the free atom carries that difference. E_ins against the bulk metal and the
  ordering of sites do not, and are what the comparison is judged on.
* Same k rule as the DFT (30 Å per periodic axis, one point across a vacuum), Fermi-Dirac
  kT 0.05 eV, BFGS to 0.05 eV/Å with the cell fixed.

``NAME@dft`` starts instead from the last frame of that folder's GPAW relaxation and is saved
as ``<NAME>_desde_dft``: a second start, for when the DFT left the symmetric frame of the
host and the TB relaxation from ``estructura.extxyz`` did not (P_GC10_Na_s1). ``comparar.py``
takes the lower of the two.

One JSON per folder in ``resultados/``; a rerun skips what is there. A relaxation keeps its
trajectory and BFGS state (``resultados/<name>.traj``, ``<name>_bfgs.json``) and a relaunch
resumes from them. 3ob is read from
``skf_3ob/`` (``obtener_3ob.sh``), never from git.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from ase.io import read, write
from ase.io.trajectory import Trajectory
from ase.optimize import BFGS

from tbkit.calculator import TBCalculator
from tbkit.dft_exchange import kpts_for
from tbkit.skf import load_skf_set

# --- Rutas: carpetas DFT de referencia, 3ob y resultados -----------------------------------
HERE = Path(__file__).resolve().parent
DFT = HERE.parent / "dft_iones"
SKF = HERE / "skf_3ob"
OUT = HERE / "resultados"
SP = ("s", "px", "py", "pz")
KT = 0.05

# --- Modelo: integrales y repulsión de 3ob para C, Na, K y Ca (DFTB2 en tbkit) -------------
if not (SKF / "C-C.skf").exists():
    raise SystemExit(f"Falta 3ob en {SKF}: corre obtener_3ob.sh")
MODEL = load_skf_set(SKF, {"C": SP, "Na": SP, "K": SP, "Ca": SP}, name="3ob (DFTB2 en tbkit)")


def kpoints(atoms) -> tuple:
    """The DFT request's k mesh: 30 Å per axis, 1 across vacuum (the graphene's z)."""
    request = json.loads((DFT / atoms.info["carpeta"] / "solicitud.json").read_text())
    return tuple(request["ajustes"].get("kpts", kpts_for(atoms)))


def metal_charge(atoms) -> float | None:
    """Mulliken charge of the last atom when it is a metal (+ = electrons given away)."""
    if atoms[-1].symbol == "C":
        return None
    return float(atoms.get_charges()[-1])


# --- Un cálculo: leer la estructura de la carpeta DFT, relajar (si hay más de un átomo) -----
def run(name: str) -> dict:
    # «NAME@dft»: segundo arranque desde la geometría relajada por GPAW (<NAME>_desde_dft).
    folder, from_dft = (name[:-4], True) if name.endswith("@dft") else (name, False)
    if from_dft:
        name = f"{folder}_desde_dft"
    path = OUT / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text())
    atoms = read(DFT / folder / "estructura.extxyz")
    if from_dft:
        atoms.positions = read(DFT / folder / "tareas" / "relax" / "relax.traj", -1).positions
    atoms.info = {"carpeta": folder}
    kpts = kpoints(atoms)
    atoms.calc = TBCalculator(MODEL, kpts=kpts, kT=KT)
    start = time.time()
    steps, converged = 0, True
    if len(atoms) > 1 and not name.startswith("ref_"):
        # Reanudable: retoma las posiciones del último paso guardado y el estado de BFGS.
        OUT.mkdir(exist_ok=True)
        traj, state = OUT / f"{name}.traj", OUT / f"{name}_bfgs.json"
        done = 0
        if traj.exists() and traj.stat().st_size > 0:
            frames = read(traj, ":")
            done = len(frames)
            atoms.positions = frames[-1].positions
        with Trajectory(traj, "a", atoms) as log:
            optimizer = BFGS(atoms, logfile=None, restart=str(state), trajectory=log)
            converged = bool(optimizer.run(fmax=0.05, steps=max(300 - done, 1)))
        steps = done + optimizer.nsteps
    energy = float(atoms.get_potential_energy())
    row = {"carpeta": name, "energia_eV": energy, "atomos": len(atoms), "kpts": list(kpts),
           "convergida": converged, "pasos": steps, "segundos": round(time.time() - start, 1),
           "carga_metal": metal_charge(atoms)}
    if atoms[-1].symbol != "C" and "C" in atoms.get_chemical_symbols():
        cell = np.diag(np.asarray(atoms.cell))
        vectors = atoms.positions[:-1] - atoms.positions[-1]
        vectors -= cell * np.round(vectors / cell)
        row["MC_min_A"] = float(np.linalg.norm(vectors, axis=1).min())
    OUT.mkdir(exist_ok=True)
    write(OUT / f"{name}.extxyz", atoms, format="extxyz")
    path.write_text(json.dumps(row, indent=1))
    return row


# --- Todas las carpetas DFT (o las nombradas), en el mismo orden que correr_todas.sh -------
if __name__ == "__main__":
    order = ("ref_", "grafeno_4x4", "P_GC10", "P_GC11", "P_GC20", "D_GC10")
    names = sys.argv[1:] or [p.name for prefix in order for p in sorted(DFT.glob(f"{prefix}*"))
                             if (p / "solicitud.json").exists()]
    for name in names:
        row = run(name)
        print(f"{name:22s} E {row['energia_eV']:12.4f} eV  "
              f"M-C {row.get('MC_min_A', float('nan')):5.2f}  q {row.get('carga_metal')}  "
              f"{row['segundos']} s", flush=True)

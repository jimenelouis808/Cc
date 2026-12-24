"""tbkit + 3ob forces and energies at every frame of the GPAW relaxations with a metal.

    uv run python estudios/iones_tb/fuerzas_en_marcos_dft.py [FOLDER ...]

Data for a metal-carbon correction to 3ob (``correccion_mc.py``). The force on the metal
atom depends only on the metal-carbon interactions (no C-C term moves with it), so the
difference between the GPAW force and the tbkit force on it, frame by frame, is what a
metal-carbon pair correction has to supply, free of the 3ob C-C error. GPAW frames come
from ``dft_iones/<folder>/tareas/relax/relax.traj`` (PBE-D3(BJ), the same settings as the
insertion energies).

One JSON per folder in ``marcos/`` with, per frame, the GPAW and tbkit energies and the
forces on the metal; a rerun computes only the frames that are missing (resumable). The
k mesh, kT and model are those of ``tb_iones.py``.
"""
import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read

from tbkit.calculator import TBCalculator

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tb_iones import DFT, KT, MODEL, kpoints  # noqa: E402

# --- Rutas y carpetas por defecto: las relajaciones GPAW con K ------------------------------
HERE = Path(__file__).resolve().parent
OUT = HERE / "marcos"
DEFAULT = ("grafeno_4x4_K", "P_GC10_K_s1", "P_GC10_K_s1_dist")


def frames_of(folder: str) -> list:
    """Every frame of the folder's GPAW relaxation (energy and forces attached)."""
    return read(DFT / folder / "tareas" / "relax" / "relax.traj", ":")


# --- Una carpeta: energías y fuerza sobre el metal en cada marco, GPAW y tbkit -------------
def run(folder: str) -> dict:
    path = OUT / f"{folder}.json"
    data = json.loads(path.read_text()) if path.exists() else {"carpeta": folder, "marcos": []}
    frames = frames_of(folder)
    metal = len(frames[0]) - 1
    if frames[0][metal].symbol == "C":
        raise SystemExit(f"{folder}: el último átomo no es un metal")
    reference = read(DFT / folder / "estructura.extxyz")
    reference.info = {"carpeta": folder}
    kpts = kpoints(reference)
    for index in range(len(data["marcos"]), len(frames)):
        frame = frames[index]
        e_dft, f_dft = frame.get_potential_energy(), frame.get_forces()
        atoms = frame.copy()
        atoms.calc = TBCalculator(MODEL, kpts=kpts, kT=KT)
        e_tb, f_tb = atoms.get_potential_energy(), atoms.get_forces()
        data["marcos"].append({
            "indice": index, "E_dft": float(e_dft), "E_tb": float(e_tb),
            "F_metal_dft": f_dft[metal].tolist(), "F_metal_tb": f_tb[metal].tolist(),
            "posiciones": frame.positions.tolist(), "celda": np.asarray(frame.cell).tolist(),
            "simbolos": frame.get_chemical_symbols()})
        # Guardar tras cada marco: un reinicio del contenedor no pierde lo hecho.
        OUT.mkdir(exist_ok=True)
        path.write_text(json.dumps(data))
        print(f"{folder} marco {index + 1}/{len(frames)}: |ΔF_metal| "
              f"{np.linalg.norm(f_dft[metal] - f_tb[metal]):.3f} eV/Å", flush=True)
    return data


if __name__ == "__main__":
    for name in sys.argv[1:] or DEFAULT:
        run(name)

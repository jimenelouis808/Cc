"""A metal on the distorted P GC(1,0) framework: second start of an insertion (step 4, phase 0).

    uv run python estudios/ion_en_armazon.py P_GC10_K_s1 [P_GC10_Ca_s1 ...]

The DFT relaxation of ``dft_iones/P_GC10_Na_s1`` left the symmetric framework of the bare
host and fell about 2.7 eV (``anfitrion_distorsionado.py``); the bare host relaxed from that
framework, ``P_GC10_dist``, sits 2.57 eV below the symmetric ``P_GC10``. K did not leave the
symmetric framework (its carbons end 0.06 Å RMS from ``P_GC10`` and 0.32 Å from
``P_GC10_dist``), so its insertion energy against ``P_GC10_dist`` compares two different
frameworks, not two sites.

For each folder named this writes ``dft_iones/<folder>_dist``: the relaxed carbons of
``P_GC10_dist`` with the metal where the relaxed Na of ``P_GC10_Na_s1`` sits (the same site
s1, already adapted to this framework: Na-C 3.02 Å; the original start of the folder lands
2.40 Å from a carbon of the distorted framework), carried by the average shift between the
two frameworks (a relaxation may translate the whole cell), and the folder's own settings,
k mesh and resources. Only site s1 has a relaxed Na to take the position from.
``comparar.py`` takes, for each insertion, the lowest of ``<folder>`` and ``<folder>_dist``. carbonforge prepares the new folders
(``exchange.prepare``), as with the others.
"""
import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read

from tbkit.dft_exchange import write_request

# --- Rutas: el armazón distorsionado relajado (sin metal) y el Na relajado en s1 ----------
DFT = Path(__file__).resolve().parent / "dft_iones"
FRAME = read(DFT / "P_GC10_dist" / "tareas" / "relax" / "relax.traj", -1)
NA = read(DFT / "P_GC10_Na_s1" / "tareas" / "relax" / "relax.traj", -1)

if len(sys.argv) < 2:
    raise SystemExit(__doc__)

for name in sys.argv[1:]:
    source, target = DFT / name, DFT / f"{name}_dist"
    if (target / "solicitud.json").exists():
        print(f"{target.name} ya existe")
        continue
    # --- Estructura de partida: los C del armazón y el metal donde quedó el Na --------------
    if not name.endswith("_s1"):
        raise SystemExit(f"{name}: solo el sitio s1 tiene un Na relajado")
    start = read(source / "estructura.extxyz")
    carbons = [a.index for a in start if a.symbol == "C"]
    if len(carbons) != len(FRAME) or carbons != list(range(len(FRAME))):
        raise SystemExit(f"{name}: los C no coinciden con P_GC10_dist")
    cell = start.cell.diagonal()
    shift = FRAME.positions - NA.positions[carbons]
    shift -= cell * np.round(shift / cell)
    atoms = start.copy()
    atoms.positions[carbons] = FRAME.positions
    atoms.positions[len(carbons):] = NA.positions[len(carbons):] + shift.mean(axis=0)
    atoms.wrap()
    # --- Distancia metal-C más corta, para comprobar que el sitio no choca -----------------
    metal = len(atoms) - 1
    shortest = atoms.get_distances(metal, carbons, mic=True).min()
    print(f"{name}: desplazamiento medio {np.linalg.norm(shift.mean(axis=0)):.3f} Å, "
          f"M-C más corta {shortest:.2f} Å")
    # --- Solicitud: mismos ajustes, k y recursos que la carpeta de origen -------------------
    request = json.loads((source / "solicitud.json").read_text())
    write_request(target, atoms, request["tareas"], code="gpaw", settings=request["ajustes"],
                  resources=request["recursos"], name=target.name,
                  why=f"segundo arranque de {name}: el metal en su sitio de partida sobre el "
                      "armazón relajado de P_GC10_dist")
    print(f"escrita {target}")

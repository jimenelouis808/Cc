"""The carbon frame an inserted metal leaves, without the metal: one single point (step 4).

    uv run python estudios/marco_sin_metal.py grafeno_4x4_Na grafeno_4x4_K P_GC10_Na_s1 ...

An insertion energy against the bulk metal splits exactly into two parts, both at the
geometry the DFT relaxation of ``<folder>`` reached:

    E_ins = [E(frame) - E(host)] + [E(frame + M) - E(frame) - μ_M]
          =        E_def          +              E_int

E_def is what the carbon pays to take the shape the metal wants; E_int is what the metal
gains on that shape. tbkit's 3ob got K in P_GC10 0.37 eV too low, and a K-C pair correction
fitted to the forces on the metal did not transfer between hosts (``iones_tb/correccion_mc.py``);
splitting the energy says whether the error lives in the carbon (E_def) or in the metal
(E_int). Both methods are evaluated on the same DFT geometries (``iones_tb/descomponer.py``).

For each folder named this writes ``dft_iones/<folder>_marco``: the last frame of the
folder's GPAW relaxation with the metal removed, the folder's own settings, k mesh and
resources, and one single point (no relaxation: the frame is wanted exactly as the metal left
it). carbonforge prepares the new folders (``exchange.prepare``), as with the others.
"""
import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read

from tbkit.dft_exchange import write_request

# --- Rutas y la única tarea: un punto simple sobre el armazón tal cual -------------------
DFT = Path(__file__).resolve().parent / "dft_iones"
SINGLE = [{"id": "sp", "tipo": "punto_simple"}]

if len(sys.argv) < 2:
    raise SystemExit(__doc__)

for name in sys.argv[1:]:
    source, target = DFT / name, DFT / f"{name}_marco"
    if (target / "solicitud.json").exists():
        print(f"{target.name} ya existe")
        continue
    # --- Último marco de la relajación GPAW, sin el metal (el último átomo) ---------------
    result = json.loads((source / "resultado.json").read_text())
    if not result.get("terminado"):
        raise SystemExit(f"{name}: la relajación DFT no ha terminado")
    final = read(source / "tareas" / "relax" / "relax.traj", -1)
    if final[-1].symbol == "C" or any(a.symbol != "C" for a in final[:-1]):
        raise SystemExit(f"{name}: se esperaba carbono y un metal al final")
    frame = final[:-1].copy()
    frame.calc = None
    frame.set_initial_magnetic_moments(np.zeros(len(frame)))
    # --- Solicitud: mismos ajustes, k y recursos que la carpeta de origen ------------------
    request = json.loads((source / "solicitud.json").read_text())
    write_request(target, frame, SINGLE, code="gpaw", settings=request["ajustes"],
                  resources=request["recursos"], name=target.name,
                  why=f"armazón de {name} sin el metal: E_def = E(armazón) - E(anfitrión)")
    print(f"escrita {target} ({len(frame)} átomos)")

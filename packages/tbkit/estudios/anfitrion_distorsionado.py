"""Bare P GC(1,0) host started from the framework that Na distorts in DFT (step 4, phase 0).

    uv run python estudios/anfitrion_distorsionado.py

The DFT relaxation of ``dft_iones/P_GC10_Na_s1`` left the symmetric framework that the
bare host ``P_GC10`` had stopped at: after the Na broke the symmetry, the energy fell
about 2.7 eV with the carbon topology intact (every C three-bonded, bonds 1.32-1.45 Å).
A rigid shift of the cell reproduced energy and forces exactly, so the drop is physical,
not a boundary artefact. If the bare host also has that lower state, ``P_GC10`` is a
saddle or a metastable point and every insertion energy against it is wrong by about
that much.

This writes ``dft_iones/P_GC10_dist``: the latest framework of that relaxation without
the Na, with the same settings and k mesh as ``P_GC10``, to relax as the bare-host
reference. carbonforge prepares it (``exchange.prepare``), as with the other folders.
"""
import json
from pathlib import Path

from ase.io import read

from tbkit.dft_exchange import write_request

# --- Rutas: la relajación con Na y la solicitud del anfitrión simétrico ------------------
DFT = Path(__file__).resolve().parent / "dft_iones"
SOURCE = DFT / "P_GC10_Na_s1" / "tareas" / "relax" / "relax.traj"
HOST = json.loads((DFT / "P_GC10" / "solicitud.json").read_text())
TARGET = DFT / "P_GC10_dist"

# --- Armazón: último paso de la relajación con Na, sin el Na ------------------------------
frames = read(SOURCE, ":")
atoms = frames[-1].copy()
atoms.calc = None
del atoms[[a.index for a in atoms if a.symbol != "C"]]
atoms.wrap()
print(f"paso {len(frames) - 1} de P_GC10_Na_s1: E {frames[-1].get_potential_energy():.4f} eV, "
      f"{len(atoms)} C")

# --- Solicitud: mismos ajustes, k y recursos que P_GC10; solo cambia la geometría --------
if (TARGET / "solicitud.json").exists():
    raise SystemExit(f"{TARGET.name} ya existe")
write_request(TARGET, atoms, HOST["tareas"], code="gpaw", settings=HOST["ajustes"],
              resources=HOST["recursos"], name=TARGET.name,
              why=f"anfitrión desde el armazón que distorsiona el Na (paso {len(frames) - 1} "
                  "de P_GC10_Na_s1, sin el Na)")
print(f"escrita {TARGET}")

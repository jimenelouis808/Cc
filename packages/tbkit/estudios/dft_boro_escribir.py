"""DFT requests for B in Goldberg D GC(2,0): three sites relaxed by tbkit (xu_chnob, SCC).

    uv run python estudios/dft_boro_escribir.py estudios/dft_portatil

Site 49 (6,6,6) and site 19 (6,6,7) are the lowest of their classes and 0.02 eV apart in
tbkit; site 164 (6,6,7) is the highest measured, 0.36 eV above 19. DFT on the same
geometries says whether the within-class spread (which tbkit puts on the B-C bond length)
is real and whether the heptagon really buys nothing.
"""
import sys
from pathlib import Path

from ase.io import read

from tbkit.dft_exchange import write_request

# --- Rutas y ajustes del DFT -------------------------------------------------------------
HERE = Path(__file__).resolve().parent / "boro_gc20"
OUT = Path(sys.argv[1])
SETTINGS = {"xc": "PBE", "modo": "lcao", "base": "dzp", "h": 0.2,
            "kpts": [2, 2, 2], "gamma": True, "ensanchamiento_ev": 0.02, "espin": False, "carga": 0}
# Una solicitud por sitio: punto simple GPAW (LCAO dzp, PBE, k 2×2×2 con Γ) sobre la
# geometría que relajó tbkit.
for site, label in ((49, "666_mejor"), (19, "667_mejor"), (164, "667_peor")):
    atoms = read(HERE / f"gcd20_B{site}.extxyz")
    atoms.info = {"sitio": site}
    atoms.calc = None
    write_request(OUT / f"boro_GC20_sitio{site}_{label}", atoms,
                  [{"id": "sp", "tipo": "punto_simple"}], code="gpaw", settings=dict(SETTINGS),
                  resources={"mpi": 4, "hilos": 1, "memoria_gb": 24},
                  why=f"B en el sitio {site} ({label}) de Goldberg D GC(2,0), geometría de tbkit")

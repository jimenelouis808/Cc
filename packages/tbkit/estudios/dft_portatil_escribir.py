"""Write the nanocarbon-dft/1 requests for the laptop (GPAW).

    uv run python estudios/dft_portatil_escribir.py estudios/dft_portatil

Three groups, each answering one question the tbkit models cannot settle alone:

* ``bandas_*``  -- band edges at Γ, X, M and R (a Γ-centred 2x2x2 mesh holds the four) of the
  Tagami P schwarzites (8-4-2-p: indirect gap 0.38 eV M->X in their DFT) and of Goldberg P
  GC(1,1) and GC(2,0), where the π and Xu models disagree.
* ``h2_*``      -- H2 on graphene and on BC31 with DFT-D3: the binding the boron literature
  quotes (about -5 -> -7 kJ/mol) before anything curved is trusted.
* ``boro_*``    -- written by ``dft_boro_escribir.py`` once the tbkit relaxation picks the sites.
"""
import sys
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import graphene
from ase.io import read

from tbkit.dft_exchange import write_request

# --- Rutas y recursos del portátil (4 procesos MPI, 24 GB) --------------------------------
ROOT = Path(__file__).resolve().parents[3]
OUT = Path(sys.argv[1])
LAPTOP = {"mpi": 4, "hilos": 1, "memoria_gb": 24}

# --- Grupo 1: bordes de banda de las schwarzitas P y Goldberg (punto simple + DOS) -------
# --- bands: LCAO dzp, the mode tbkit's GPAW references were made in
BANDS = {"xc": "PBE", "modo": "lcao", "base": "dzp", "h": 0.2,
         "kpts": [2, 2, 2], "gamma": True, "ensanchamiento_ev": 0.02, "espin": False, "carga": 0}
structures = {f"bandas_tagami_{n}": ROOT / "packages/tbkit/estudios/schwarzitas_tagami"
              / f"tagami_{n}.extxyz" for n in ("8-4-2-p", "6-1-1-p", "6-1-2-p", "6-1-3-p")}
structures["bandas_goldberg_P_GC11"] = ROOT / "catalogo/xyz/goldberg-primitive_m1n1.xyz"
structures["bandas_goldberg_P_GC20"] = ROOT / "catalogo/xyz/goldberg-primitive_m2n0.xyz"
for name, path in structures.items():
    atoms = read(path)
    atoms.info = {}
    write_request(OUT / name, atoms, [{"id": "sp", "tipo": "punto_simple"},
                                      {"id": "dos", "tipo": "dos", "sigma_ev": 0.05}],
                  code="gpaw", settings=dict(BANDS), resources=LAPTOP, name=name,
                  why="bordes de banda en Γ, X, M y R para validar los modelos π y Xu de tbkit")

# --- Grupo 2: H2 sobre grafeno y BC31 con D3 (referencia de fisisorción) ---------------
# --- H2 physisorption benchmark, PBE-D3 in plane waves: a localized basis carries a
# superposition error the size of the few kJ/mol being measured.
H2 = {"xc": "PBE", "modo": "pw", "ecut_ev": 500.0, "vdw_corr": "dft-d3",
      "kpts": [6, 6, 1], "ensanchamiento_ev": 0.02, "espin": False, "carga": 0}
VACUUM = 20.0
sheet = graphene(a=2.467, vacuum=VACUUM / 2).repeat((4, 4, 1))   # 32 C, 9.87 Å
sheet.pbc = True
doped = sheet.copy()
doped[0].symbol = "B"                                            # BC31, 3.1 % B


# Centro de un hexágono que contiene a «atom»: sitio hueco donde se pone el H2.
def hollow_of(atoms, atom):
    """Centre of a hexagon containing ``atom``: the mean of it and its nearest five around one ring."""
    d = atoms.get_distances(atom, range(len(atoms)), mic=True, vector=True)
    near = np.argsort(np.linalg.norm(d, axis=1))[1:4]             # its three neighbours
    return atoms.positions[atom] + d[near[0]] + d[near[1]]         # across the ring from atom


# La lámina con un H2 vertical a «height» Å sobre ese punto.
def with_h2(atoms, centre, height=3.0):
    z = atoms.positions[:, 2].mean() + height
    h2 = Atoms("H2", positions=[[centre[0], centre[1], z], [centre[0], centre[1], z + 0.741]])
    return atoms + h2


# H2 aislado en una caja (para la energía de enlace), y las cuatro solicitudes de la
# lámina: sola y con H2 (relajada y luego punto simple), con y sin boro.
molecule = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.741]], cell=[15.0, 15.0, 15.0], pbc=True)
molecule.center()
centre = hollow_of(sheet, 0)
jobs = {
    "h2_grafeno": (sheet, False), "h2_grafenoB": (doped, False),
    "h2_grafeno_con_H2": (with_h2(sheet, centre), True),
    "h2_grafenoB_con_H2": (with_h2(doped, centre), True),
}
for name, (atoms, relax) in jobs.items():
    tasks = ([{"id": "relax", "tipo": "relajar", "fmax": 0.01, "pasos": 300},
              {"id": "sp", "tipo": "punto_simple", "sobre": "relax"}] if relax
             else [{"id": "sp", "tipo": "punto_simple"}])
    write_request(OUT / name, atoms, tasks, code="gpaw", settings=dict(H2), resources=LAPTOP,
                  name=name, why="referencia H2 en grafeno y BC31 con D3 (−5 → −7 kJ/mol)")
write_request(OUT / "h2_molecula", molecule, [{"id": "sp", "tipo": "punto_simple"}], code="gpaw",
              settings={**H2, "kpts": [1, 1, 1]}, resources=LAPTOP, name="h2_molecula",
              why="H2 aislado, para la energía de enlace")
print("escritas:", sorted(p.name for p in OUT.iterdir()))

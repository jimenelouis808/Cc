"""Fase 3b del paso 4: ¿acierta el cribado TB la línea de corte? DFT de goldberg-primitive m2n1.

    uv run python estudios/iones_corte_tb.py estudios/dft_iones

El cribado con tbkit + 3ob (``iones_tb/cribado_na.md``) deja a la mayoría de los anfitriones del
catálogo «m» con E_ins > 0 (el Na se depositaría como metal). La fase 3 solo comprobó en DFT el
anfitrión más favorable (diamond GC(1,0)); aquí se mira uno que el cribado parte en dos:
goldberg-primitive m2n1 (336 C), con s2 favorable (E_ins TB −0.42 eV) y s1 desfavorable
(+0.16 eV). Si DFT reproduce el signo de los dos sitios, el cribado sirve para ordenar el
catálogo; si no, sabemos cuánto margen darle.

Puntos simples en la geometría TB, no relajaciones: en diamond GC(1,0) la E_ins de un punto simple
en el mínimo TB quedó +0.05 a +0.13 eV por encima de la relajada, con el mismo orden de sitios
(primer y último paso de ``Dtb_GC10*/tareas/relax/relax.traj``). Los dos sitios de m2n1 están
separados por 0.58 eV en TB, mucho más que ese error; y una relajación de 337 átomos serían ~10 h
por carpeta en este contenedor, frente a ~1 h de un punto simple.

Carpetas (``Ptb_GC21`` = primitive GC(2,1) desde TB, el patrón que lee ``iones_analizar.py``):
el anfitrión, ``Ptb_GC21_Na_s1`` y ``Ptb_GC21_Na_s2``. Mismos ajustes que ``Dtb_GC10`` (PBE +
D3(BJ), LCAO dzp, Γ, espín, el Na arranca con 1 μB).
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from ase.io import read

from tbkit.dft_exchange import write_request

# --- Rutas: carpetas DFT de salida, mínimos TB del cribado de entrada ----------------------
OUT = Path(sys.argv[1])
TB = Path(__file__).resolve().parent / "iones_tb" / "resultados_cribado"
TEMPLATE = OUT / "Dtb_GC10_Na_s1"        # ajustes y run_dft.py de la fase 3

# --- Qué se escribe: carpeta nueva <- geometría TB final, y el motivo que queda en la solicitud
JOBS = {
    "Ptb_GC21": (TB / "goldberg-primitive_m2n1.extxyz",
                 "anfitrión solo, punto simple en el mínimo TB 3ob"),
    "Ptb_GC21_Na_s2": (TB / "goldberg-primitive_m2n1_Na_s2.extxyz",
                       "Na en la cavidad 2, punto simple en el mínimo TB (E_ins TB -0.42 eV)"),
    "Ptb_GC21_Na_s1": (TB / "goldberg-primitive_m2n1_Na_s1.extxyz",
                       "Na en la cavidad 1, punto simple en el mínimo TB (E_ins TB +0.16 eV)"),
}

# --- Ajustes de la fase 3 (Γ) y una sola tarea: el punto simple ---------------------------
template = json.loads((TEMPLATE / "solicitud.json").read_text(encoding="utf-8"))
settings = template["ajustes"]
tasks = [{"id": "punto", "tipo": "punto_simple"}]
resources = {**template.get("recursos", {}), "mpi": 2}

# --- Escribir cada carpeta: geometría TB, momento inicial del metal y el driver de GPAW -----
for name, (source, why) in JOBS.items():
    folder = OUT / name
    if (folder / "solicitud.json").exists():
        print(f"{name}: ya existe, se deja como está")
        continue
    atoms = read(source)
    magmoms = np.where(np.array(atoms.get_chemical_symbols()) == "C", 0.0, 1.0)
    atoms.set_initial_magnetic_moments(magmoms)
    atoms.calc = None
    write_request(folder, atoms, tasks, code="gpaw", settings=settings,
                  resources=resources, name=name, why=why)
    shutil.copy(TEMPLATE / "run_dft.py", folder / "run_dft.py")
    print(f"{name}: {len(atoms)} átomos desde {source.name}")

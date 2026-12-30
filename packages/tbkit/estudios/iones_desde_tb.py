"""Fase 3 del paso 4: solicitudes DFT de los mejores candidatos del cribado TB, desde la geometría TB.

    uv run python estudios/iones_desde_tb.py estudios/dft_iones

El cribado con tbkit + 3ob (``iones_tb/cribado_na.md``) dejó a la diamond GC(1,0) (224 C,
``D_GC10``) como el anfitrión más favorable para Na: E_ins TB de -0.97 (s1), -1.04 (s2) y -0.85 eV
(se). Esas carpetas existen en ``dft_iones`` desde la fase 0, pero con la geometría de partida
sin relajar; en este contenedor cada paso de relajación DFT de 224 átomos lleva del orden de una
hora, así que aquí se escriben carpetas nuevas que arrancan de los mínimos de TB y solo tienen
que corregir la diferencia entre 3ob y PBE-D3.

Carpetas nuevas (``Dtb_GC10`` = D GC(1,0) desde TB, con el mismo patrón de nombres que lee
``iones_analizar.py``): el anfitrión, ``Dtb_GC10_Na_s1``, ``_s2`` y ``_se``. Mismos
ajustes que ``D_GC10`` salvo la malla k (PBE + D3(BJ), LCAO dzp, Γ, espín, el Na arranca con 1 μB).

El anfitrión de referencia es el TB relajado sin metal; si el Na distorsiona el armazón (como
pasó en P GC(1,0)), ``anfitrion_distorsionado.py`` escribe después la referencia desde el
armazón que deja el metal.

``super-cubic m1n0_f6`` (684 C, se -0.71 eV en TB) no entra: triplica los átomos de D GC(1,0) y
la diagonalización LCAO escala con el cubo, así que serían semanas en 4 núcleos.

Malla k: Γ. La de la fase 0 (2x2x2, regla de 20 Å) no cabe en el contenedor: al iniciar GPAW
pide ~12 GB por proceso (225 átomos, dzp, 2929 orbitales, espín), así que con 4 procesos el
núcleo lo mata, y en serie, una relajación serían días. En Γ el cálculo es real, cabe (~2 GB) y
va ~45 s por iteración SCF en un proceso. ``iones_tb/k_gamma.py`` mide con el mismo modelo TB el
error de Γ en E(anfitrión+Na) - E(anfitrión) (``k_gamma.md``); ese error acompaña a los números.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from ase.io import read

from tbkit.dft_exchange import write_request

# --- Rutas: carpetas DFT de salida, resultados TB de entrada --------------------------------
OUT = Path(sys.argv[1])
TB = Path(__file__).resolve().parent / "iones_tb"
TEMPLATE = OUT / "D_GC10_Na_s1"          # de aquí salen los ajustes y el run_dft.py de GPAW

# --- Qué se escribe: carpeta nueva <- geometría TB final, y el motivo que queda en la solicitud
JOBS = {
    "Dtb_GC10": (TB / "resultados" / "D_GC10.extxyz", "anfitrión solo, desde el mínimo TB 3ob"),
    "Dtb_GC10_Na_s1": (TB / "resultados" / "D_GC10_Na_s1.extxyz",
                       "Na en la cavidad 1, desde el mínimo TB 3ob (E_ins TB -0.97 eV)"),
    "Dtb_GC10_Na_s2": (TB / "resultados" / "D_GC10_Na_s2.extxyz",
                       "Na en la cavidad 2, desde el mínimo TB 3ob (E_ins TB -1.04 eV)"),
    "Dtb_GC10_Na_se": (TB / "resultados_cribado" / "goldberg-diamond_m1n0_Na_se.extxyz",
                       "Na en la cavidad estrecha, desde el mínimo TB 3ob (E_ins TB -0.85 eV)"),
    # K en los dos sitios del canal ancho (2.6-2.8 Å de holgura): el ion más grande, donde la
    # curvatura puede frenar la difusión; luego NEB s1 -> s2 como el del Na (neb/).
    # En TB el K de s1 resbala hasta s2 (los dos mínimos K quedan a 0.2 Å, en s2): s1 arranca
    # del Na de s1 ya relajado en DFT, cambiando Na por K, para ver si s1 es mínimo del K.
    "Dtb_GC10_K_s1": (OUT / "Dtb_GC10_Na_s1" / "tareas" / "relax" / "final.extxyz",
                      "K en la cavidad 1, desde el Na de s1 relajado en DFT (Na -> K)"),
    "Dtb_GC10_K_s2": (TB / "resultados" / "D_GC10_K_s2.extxyz",
                      "K en la cavidad 2, desde el mínimo TB 3ob"),
    # Ca en los dos sitios del canal ancho: arranca de los Na ya relajados en DFT (Na -> Ca),
    # porque el 3ob falla con el Ca (fase 1) y su mínimo TB no es de fiar.
    "Dtb_GC10_Ca_s1": (OUT / "Dtb_GC10_Na_s1" / "tareas" / "relax" / "final.extxyz",
                       "Ca en la cavidad 1, desde el Na de s1 relajado en DFT (Na -> Ca)"),
    "Dtb_GC10_Ca_s2": (OUT / "Dtb_GC10_Na_s2" / "tareas" / "relax" / "final.extxyz",
                       "Ca en la cavidad 2, desde el Na de s2 relajado en DFT (Na -> Ca)"),
    # El NEB Ca s1 -> s1' dejó la imagen 1 (Ca a medio camino entre s1 y s2) 0.06 eV por debajo
    # de s1: el centro de s1 es un punto de simetría con fuerza nula, no un mínimo. Se relaja
    # desde esa imagen para hallar el mínimo verdadero del Ca, desplazado hacia s2.
    "Dtb_GC10_Ca_s1d": (OUT / "neb" / "Ca_s1-Ca_s1b" / "imagen_1.extxyz",
                        "Ca desplazado de s1 hacia s2, desde la imagen 1 del NEB Ca s1 -> s1'"),
}

# --- Ajustes, tareas y recursos copiados de la solicitud de la fase 0 -----------------------
template = json.loads((TEMPLATE / "solicitud.json").read_text(encoding="utf-8"))
settings = {**template["ajustes"], "kpts": [1, 1, 1]}
tasks = template["tareas"]
resources = template.get("recursos")

# --- Escribir cada carpeta: geometría TB, momento inicial del metal y el driver de GPAW -----
for name, (source, why) in JOBS.items():
    folder = OUT / name
    if (folder / "solicitud.json").exists():
        print(f"{name}: ya existe, se deja como está")
        continue
    atoms = read(source)
    # El metal es el último átomo: se pone el del nombre de la carpeta (Na -> K si hace falta).
    parts = name.split("_")
    if len(parts) > 3:
        atoms.symbols[-1] = parts[2]
    magmoms = np.where(np.array(atoms.get_chemical_symbols()) == "C", 0.0, 1.0)
    atoms.set_initial_magnetic_moments(magmoms)
    atoms.calc = None
    write_request(folder, atoms, [dict(t) for t in tasks], code="gpaw", settings=settings,
                  resources=resources, name=name, why=why)
    shutil.copy(TEMPLATE / "run_dft.py", folder / "run_dft.py")
    print(f"{name}: {len(atoms)} átomos ({atoms.get_chemical_symbols()[-1]}) desde {source.name}")

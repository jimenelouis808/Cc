"""¿Basta el punto Γ para E_ins de Na en la diamond GC(1,0)? Prueba con tbkit 3ob antes del DFT.

    OMP_NUM_THREADS=1 uv run python estudios/iones_tb/k_gamma.py

La fase 3 pedía GPAW con k 2x2x2 (regla de 20 Å) en D GC(1,0), 225 átomos: no cabe en el
contenedor (pico de ~12 GB por proceso al iniciar) y en serie serían días por relajación. Con Γ
cabe y va ~45 s por iteración SCF. Antes de cambiar, el mismo modelo TB que hizo el cribado dice
cuánto se mueve E_ins entre Γ, 2x2x2 y 3x3x3 a geometría fija (los mínimos TB que arrancan el
DFT). μ_Na se cancela en la diferencia, así que basta E(anfitrión+Na) - E(anfitrión).

Cada energía se guarda en ``k_gamma_energias.json`` en cuanto sale, y un relanzamiento solo
calcula las que faltan: cada punto simple con Na en 2x2x2 tarda horas compartiendo CPU con GPAW.
``--mallas 1 2`` limita las mallas; la referencia de la tabla es la más densa pedida.

Escribe ``k_gamma.md``.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tb_iones import KT, MODEL  # noqa: E402

from tbkit.calculator import TBCalculator  # noqa: E402

# --- Geometrías: mínimos TB del anfitrión y de cada sitio (las mismas que arrancan el DFT) ----
HERE = Path(__file__).resolve().parent
FILES = {"anfitrión": HERE / "resultados" / "D_GC10.extxyz",
         "s1": HERE / "resultados" / "D_GC10_Na_s1.extxyz",
         "s2": HERE / "resultados" / "D_GC10_Na_s2.extxyz",
         "se": HERE / "resultados_cribado" / "goldberg-diamond_m1n0_Na_se.extxyz"}
CACHE = HERE / "k_gamma_energias.json"

# --- Opciones: qué mallas n x n x n calcular (la más densa es la referencia) -----------------
parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--mallas", type=int, nargs="+", default=[1, 2, 3],
                    help="lados n de las mallas n x n x n, de menor a mayor (por defecto 1 2 3)")
args = parser.parse_args()
MESHES = [(n, n, n) for n in sorted(args.mallas)]


# --- Energía de un punto simple con la malla k pedida (mismo modelo y kT que el cribado) ----
def energy(atoms, kpts) -> float:
    atoms = atoms.copy()
    atoms.calc = TBCalculator(MODEL, kpts=kpts, kT=KT)
    return atoms.get_potential_energy()


# --- Energías por malla (reanudable: lo ya calculado se lee de la caché) ---------------------
structures = {name: read(path) for name, path in FILES.items()}
cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
energies = {}
for kpts in MESHES:
    for name, atoms in structures.items():
        key = f"{name} {kpts[0]}x{kpts[1]}x{kpts[2]}"
        if key not in cache:
            cache[key] = energy(atoms, kpts)
            CACHE.write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")
        energies[name, kpts] = cache[key]
        print(f"{name} {kpts}: {energies[name, kpts]:.4f} eV", flush=True)

# --- Diferencias E(anfitrión+Na) - E(anfitrión) por sitio y malla ----------------------------

rows = []
for site in ["s1", "s2", "se"]:
    delta = {k: energies[site, k] - energies["anfitrión", k] for k in MESHES}
    rows.append((site, delta))

# --- Tabla: ΔE de cada malla y su diferencia con la más densa ------------------------------
ref = MESHES[-1]
lines = ["# E_ins de Na en D GC(1,0) según la malla k (tbkit 3ob, geometría TB fija)", "",
         "ΔE = E(anfitrión+Na) - E(anfitrión) en eV; μ_Na se cancela entre mallas. "
         f"Diferencia frente a {ref[0]}x{ref[1]}x{ref[2]}.", "",
         "| sitio | " + " | ".join(f"ΔE {k[0]}x{k[1]}x{k[2]}" for k in MESHES)
         + "".join(f" | {k[0]}x{k[1]}x{k[2]} − ref" for k in MESHES[:-1]) + " |",
         "|---" * (2 * len(MESHES)) + "|"]
for site, delta in rows:
    lines.append(f"| {site} | " + " | ".join(f"{delta[k]:.3f}" for k in MESHES)
                 + "".join(f" | {delta[k] - delta[ref]:+.3f}" for k in MESHES[:-1]) + " |")
worst = max(abs(delta[MESHES[0]] - delta[ref]) for _, delta in rows)
lines += ["", f"Mayor error de Γ: {worst:.3f} eV ({'basta Γ' if worst < 0.05 else 'Γ no basta'}, "
          "criterio 0.05 eV, un cuarto del error TB frente a DFT de la fase 1)."]
(HERE / "k_gamma.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
print("energías totales Γ (eV):", {n: round(energies[n, (1, 1, 1)], 3) for n in structures},
      "spread", np.ptp(list(energies.values())).round(1))

"""SCF con espín libre en ±k·s de un modo de L5 (pentágono 1378): ¿es α(Q) lineal con espín?

Sin espín, GPAW en el 1378 es muy no lineal en Q (F3-1: A = 93 con ±s y 4933 con ±2s), por el
grupo de niveles vacíos a ~0.1 eV del semilleno. Con espín el semilleno se separa en ↑/↓; si los
denominadores pequeños desaparecen, dα/dQ con ±s/2 debe igualar el de ±s (gpaw_alpha_espin.py).
Mismo cálculo y lo mismo guardado que gpaw_alpha_espin.py (importado de allí), en las geometrías
x0 ± k·u, con x0 = (p + m)/2 y u = (p − m)/2, como la variante «escala» de gpaw_alpha_f3.py.
Se corre dentro de la carpeta del dopante:

    python ../gpaw_alpha_espin_escala.py mode_1378 0.5

Escribe mode_KKKK_espin_escalaK.json, reanudable por SCF; el −s parte de la densidad de +s.
"""
# --- Módulos ---------------------------------------------------------------------------
import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read
from gpaw import GPAW

# Guion hermano en la misma carpeta, aunque `gpaw python` no la ponga en sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpaw_alpha import SETTINGS, field_of  # noqa: E402
from gpaw_alpha_espin import MOMENTO_INICIAL, anillo_de_n, resultado  # noqa: E402


# --- Geometrías ±k·u alrededor del centro del modo --------------------------------------------
def geometrias(mode, k):
    p, m = read(f"{mode}_p.extxyz"), read(f"{mode}_m.extxyz")
    x0, u = 0.5 * (p.positions + m.positions), 0.5 * (p.positions - m.positions)
    p.positions, m.positions = x0 + k * u, x0 - k * u
    return {"p": p, "m": m}


# --- Un modo y una escala: para cada campo, +k·s desde cero y −k·s desde la densidad de +k·s ---
def run(mode, k):
    out = Path(f"{mode}_espin_escala{k:g}.json")
    data = json.loads(out.read_text()) if out.exists() else {}
    data.setdefault("escala", k)
    geoms = geometrias(mode, k)
    for tag in ("0", "x", "y"):
        atoms = None
        for geom in ("p", "m"):
            key = f"{geom}_{tag}"
            if key in data:
                continue
            new = geoms[geom].copy()
            if atoms is None:
                # Primer SCF de este campo (o reanudación): calculador nuevo con momento inicial.
                atoms = new
                anillo = anillo_de_n(atoms)
                magmoms = np.zeros(len(atoms))
                magmoms[anillo] = MOMENTO_INICIAL / len(anillo)
                atoms.set_initial_magnetic_moments(magmoms)
                data.setdefault("anillo_momento_inicial", anillo)
                atoms.calc = GPAW(txt=f"{out.stem}_{key}.txt", external=field_of(tag),
                                  spinpol=True, **SETTINGS)
            else:
                # Mismo calculador y campo, átomos movidos: parte de la densidad anterior.
                atoms.calc.set(txt=f"{out.stem}_{key}.txt")
                atoms.set_positions(new.positions)
            data[key] = resultado(atoms)
            # −k·s debe ser un cálculo nuevo: su dipolo no puede ser idéntico al de +k·s.
            if geom == "m" and data[key]["dipolo"] == data[f"p_{tag}"]["dipolo"]:
                raise RuntimeError(f"{key}: dipolo idéntico al de p_{tag} (¿no recalculó?)")
            out.write_text(json.dumps(data))
            print(mode, k, key, data[key]["dipolo"], "M =", data[key]["momento_total"], flush=True)


if __name__ == "__main__":
    run(sys.argv[1], float(sys.argv[2]))

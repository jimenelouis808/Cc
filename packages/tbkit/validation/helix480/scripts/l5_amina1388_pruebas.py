"""Pruebas del fallo de L5 en la amina, modo 1388 (tbkit −32/−29 frente a GPAW −1.0/−1.3).

El modo no mueve la amina (peso a menos de 10 Å del N: 0.00): es un modo de la red de carbono.
Tres preguntas, todas con polarizability_wire (bordes abiertos, solo cargas: los dipolos
cambian ∂α/∂Q menos de un 2 %):

  pristine_kz2   el mismo desplazamiento sobre la hélice pristine: ¿falla también sin dopante?
                 (si sí, es la red de carbono de tbkit; GPAW de este caso, pedido a la Legión)
  amina_kz4      la amina con 4 k a lo largo del eje en vez de 2: ¿convergencia en k?
  amina_kt01     la amina con kT 0.01 eV (la de GPAW) en vez de 0.05: ¿ensanchamiento?
  control_kz4    amina modo 1259 (el que coincide con GPAW) con 4 k: control de la prueba en k
  pristine_kt01  la pristine con kT 0.01 eV (añadida al ver que kT decide la amina 1388)

Uso, desde packages/tbkit:
    python validation/helix480/scripts/l5_amina1388_pruebas.py [PRUEBA ...]
Escribe validation/helix480/l5_hilo/pruebas_amina_1388/PRUEBA.json (reanudable por geometría;
un archivo por prueba, para poder correrlas en paralelo).
"""
# --- Módulos ---------------------------------------------------------------------------
import json
import sys
from pathlib import Path

from ase.io import read

from tbkit.dipoles import polarizability_wire
from tbkit.hamiltonian import System
from tbkit.kpoints import mesh
from tbkit.params import load_parameters
from tbkit.recipes import helix_study as hs

# --- Ajustes: los de l5_hilo_tbkit.py, y lo que cambia cada prueba ------------------------
CAMPO = 0.005
L5 = Path("validation/legion/helix480_raman/amina_a031_h037")
SALIDA = Path("validation/helix480/l5_hilo/pruebas_amina_1388")
PRUEBAS = {
    "pristine_kz2": dict(modo=1388, kz=2, kT=0.05, pristine=True),
    "amina_kz4": dict(modo=1388, kz=4, kT=0.05, pristine=False),
    "amina_kt01": dict(modo=1388, kz=2, kT=0.01, pristine=False),
    "control_kz4": dict(modo=1259, kz=4, kT=0.05, pristine=False),
    "pristine_kt01": dict(modo=1388, kz=2, kT=0.01, pristine=True),
}


def geometria(modo, signo, pristine):
    # Geometría ±s del modo; en la pristine, el mismo desplazamiento de los 480 átomos del
    # anfitrión (la amina los pone primero y en orden) sobre la hélice pristine relajada.
    atoms = read(L5 / f"mode_{modo:04d}_{signo}.extxyz")
    if not pristine:
        return atoms
    otro = read(L5 / f"mode_{modo:04d}_{'m' if signo == 'p' else 'p'}.extxyz")
    medio = 0.5 * (atoms.positions[:480] - otro.positions[:480])
    base = hs.relaxed("pristine").copy()
    base.positions += medio
    return base


# --- Programa: cada prueba, sus dos geometrías y su dα/dQ ---------------------------------
if __name__ == "__main__":
    SALIDA.mkdir(parents=True, exist_ok=True)
    model = load_parameters("xu_chn")
    modos = {m["mode"]: m for m in json.loads((L5 / "modes.json").read_text())["modes"]}
    for nombre in sys.argv[1:] or PRUEBAS:
        p = PRUEBAS[nombre]
        out = SALIDA / f"{nombre}.json"
        res = json.loads(out.read_text()) if out.exists() else {}
        for g in ("p", "m"):
            clave = f"{nombre}_{g}"
            if clave in res:
                continue
            system = System.build(geometria(p["modo"], g, p["pristine"]), model)
            kpts, weights = mesh(system, p["kz"])
            a = polarizability_wire(system, field=CAMPO, kT=p["kT"], kpts=kpts, weights=weights,
                                    onsite_dipoles=False, extra_polarizability=False)
            res[clave] = {"xx": float(a[0, 0]), "yy": float(a[1, 1]), "xy": float(a[0, 1])}
            out.write_text(json.dumps(res, indent=1))
            print(clave, res[clave], flush=True)
        s = modos[p["modo"]]["step_Q"]
        res[f"{nombre}_dalpha_dQ"] = {c: (res[f"{nombre}_p"][c] - res[f"{nombre}_m"][c]) / (2 * s)
                                      for c in ("xx", "yy", "xy")}
        out.write_text(json.dumps(res, indent=1))
        print(nombre, res[f"{nombre}_dalpha_dQ"], flush=True)

"""Escribe el Na en un sitio equivalente por simetría a otro ya relajado con DFT, como extremo de NEB.

    /home/user/Cc/.venv/bin/python sitio_equivalente.py s1 s2 s1b.extxyz   # canal s1 → s2 → s1b
    /home/user/Cc/.venv/bin/python sitio_equivalente.py se se seb.extxyz   # salto se → se′
    /home/user/Cc/.venv/bin/python sitio_equivalente.py K_s1 s2 K_s1b.extxyz   # K: s1 → s1′ por s2

Un sitio sin metal delante (``s1``) es el del Na; con él (``K_s1``) es la relajación
``Dtb_GC10_K_s1``. El metal es el último átomo.

Toma el sitio ``SITIO`` (relajación ``Dtb_GC10_Na_<SITIO>``), le aplica las operaciones de simetría
cúbicas del anfitrión y se queda con la copia más cercana al Na de ``JUNTO_A`` que no sea el propio
sitio (ni una copia casi encima, < 0.2 Å, de las que salen junto a un eje). Los átomos del anfitrión
se reordenan al orden de las relajaciones DFT, que es lo que el NEB necesita para emparejarlos, y se
llevan a la imagen mínima de la estructura de ``JUNTO_A`` para que ningún átomo cruce la celda.
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
from ase.geometry import find_mic
from ase.io import read, write
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
DFT = HERE.parent

# --- Opciones: sitio a copiar, sitio junto al que buscar la copia y archivo de salida -------
parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("sitio", help="sitio relajado que se copia por simetría (s1, s2, se)")
parser.add_argument("junto_a", help="sitio junto al que se busca la copia (el inicio del NEB)")
parser.add_argument("salida", help="extxyz de salida, en esta carpeta")
args = parser.parse_args()


def relaxed(name):
    return read(DFT / name / "tareas" / "relax" / "final.extxyz")


# --- Carpeta DFT de un sitio: «s1» es el Na en s1; «K_s1», el K en s1 -----------------------
def site_folder(site):
    return "Dtb_GC10_" + (site if "_" in site else f"Na_{site}")


# --- Estructuras DFT relajadas: anfitrión, Na en el sitio y Na en el inicio del NEB ---------
host = relaxed("Dtb_GC10")
site = relaxed(site_folder(args.sitio))
start = relaxed(site_folder(args.junto_a))
frac = host.get_scaled_positions() % 1
tree = cKDTree(frac, boxsize=1.0)

# --- Operaciones de simetría del anfitrión: las 48 rotaciones cúbicas con su traslación -----
ops = []
for perm in itertools.permutations(range(3)):
    for signs in itertools.product((1, -1), repeat=3):
        rot = np.zeros((3, 3))
        for row, (col, sign) in enumerate(zip(perm, signs)):
            rot[row, col] = sign
        for k in range(len(frac)):
            shift = (frac[k] - rot @ frac[0]) % 1
            if tree.query((frac @ rot.T + shift) % 1)[0].max() < 0.01:
                ops.append((rot, shift))

# --- Copia del sitio más cercana al inicio, distinta del sitio calculado ---------------------
na = site.get_scaled_positions()[-1] % 1
here = start.positions[-1]
own = find_mic(site.positions[-1] - here, host.cell)[1]
best = None
for rot, shift in ops:
    copy = (rot @ na + shift) % 1
    to_site = find_mic(copy @ host.cell - site.positions[-1], host.cell)[1]
    dist = find_mic(copy @ host.cell - here, host.cell)[1]
    if to_site > 0.2 and abs(dist - own) > 0.05 and (best is None or dist < best[0]):
        best = (dist, rot, shift)
dist, rot, shift = best
print(f"{args.junto_a} → {args.sitio} calculado {own:.2f} Å; → copia {dist:.2f} Å")

# --- Sitio transformado y reordenado al orden de los átomos del anfitrión --------------------
moved = (site.get_scaled_positions() @ rot.T + shift) % 1
order = cKDTree(moved[:-1] % 1, boxsize=1.0).query(frac)[1]
assert len(set(order)) == len(order), "la operación no empareja los átomos uno a uno"
target = np.vstack([moved[:-1][order], moved[-1:]])
ref = start.get_scaled_positions()
target = ref + ((target - ref + 0.5) % 1 - 0.5)
out = site.copy()
out.set_scaled_positions(target)
write(HERE / args.salida, out)
print("desplazamiento máx. de un C respecto del inicio (Å):",
      np.linalg.norm(out.positions[:-1] - start.positions[:-1], axis=1).max().round(3))

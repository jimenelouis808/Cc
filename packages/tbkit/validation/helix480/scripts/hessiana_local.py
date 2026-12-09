"""Hessiana local de la hélice 480 dopada, incrustada en la hessiana de la pristine.

Para cada dopante se calculan por diferencias finitas solo las filas de los átomos a menos
de RADIO del N (y del H, en la amina); el resto de constantes de fuerza se toma de la
hessiana de la pristine (helix_study), que es la aproximación de tbkit.modes.embedded_hessian.

Las estructuras con vacante (piridínico, N en pentágono) tienen menos átomos que la
pristine. Su referencia es la hessiana de la pristine sin las filas y columnas de los
átomos quitados; antes se comprueba que los demás átomos siguen en el mismo orden (mismo
elemento y a menos de 0.5 Å de su par), como hace Study.check_mapping.

Uso, desde packages/tbkit:
    python out/helix480/dopados/hessiana_local.py run NOMBRE [r/n]   # filas (reanudable)
    python out/helix480/dopados/hessiana_local.py junta NOMBRE        # hessiana.npy y modos
"""
import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read

from tbkit.modes import embedded_hessian, hessian_rows
from tbkit.recipes import helix_study as hs

# --- Ajustes y estructuras ------------------------------------------------------------------
H = Path("out/helix480")
OUT = H / "dopados" / "hessiana"
RADIO = 6.0                    # Å alrededor del N (y del H): átomos con filas propias
# nombre: (geometría relajada, átomos de la pristine que se quitaron)
STRUCTURES = {
    "grafitico_g024": (H / "screen/graphitic_relax/g024_relaxed.extxyz", []),
    "amina_a031_h037": (H / "screen/amine_relax/a031_h037_relaxed.extxyz", []),
    "piridinico_p037_038": (H / "screen/pyridinic_relax/p037_038_relaxed.extxyz", [37, 38]),
    "pentagono_q029_034_030": (H / "screen/pentagon_n_relax/q029_034_030_relaxed.extxyz",
                               [29]),
}


# --- Región: átomos cerca de los heteroátomos ----------------------------------------------
def region(atoms):
    centres = [i for i, s in enumerate(atoms.get_chemical_symbols()) if s != "C"]
    d = atoms.get_all_distances(mic=True)[centres].min(axis=0)
    return sorted(int(i) for i in np.flatnonzero(d <= RADIO))


# --- Referencia: la pristine sin los átomos quitados, comprobando el orden ------------------
def reference(atoms, removed):
    pristine = read(H / "pristine/relaxed.extxyz")
    full = np.load(H / "pristine/hessian.npy")
    keep = [i for i in range(len(pristine)) if i not in removed]
    host = pristine[keep]
    cols = np.concatenate([np.arange(3 * a, 3 * a + 3) for a in keep])
    n = len(host)
    # Comprobación de orden: fuera de la región, mismo elemento y a < 0.5 Å de su par.
    inside = set(region(atoms))
    v = atoms.positions[:n] - host.positions
    frac = (atoms.cell.scaled_positions(v) + 0.5) % 1.0 - 0.5
    frac[:, ~atoms.pbc] = atoms.cell.scaled_positions(v)[:, ~atoms.pbc]
    shift = np.linalg.norm(atoms.cell.cartesian_positions(frac), axis=1)
    bad = [i for i in range(n) if i not in inside and
           (shift[i] > 0.5 or host[i].symbol != atoms[i].symbol)]
    if bad:
        raise ValueError(f"orden distinto al de la pristine fuera de la región: {bad[:10]}")
    return full[np.ix_(cols, cols)], n


# --- Programa -------------------------------------------------------------------------------
def main():
    step, name = sys.argv[1], sys.argv[2]
    path, removed = STRUCTURES[name]
    atoms = read(path)
    folder = OUT / name
    reg = region(atoms)
    ref, n_host = reference(atoms, removed)          # falla antes de calcular si el orden no casa
    part = tuple(int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0/1").split("/"))
    # Filas por diferencias finitas (±DELTA en x, y, z de cada átomo de la región), con el
    # mismo calculador y desplazamiento que la hessiana de la pristine.
    rows = hessian_rows(atoms, hs._calc, folder / "fd", reg, hs.DELTA,
                        part if step == "run" else (0, 1))
    if step == "run" or rows is None:
        print(name, "filas", "completas" if rows is not None else "parciales", flush=True)
        return
    # Juntar: hessiana incrustada (pristine lejos, filas propias en la región).
    hess = embedded_hessian(ref, n_host, len(atoms), reg, rows)
    np.save(folder / "hessiana.npy", hess)
    (folder / "resumen.json").write_text(json.dumps(
        {"region": reg, "n_region": len(reg), "radio_A": RADIO, "delta_A": hs.DELTA,
         "quitados_de_la_pristine": removed}, indent=1))
    print(name, "hessiana incrustada", hess.shape, flush=True)


if __name__ == "__main__":
    main()

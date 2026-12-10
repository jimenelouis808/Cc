"""Reference carbons with pores of 3-6.5 Å: graphite slits and nanotube ropes.

    python -m nanocarbon_lab.examples.ex14_small_pores <folder>

The curved-wall catalogue (``ex13_export_structures``) has no accessible pore
between 3 and 6.5 Å, and that is not an omission a smaller cell fixes: the
smallest Goldberg schwarzites are P GC(1,0), whose 3.4 Å cavities are joined by
0.4 Å necks (blocked) at 2.35 g/cm³, and D GC(1,0) at 2.8 Å; the next members
open at 6.6 Å (C168) and 8.0 Å (P GC(1,1)). A saddle-shaped sp2 wall needs that
much room. So the gap is filled with the two standard models of a carbon pore
of that size, written as 3D-periodic orthorhombic cells in the catalogue's
extended-XYZ format (``ex13_export_structures._write``):

* **Slit pores**: AB graphite with the interlayer spacing opened to
  ``d = H + 3.4`` Å, H the pore width by the usual convention (centre to centre
  minus one carbon diameter). The slit-pore model of activated carbon; real
  slits are held open by pillars, groups or disorder that the model leaves out,
  and the file says so.
* **Nanotube ropes**: infinite single-wall tubes on a triangular lattice at
  graphite's 3.4 Å wall-to-wall gap, two per orthohexagonal cell. The pore is
  the tube interior, ``D - 3.4`` Å; the interstitial channels between three
  tubes are about 2 Å and blocked. Open ends are assumed (the tubes are
  infinite), which is what makes the interior reachable.

Both are exact lattices (no relaxation): bonds 1.42 Å in the slits, the rolled
lattice's own in the tubes. A file that exists is not rebuilt.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from nanocarbon_lab.examples.ex13_export_structures import _write

# --- Constantes: separación grafítica y la serie de poros que se construye ----------
GRAPHITIC_GAP = 3.4          # Å, separación pared-pared (grafito)
SLIT_WIDTHS = (3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5)   # Å, ancho de poro H
#: Tubos del haz: el interior libre D - 3.4 recorre 3.4-7.5 Å.
ROPE_TUBES = ((5, 5), (9, 0), (10, 0), (6, 6), (11, 0), (12, 0), (7, 7), (8, 8))


# --- Rendija: grafito AB con el espaciado entre capas abierto -----------------------
def slit_pore(width: float, nx: int = 4, ny: int = 2):
    """Positions, cell and info of an AB slit of pore width ``width`` (Å)."""
    from nanocarbon_lab.builders.graphene import build_graphene_supercell

    # Capa A: grafeno ortogonal (a x a√3), repetido para una celda lateral de ~9 Å.
    layer = build_graphene_supercell(nx, ny, vacuum=0.0)
    cell_xy = np.diag(np.asarray(layer.cell))[:2]
    a_pos = layer.get_positions()
    a_pos[:, 2] = 0.0
    # Capa B: la misma desplazada un enlace a lo largo de y (apilamiento Bernal).
    spacing = width + GRAPHITIC_GAP
    b_pos = a_pos + np.array([0.0, 1.42, spacing])
    b_pos[:, :2] %= cell_xy
    positions = np.vstack([a_pos, b_pos])
    cell = np.array([cell_xy[0], cell_xy[1], 2.0 * spacing])
    info = {"builder": "slit", "pore_width": width, "interlayer": spacing,
            "census": f"6:{len(positions) // 2}", "verdict": "exact lattice",
            "placed": -1.0, "bond_min": 1.42, "bond_max": 1.42,
            "label": f"Rendija de grafito, poro {width:.1f} Å (modelo de referencia, "
                     "sin pilares)"}
    return positions, cell, info


# --- Haz de nanotubos: dos tubos infinitos por celda ortohexagonal -------------------
def nanotube_rope(n: int, m: int):
    """Positions, cell and info of a rope of ``(n, m)`` tubes at the vdW gap."""
    from nanocarbon_lab.builders.cnt import build_cnt

    # Un tubo periódico en z, centrado en el origen del plano xy.
    tube = build_cnt(n, m, length=10.0)  # varios periodos: celda de ~10 Å en z
    period = float(tube.cell.lengths()[2])
    radius = float(tube.info["radius"])
    pos = tube.get_positions()
    pos[:, :2] -= pos[:, :2].mean(axis=0)
    # Red triangular a = D + 3.4 en celda ortohexagonal (a, a√3): tubos en (0,0)
    # y (a/2, a√3/2).
    a = 2.0 * radius + GRAPHITIC_GAP
    cell = np.array([a, a * np.sqrt(3.0), period])
    second = pos + np.array([a / 2.0, a * np.sqrt(3.0) / 2.0, 0.0])
    positions = np.vstack([pos, second]) % cell
    rings = tube.info.get("ring_counts", {6: len(pos) // 2})
    bonds = tube.info.get("bonds")
    lengths = []
    if bonds is not None and len(bonds):
        b = np.asarray(bonds)[:, :2].astype(int)
        d = tube.get_positions()[b[:, 1]] - tube.get_positions()[b[:, 0]]
        d[:, 2] -= period * np.round(d[:, 2] / period)
        lengths = np.linalg.norm(d, axis=1)
    info = {"builder": "rope", "n": n, "m": m, "tube_diameter": 2.0 * radius,
            "interior": 2.0 * radius - GRAPHITIC_GAP,
            "census": " ".join(f"{k}:{2 * v}" for k, v in sorted(rings.items())),
            "verdict": "exact lattice", "placed": -1.0,
            "bond_min": float(np.min(lengths)) if len(lengths) else 1.42,
            "bond_max": float(np.max(lengths)) if len(lengths) else 1.42,
            "label": f"Haz de nanotubos ({n},{m}), interior "
                     f"{2.0 * radius - GRAPHITIC_GAP:.1f} Å (tubos abiertos)"}
    return positions, cell, info


# --- Escritura: un archivo por estructura, saltando los que ya existen ---------------
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    out = args.folder
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(f"slit-graphite_H{w:.1f}", slit_pore, (w,)) for w in SLIT_WIDTHS]
    jobs += [(f"rope-cnt_{n}-{m}", nanotube_rope, (n, m)) for n, m in ROPE_TUBES]
    for stem, make, params in jobs:
        path = out / f"{stem}.xyz"
        if path.exists():
            print(f"{path.name}: exists", flush=True)
            continue
        positions, cell, info = make(*params)
        _write(path, positions, cell, (True, True, True), info)
        print(f"{path.name}: {len(positions)} atoms, cell {np.round(cell, 2)}",
              flush=True)


if __name__ == "__main__":
    main()

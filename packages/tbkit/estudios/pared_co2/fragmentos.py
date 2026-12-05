"""Cut H-terminated fragments round each wall modification and charge them with tbkit.

    python fragmentos.py [--radio 5.5] [--todas]

For each wall and chemistry, the lowest-energy site of ``cargas.json`` (``relajar.py cargas``)
or, with ``--todas``, every candidate. The fragment is every framework atom within ``--radio``
of the modification (its non-carbon atoms, or for a carboxyl its whole group), taken as one
connected piece across the periodic boundaries; carbons left with fewer than two framework
neighbours are dropped until none is left, and each broken bond is capped with H at 1.09 A
along the old bond. The pristine walls get a fragment too, round the same anchor, as the
reference for what the bare curved carbon does by itself.

The same fragment goes to DFT (``dft_cargas.py``, PySCF, run in its own environment), so the
two sets of charges are compared on identical atoms. Writes ``fragmentos/<name>.extxyz`` with
tbkit's self-consistent Mulliken charges as ``initial_charges`` and the number of unpaired
electrons a closed-shell calculation would leave in ``info``.
"""
from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read, write
from ase.neighborlist import neighbor_list

from tbkit.calculator import TBCalculator
from tbkit.params import load_parameters

# --- Rutas, elementos que forman la pared y electrones de valencia de cada elemento -------
HERE = Path(__file__).resolve().parent
RELAXED = HERE / "relajadas"
OUT = HERE / "fragmentos"
FRAMEWORK = {"C", "N", "B"}
VALENCE = {"H": 1, "B": 3, "C": 4, "N": 5, "O": 6}


def unwrap_piece(atoms: Atoms, keep: set[int], seed: int) -> dict[int, np.ndarray]:
    """Cartesian positions of the ``keep`` atoms as one piece, by walking bonds from
    ``seed`` and carrying the lattice offsets."""
    i, j, d = neighbor_list("ijD", atoms, 1.8)
    nbr: dict[int, list] = {}
    for a, b, v in zip(i, j, d):
        nbr.setdefault(a, []).append((b, v))
    pos = {seed: atoms.positions[seed].copy()}
    queue = deque([seed])
    while queue:
        a = queue.popleft()
        for b, v in nbr.get(a, []):
            if b in keep and b not in pos:
                pos[b] = pos[a] + v
                queue.append(b)
    return pos, nbr


# --- Recorte de un fragmento alrededor de la modificación ---------------------------------
def fragment(atoms: Atoms, centre_atoms: list[int], radius: float) -> Atoms:
    # Átomos a menos de «radius» de la modificación, unidos en una sola pieza (sin cortar
    # por los bordes periódicos de la celda).
    symbols = atoms.get_chemical_symbols()
    dist = atoms.get_all_distances(mic=True)
    within = set(np.flatnonzero(dist[centre_atoms].min(axis=0) <= radius).tolist())
    seed = centre_atoms[0]
    pos, nbr = unwrap_piece(atoms, within, seed)
    keep = set(pos)
    # Framework atoms need two framework neighbours inside; groups hang on their anchor.
    # A carbon bonded to O or H belongs to a group (the carboxyl C), not to the wall: it
    # hangs on its anchor and must not be pruned for having one framework neighbour.
    grouped = {a for a in keep if symbols[a] == "C"
               and any(symbols[b] in ("O", "H") for b, _ in nbr.get(a, []))
               and sum(1 for b, _ in nbr.get(a, []) if symbols[b] in FRAMEWORK) < 2}
    # Poda: se quitan, una y otra vez, los átomos de pared que quedan con menos de dos
    # vecinos de pared dentro, y los átomos sueltos que ya no tocan a nadie.
    changed = True
    while changed:
        changed = False
        for a in list(keep):
            if a in grouped:
                continue
            if symbols[a] in FRAMEWORK:
                inside = sum(1 for b, _ in nbr[a] if b in keep and symbols[b] in FRAMEWORK)
                if inside < 2:
                    keep.discard(a)
                    changed = True
            elif not any(b in keep for b, _ in nbr.get(a, [])):
                keep.discard(a)
                changed = True
    # Cada enlace cortado se cierra con un H a 1.09 Å en la dirección del enlace viejo.
    pos, nbr = unwrap_piece(atoms, keep, seed)
    order = sorted(pos)
    out_sym = [symbols[a] for a in order]
    out_pos = [pos[a] for a in order]
    for a in order:
        if symbols[a] not in FRAMEWORK:
            continue
        for b, v in nbr[a]:
            if b not in pos and symbols[b] in FRAMEWORK:
                out_sym.append("H")
                out_pos.append(pos[a] + 1.09 * v / np.linalg.norm(v))
    # Fragmento centrado en una caja con 8 Å de vacío; guarda qué átomo era cada uno.
    frag = Atoms(out_sym, positions=np.array(out_pos))
    frag.center(vacuum=8.0)
    frag.info["origen"] = [int(a) for a in order]
    centre = set(centre_atoms)
    frag.info["modificacion"] = [k for k, a in enumerate(order) if a in centre]
    return frag


def modification(atoms: Atoms, anchor: int) -> list[int]:
    """Atoms that define the modification: the non-carbons, plus the anchor."""
    marks = [i for i, s in enumerate(atoms.get_chemical_symbols()) if s != "C"]
    return marks or [anchor]


# --- Programa principal ----------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--radio", type=float, default=5.5)
    parser.add_argument("--todas", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    # Qué estructuras: el mejor sitio de cada (pared, química) según cargas.json, o todos.
    rows = json.loads((HERE / "cargas.json").read_text())
    chosen = {}
    for r in rows:
        if r["quimica"] is None:
            continue
        key = (r["marco"], r["quimica"])
        if args.todas:
            chosen[r["nombre"]] = r
        elif key not in chosen or r["relativa_eV"] < chosen[key]["relativa_eV"]:
            chosen[key] = r
    model = load_parameters("xu_chnob")
    jobs = list(chosen.values())
    # The bare walls, round the anchor of each wall's lowest OH site.
    for frame in sorted({r["marco"] for r in jobs}):
        ref = next(r for r in jobs if r["marco"] == frame)
        anchor = read(RELAXED / f"{ref['nombre']}.extxyz").info["ancla"]
        jobs.append({"nombre": f"{frame}_limpia", "marco": frame, "quimica": "limpia",
                     "ancla": anchor})
    # Para cada una: recorta el fragmento, calcula sus cargas SCC con tbkit (finito, sin
    # periodicidad) y lo guarda con las cargas y cuántos electrones desapareados tiene.
    for r in jobs:
        atoms = read(RELAXED / f"{r['nombre']}.extxyz")
        atoms.pbc = True
        anchor = int(r.get("ancla", atoms.info.get("ancla", 0)))
        frag = fragment(atoms, modification(atoms, anchor), args.radio)
        frag.pbc = False
        frag.calc = TBCalculator(model)
        q = np.asarray(frag.get_charges())
        frag.calc = None
        frag.set_initial_charges(q)
        electrons = sum(VALENCE[s] for s in frag.get_chemical_symbols())
        frag.info.update({"nombre": r["nombre"], "marco": r["marco"], "quimica": r["quimica"],
                          "radio_A": args.radio, "desapareados": electrons % 2,
                          "cargas": "Mulliken SCC, tbkit xu_chnob, fragmento finito"})
        write(OUT / f"{r['nombre']}.extxyz", frag)
        print(f"{r['nombre']:34s} {len(frag):4d} átomos, {electrons % 2} desapareado(s), "
              f"Q tbkit {q.sum():+.3f}", flush=True)


if __name__ == "__main__":
    main()

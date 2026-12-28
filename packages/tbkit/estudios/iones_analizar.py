"""Binding of Na, K and Ca in curved carbons from the dft_iones results.

    uv run python estudios/iones_analizar.py estudios/dft_iones

Reads every finished folder written by ``iones_escribir.py`` and prints, per host and metal:

* E_b = E(host+M) - E(host) - E(M atom): the adsorption energy of the literature;
* E_ins = E(host+M) - E(host) - E(M metal, per atom): below zero the metal goes into the
  host rather than plating out as metal (the battery criterion);
* the shortest M-C distance after relaxation, and whether the relaxation converged.

Missing or unfinished folders are listed and skipped, so it can be run while the laptop is
still working. The table goes to ``tabla_iones.md`` beside the folders.
"""
import sys
from pathlib import Path

import numpy as np
from ase.io import read

from tbkit.dft_exchange import read_result

# --- Carpeta de resultados y lectura de una energía final ----------------------------------
ROOT = Path(sys.argv[1])
METALS = ("Na", "K", "Ca")


def final(name: str):
    """(energy eV, final Atoms, converged) of a finished folder, or None."""
    folder = ROOT / name
    if not (folder / "resultado.json").exists():
        return None
    result = read_result(folder)
    if not result.get("terminado"):
        return None
    task = next(iter(result["tareas"].values()))
    # La relajación deja su geometría final; un punto simple usa la de entrada.
    atoms = read(folder / task.get("estructura", "estructura.extxyz"))
    return float(task["energia"]), atoms, task.get("convergida", True)


def shortest_mc(atoms) -> float:
    """Shortest distance from the metal (last atom) to a carbon, minimum image."""
    cell = np.diag(np.asarray(atoms.cell))
    vectors = atoms.positions[:-1] - atoms.positions[-1]
    periodic = np.asarray(atoms.pbc) & (cell > 0)
    vectors[:, periodic] -= cell[periodic] * np.round(vectors[:, periodic] / cell[periodic])
    return float(np.linalg.norm(vectors, axis=1).min())


# --- Referencias: átomo libre y metal en volumen (energía por átomo) -----------------------
atom_ref, metal_ref, missing = {}, {}, []
for symbol in METALS:
    for kind, store in (("atomo", atom_ref), ("metal", metal_ref)):
        got = final(f"ref_{symbol}_{kind}")
        if got is None:
            missing.append(f"ref_{symbol}_{kind}")
        else:
            # Energía por átomo: el metal en volumen tiene 2 (bcc) o 4 (fcc) en la celda.
            store[symbol] = got[0] / len(got[1])

# --- Tabla: un renglón por anfitrión, metal y sitio ----------------------------------------
rows = []
hosts = sorted({p.name.split("_")[0] + "_" + p.name.split("_")[1]
                for p in ROOT.iterdir() if (p / "solicitud.json").exists()
                and not p.name.startswith("ref_")})
for host in hosts:
    host_result = final(host)
    if host_result is None:
        missing.append(host)
        continue
    for folder in sorted(ROOT.glob(f"{host}_*")):
        symbol = folder.name[len(host) + 1:].split("_")[0]
        got = final(folder.name)
        if got is None:
            missing.append(folder.name)
            continue
        energy, atoms, converged = got
        e_bind = energy - host_result[0] - atom_ref.get(symbol, np.nan)
        e_ins = energy - host_result[0] - metal_ref.get(symbol, np.nan)
        rows.append((folder.name, symbol, e_bind, e_ins, shortest_mc(atoms), converged))

lines = ["# Na, K y Ca en carbones curvos (PBE-D3(BJ), LCAO dzp)", "",
         "E_b frente al átomo libre; E_ins frente al metal en volumen (< 0: se inserta en vez "
         "de depositarse como metal).", "",
         "| carpeta | M | E_b (eV) | E_ins (eV) | M–C mín (Å) | relajación |",
         "|---|---|---|---|---|---|"]
for name, symbol, e_bind, e_ins, dmin, converged in rows:
    lines.append(f"| {name} | {symbol} | {e_bind:.2f} | {e_ins:.2f} | {dmin:.2f} | "
                 f"{'convergida' if converged else 'NO convergida'} |")
if missing:
    lines += ["", "Sin terminar: " + ", ".join(sorted(set(missing)))]
(ROOT / "tabla_iones.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))

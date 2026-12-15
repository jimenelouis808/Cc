"""Phase 1 of step 4: tbkit + 3ob (DFTB2) against the GPAW results, folder by folder.

    uv run python estudios/iones_tb/comparar.py

Reads ``iones_tb/resultados/<name>.json`` (tb_iones.py) and ``dft_iones/<name>/resultado.json``
(run_dft.py) and writes ``comparacion.md`` beside this file: E_ins (against the bulk metal per
atom), E_b (against the free atom), the shortest M-C distance, and the TB - DFT error of each.

E_ins is the number judged (acceptance: |error| < 0.2-0.3 eV and the same order of sites and
metals). E_b is shown but not judged: tbkit runs the free atom without spin and GPAW with it, so
their atomic references differ by the atom's spin energy, which is not a property of the host.
Only folders finished in both methods are compared; the rest are listed.

The host reference is the lowest finished energy among ``<host>`` and ``<host>_dist`` in each
method: in DFT the symmetric P GC(1,0) stopped 2.6 eV above the framework that Na distorts
(``../anfitrion_distorsionado.py``), and an insertion energy against a host that is not at its
minimum carries that difference. In TB the same holds for the metal: the lower of the start
from ``estructura.extxyz`` and the start from GPAW's relaxed geometry (``<folder>_desde_dft``,
``tb_iones.py NAME@dft``), since the TB relaxation from the symmetric frame can stay there;
and in both methods ``<folder>_dist`` when it exists, the metal on the distorted framework
(``../ion_en_armazon.py``: DFT K stayed on the symmetric one).
"""
import json
from pathlib import Path

import numpy as np
from ase.io import read

from tbkit.dft_exchange import read_result

# --- Rutas de los dos lados ----------------------------------------------------------------
HERE = Path(__file__).resolve().parent
DFT = HERE.parent / "dft_iones"
TB = HERE / "resultados"
METALS = ("Na", "K", "Ca")


# --- Lectura: energía, átomos finales y distancia M-C de cada método -----------------------
def shortest_mc(atoms) -> float:
    """Shortest metal (last atom) to carbon distance, minimum image."""
    if len(atoms) < 2:
        return np.nan
    return float(atoms.get_distances(len(atoms) - 1, range(len(atoms) - 1), mic=True).min())


def dft(name: str):
    """(energy, atoms) of a finished GPAW folder, or None."""
    folder = DFT / name
    if not (folder / "resultado.json").exists():
        return None
    result = read_result(folder)
    if not result.get("terminado"):
        return None
    task = next(iter(result["tareas"].values()))
    return float(task["energia"]), read(folder / task.get("estructura", "estructura.extxyz"))


def tb(name: str):
    """(energy, atoms) of a finished tbkit row, or None."""
    path = TB / f"{name}.json"
    if not path.exists():
        return None
    row = json.loads(path.read_text())
    return float(row["energia_eV"]), read(TB / f"{name}.extxyz")


# --- Referencias por átomo (átomo libre y metal) en cada método ----------------------------
refs = {}
for method, reader in (("dft", dft), ("tb", tb)):
    for symbol in METALS:
        for kind in ("atomo", "metal"):
            got = reader(f"ref_{symbol}_{kind}")
            if got is not None:
                refs[method, symbol, kind] = got[0] / len(got[1])

# --- Lo de menor energía entre varios arranques (anfitrión: <host> y <host>_dist) ---------
def lowest(reader, *names):
    """(energy, atoms, name) of the lowest finished of ``names``, or None."""
    found = [(got[0], name, got[1]) for name in names if (got := reader(name))]
    if not found:
        return None
    energy, name, atoms = min(found, key=lambda f: f[0])
    return energy, atoms, name


host_used = {}

# --- Un renglón por carpeta con metal terminada en los dos métodos -------------------------
rows, missing = [], []
for folder in sorted(p for p in DFT.iterdir() if p.is_dir() and not p.name.startswith("ref_")):
    parts = folder.name.split("_")
    symbol = next((p for p in parts if p in METALS), None)
    # Las carpetas «_dist» con metal son otro arranque de su carpeta, no un renglón propio.
    if symbol is None or folder.name.endswith("_dist"):
        continue
    host = folder.name.split(f"_{symbol}")[0]
    values = {}
    for method, reader in (("dft", dft), ("tb", tb)):
        # El metal: el menor entre el arranque propio, el armazón distorsionado («_dist»,
        # ../ion_en_armazon.py) y, solo en TB, el que parte de la geometría de GPAW.
        both = (lowest(reader, folder.name, f"{folder.name}_dist", f"{folder.name}_desde_dft"),
                lowest(reader, host, f"{host}_dist"))
        if None in both:
            break
        (e, atoms, _), (e_host, _, host_name) = both
        host_used[method, host] = host_name
        values[method] = (e - e_host - refs.get((method, symbol, "metal"), np.nan),
                          e - e_host - refs.get((method, symbol, "atomo"), np.nan),
                          shortest_mc(atoms))
    if len(values) < 2:
        missing.append(folder.name)
        continue
    rows.append((folder.name, symbol, values["dft"], values["tb"]))

# --- Cohesión del metal en cada método: parte de lo que E_ins arrastra ---------------------
cohesion = []
for symbol in METALS:
    got = [refs.get((m, symbol, "atomo"), np.nan) - refs.get((m, symbol, "metal"), np.nan)
           for m in ("dft", "tb")]
    cohesion.append(f"| {symbol} | {got[0]:.2f} | {got[1]:.2f} |")

# --- Tabla en Markdown -----------------------------------------------------------------------
lines = ["# tbkit + 3ob (DFTB2) frente a GPAW (PBE-D3(BJ), LCAO dzp)", "",
         "E_ins frente al metal en volumen (por átomo), E_b frente al átomo libre. Error = TB − DFT.",
         "Criterio de la fase 1: |error de E_ins| < 0.2-0.3 eV y el mismo orden.", "",
         "| carpeta | M | E_ins DFT | E_ins TB | error | E_b DFT | E_b TB | M–C DFT (Å) | M–C TB (Å) |",
         "|---|---|---|---|---|---|---|---|---|"]
for name, symbol, (ins_d, b_d, mc_d), (ins_t, b_t, mc_t) in rows:
    lines.append(f"| {name} | {symbol} | {ins_d:+.2f} | {ins_t:+.2f} | {ins_t - ins_d:+.2f} | "
                 f"{b_d:+.2f} | {b_t:+.2f} | {mc_d:.2f} | {mc_t:.2f} |")
lines += ["", "Cohesión del metal (eV/átomo; E_b no se juzga: el átomo libre de TB va sin espín):",
          "", "| M | DFT | TB |", "|---|---|---|", *cohesion]
if host_used:
    used = sorted({(h, m, n) for (m, h), n in host_used.items()})
    lines += ["", "Anfitrión de referencia (el de menor energía): "
              + ", ".join(f"{h} {m.upper()} → {n}" for h, m, n in used)]
if missing:
    lines += ["", "Sin terminar en algún método: " + ", ".join(missing)]
text = "\n".join(lines) + "\n"
(HERE / "comparacion.md").write_text(text, encoding="utf-8")
print(text)

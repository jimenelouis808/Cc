"""Perfil de voltaje del Na (o del K o el Ca) en diamond GC(1,0) a partir de las cargas de ``dft_iones/carga``.

    uv run python estudios/iones_carga_analizar.py estudios/dft_iones        # Na, carga/
    uv run python estudios/iones_carga_analizar.py estudios/dft_iones K      # K, carga_K/
    uv run python estudios/iones_carga_analizar.py estudios/dft_iones Ca     # Ca, carga_Ca/

El texto de abajo habla del Na; con K vale igual (``ref_K_metal``, ``Dtb_GC10_K_s1``). El Ca da
dos electrones: V se divide entre 2·(n2 − n1) y Q vale 19.9·n mAh/g; su n = 1 es el mínimo
verdadero ``Dtb_GC10_Ca_s1d``.

Para cada carpeta terminada de ``carga/`` (``iones_carga.py``) y para el Na solo en s1
(``Dtb_GC10_Na_s1``, n = 1) da la energía de inserción media por Na,
E_ins(n) = [E(n) − E(anfitrión) − n·μ_Na] / n, con μ_Na la energía por átomo del Na bcc.

El voltaje frente a Na/Na⁺ entre dos cargas consecutivas (la configuración más baja de cada n)
es V = −[E(n2) − E(n1) − (n2 − n1)·μ_Na] / [(n2 − n1)·e]; positivo quiere decir que el Na
entra en el carbono antes que depositarse como metal. La capacidad sale de los 224 C de la
celda: Q = n·F / (3.6 · 224 · 12.011 g/mol) ≈ 9.96·n mAh/g.

Escribe ``carga/voltaje.md`` y ``carga/voltaje.png``. Las carpetas sin terminar se listan y se
saltan, así que se puede correr mientras el resto calcula.
"""
import itertools
import sys
from pathlib import Path

import matplotlib
from ase.geometry import get_distances
from ase.io import read

from tbkit.dft_exchange import read_result

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# --- Rutas y constantes: carpetas DFT, Faraday y masa de carbono de la celda ---------------
ROOT = Path(sys.argv[1])
ION = sys.argv[2] if len(sys.argv) > 2 else "Na"
CARGA = ROOT / ("carga" if ION == "Na" else f"carga_{ION}")
FARADAY = 96485.33212             # C/mol
MASS_C = 224 * 12.011             # g/mol de la celda de carbono
Z = {"Ca": 2}.get(ION, 1)         # electrones por ion
LATTICE = {"Ca": "fcc"}.get(ION, "bcc")   # red del metal de referencia
CATION = f"{ION}²⁺" if Z == 2 else f"{ION}⁺"
SINGLE = ROOT / (f"Dtb_GC10_{ION}_s1d" if ION == "Ca" else f"Dtb_GC10_{ION}_s1")


def final(folder: Path):
    """(energía eV, Atoms final) de una carpeta terminada, o None."""
    if not (folder / "resultado.json").exists():
        return None
    result = read_result(folder)
    if not result.get("terminado"):
        return None
    task = next(iter(result["tareas"].values()))
    atoms = read(folder / task.get("estructura", "estructura.extxyz"))
    return float(task["energia"]), atoms


def capacity(n: int) -> float:
    return Z * n * FARADAY / (3.6 * MASS_C)


# --- Referencias: anfitrión relajado y Na bcc (energía por átomo) ---------------------------
host = final(ROOT / "Dtb_GC10")
metal = final(ROOT / f"ref_{ION}_metal")
mu = metal[0] / len(metal[1])

# --- Una fila por carpeta: carga, energía media de inserción y distancia Na–Na mínima -------
rows, missing = [], []
folders = [SINGLE] + sorted(p for p in CARGA.iterdir() if p.is_dir())
for folder in folders:
    got = final(folder)
    if got is None:
        missing.append(folder.name)
        continue
    energy, atoms = got
    na = [i for i, s in enumerate(atoms.get_chemical_symbols()) if s == ION]
    n = len(na)
    dists = get_distances(atoms.positions[na], cell=atoms.cell, pbc=True)[1]
    nearest = min((dists[i, j] for i, j in itertools.combinations(range(n), 2)),
                  default=float("nan"))
    rows.append({"carpeta": folder.name, "n": n, "E": energy,
                 "E_ins": (energy - host[0] - n * mu) / n, "NaNa": nearest})

# --- Perfil: la configuración más baja de cada n, y el voltaje entre cargas consecutivas ----
best = {}
for row in rows:
    if row["n"] not in best or row["E"] < best[row["n"]]["E"]:
        best[row["n"]] = row
steps = []
previous = (0, host[0])
for n in sorted(best):
    e = best[n]["E"]
    volts = -(e - previous[1] - (n - previous[0]) * mu) / (Z * (n - previous[0]))
    steps.append((previous[0], n, volts))
    previous = (n, e)

# --- Tabla en Markdown ------------------------------------------------------------------------
lines = [f"# Carga creciente de {ION} en diamond GC(1,0) (224 C, PBE-D3(BJ), LCAO dzp, Γ)", "",
         f"E_ins media por {ION} frente al {ION} {LATTICE}; V entre cargas consecutivas (configuración más "
         f"baja de cada n) frente a {ION}/{CATION}. Sin corrección k.", "",
         f"| carpeta | n {ION} | Q (mAh/g) | E_ins media (eV/{ION}) | {ION}–{ION} mín (Å) |",
         "|---|---|---|---|---|"]
for row in sorted(rows, key=lambda r: (r["n"], r["E"])):
    lines.append(f"| {row['carpeta']} | {row['n']} | {capacity(row['n']):.0f} | "
                 f"{row['E_ins']:.3f} | {row['NaNa']:.2f} |")
lines += ["", f"| tramo | Q (mAh/g) | V (V frente a {ION}/{CATION}) |", "|---|---|---|"]
for n1, n2, volts in steps:
    lines.append(f"| {n1} → {n2} {ION} | {capacity(n1):.0f}–{capacity(n2):.0f} | {volts:.2f} |")
if missing:
    lines += ["", "Sin terminar: " + ", ".join(missing)]
(CARGA / "voltaje.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))

# --- Figura: voltaje en escalones frente a la capacidad --------------------------------------
if steps:
    fig, ax = plt.subplots(figsize=(6, 4))
    for n1, n2, volts in steps:
        ax.plot([capacity(n1), capacity(n2)], [volts, volts], color="#2a6fbb", lw=2)
    for (_, n2, v1), (_, _, v2) in zip(steps, steps[1:]):
        ax.plot([capacity(n2)] * 2, [v1, v2], color="#2a6fbb", lw=2)
    ax.axhline(0, color="0.5", lw=0.8, ls="--")
    ax.set_xlabel("capacidad (mAh/g de carbono)")
    ax.set_ylabel(f"V frente a {ION}/{CATION} (V)")
    ax.set_title(f"{ION} en diamond GC(1,0): perfil de voltaje DFT (Γ)")
    fig.tight_layout()
    fig.savefig(CARGA / "voltaje.png", dpi=150)

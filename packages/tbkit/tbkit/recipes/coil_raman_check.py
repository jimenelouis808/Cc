"""Raman of the 204-atom coil: GPAW finite-field check of tbkit's mode activities.

Run from packages/tbkit, after ``doped_raman raman NAME`` has every tensor cached::

    python -m tbkit.recipes.coil_raman_check choose [NAME]       # validation/coil204_raman_check_modes.json
    python -m tbkit.recipes.coil_raman_check gpaw-inputs DIR      # displaced cells + scripts

What is compared, and what is not. tbkit's coil is gapless and its Raman is resonant
(``doped_raman``: ħω_L 1.96/2.33/2.54 eV, η 0.1 eV); GPAW PBE gives the same geometry a
0.22 eV gap. No affordable DFT gives the resonant tensor of 204 atoms, so the check is
static: α in the plane across the coil (x, y: the vacuum directions, where a constant field
is allowed) from the dipole under a field, at x₀ ± s·L for each chosen mode (L = e/√m, so
s is the normal coordinate Q and dα/dQ has tbkit's units, Å²/amu^½). The axial zz needs a
Berry phase and is left out on both sides. What it validates: which modes are Raman active
and their relative in-plane strength; not the resonance profile, not absolute intensities.

Modes: the strongest of tbkit's spectrum at each laser (``STRONG`` of them, the union over
lasers), the strongest in the D-like 1150-1400 cm⁻¹ region, and ``WEAK`` controls inside 1200-1700 cm⁻¹ that tbkit calls weak at every laser:
a check that only looked at strong modes could not fail.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from ..settings import Param, add_arguments, apply

OUT = Path("validation/coil204_raman_check_modes.json")
WORK = Path("out/coil_raman_check")
STRONG = 4
WEAK = 2
WEAK_WINDOW = (1200.0, 1700.0)
D_WINDOW = (1150.0, 1400.0)  # the D-like region: its strongest mode is always checked
MAX_DISPLACEMENT = 0.01   # Å, largest atomic displacement of x₀ + s·L
FIELD = 0.005             # V/Å: the PBE gap is 0.22 eV, 0.005 V/Å drops ~0.1 V across the coil

PARAMS = [Param("STRONG", "modos más intensos de tbkit a validar (unión sobre láseres)", "", "",
                "selección"),
          Param("WEAK", "modos débiles de control en 1200-1700 cm⁻¹", "", "", "selección"),
          Param("MAX_DISPLACEMENT", "desplazamiento atómico máximo a lo largo del modo", "Å", "",
                "diferencias finitas"),
          Param("FIELD", "campo eléctrico de GPAW", "V/Å", "", "diferencias finitas")]


# --- Actividades Raman de tbkit a lo largo de los modos de la coil ---------------------
def tb_raman(name: str):
    from . import doped_raman

    vib = doped_raman.vibrations(name)
    result = doped_raman.raman(name)   # every tensor from its cache
    chosen = np.flatnonzero(vib.frequencies > doped_raman.MIN_CM1)
    return vib, result, chosen


# Elige los modos a comprobar.
def choose(name: str = "pristine") -> dict:
    vib, r, chosen = tb_raman(name)
    acts = r.activities                      # (lasers, modes)
    rel = acts / acts.max(axis=1, keepdims=True)
    strong: list[int] = []
    for depth in range(len(chosen)):
        for i in range(len(r.lasers)):
            j = int(np.argsort(-acts[i])[depth])
            if j not in strong and len(strong) < STRONG:
                strong.append(j)
        if len(strong) >= STRONG:
            break
    d_band = np.flatnonzero((r.frequencies >= D_WINDOW[0]) & (r.frequencies <= D_WINDOW[1]))
    d_best = int(d_band[np.argmax(rel[:, d_band].max(axis=0))]) if len(d_band) else None
    if d_best is not None and d_best not in strong:
        strong.append(d_best)
    window = (r.frequencies >= WEAK_WINDOW[0]) & (r.frequencies <= WEAK_WINDOW[1])
    candidates = [int(j) for j in np.argsort(rel.max(axis=0)) if window[j] and j not in strong]
    weak = candidates[:WEAK]
    modes = []
    for j, kind in [(j, "intenso") for j in strong] + [(j, "débil (control)") for j in weak]:
        k = int(chosen[j])
        L = vib.modes[k]
        step = MAX_DISPLACEMENT / float(np.linalg.norm(L, axis=1).max())
        t = r.tensors[:, j]
        modes.append({"mode": k, "frequency_cm1": float(vib.frequencies[k]), "kind": kind,
                      "step_Q": step,
                      "tb_activity_relative": [float(x) for x in rel[:, j]],
                      "tb_inplane_dalpha_dQ": {
                          f"{laser:g}": {c: [float(t[i][a, b].real), float(t[i][a, b].imag)]
                                         for c, (a, b) in (("xx", (0, 0)), ("yy", (1, 1)),
                                                           ("xy", (0, 1)))}
                          for i, laser in enumerate(r.lasers)}})
    out = {"what": "modos de la coil elegidos para comprobar con GPAW (α estático en el "
                   "plano, campo finito) la actividad Raman de tbkit",
           "structure": name, "lasers_eV": [float(x) for x in r.lasers],
           "units": "dα/dQ en Å²/amu^½ (Q = s, desplazamiento x₀ + s·L, L = e/√m)",
           "settings": {"strong": STRONG, "d_window_cm1": list(D_WINDOW), "weak": WEAK, "weak_window_cm1": list(WEAK_WINDOW),
                        "max_displacement_A": MAX_DISPLACEMENT, "field_V_per_A": FIELD},
           "modes": modes}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


GPAW_SCRIPT = '''"""Static in-plane α of the coil at displaced geometries (written by
tbkit.recipes.coil_raman_check).

    python gpaw_alpha.py run NAME      # NAME.extxyz: dipole at E = 0, E x, E y (resumable)
    python gpaw_alpha.py run all       # every NAME.extxyz here

LCAO dzp, PBE, h 0.2 Å, k (1,1,4) like tbkit's mesh, Fermi-Dirac 0.01 eV (PBE gap 0.22 eV).
The cell stays periodic along z only (neutral: GPAW allows mixed boundaries), so a constant
field across the vacuum (x, y) is well defined and the dipole along x, y is meaningful.
Checked on benzene: in-plane α 10.2 Å³ (dzp; PBE complete basis ~12).
"""
import json
import sys
from pathlib import Path

from ase.io import read
from gpaw import GPAW, FermiDirac
from gpaw.external import ConstantElectricField

HERE = Path(__file__).resolve().parent
FIELD = {field}
SETTINGS = dict(mode="lcao", basis="dzp", xc="PBE", h=0.2, kpts=(1, 1, 4),
                occupations=FermiDirac(0.01),
                convergence={{"density": 1e-7, "eigenstates": 1e-10}})
DIRECTIONS = {{"0": None, "x": [1, 0, 0], "y": [0, 1, 0]}}


def run(name):
    out = HERE / f"{{name}}.json"
    data = json.loads(out.read_text()) if out.exists() else {{}}
    for tag, direction in DIRECTIONS.items():
        if tag in data:
            continue
        atoms = read(HERE / f"{{name}}.extxyz")
        extra = {{}} if direction is None else {{"external": ConstantElectricField(FIELD, direction)}}
        atoms.calc = GPAW(txt=str(HERE / f"{{name}}_{{tag}}.txt"), **SETTINGS, **extra)
        atoms.get_potential_energy()
        data[tag] = [float(x) for x in atoms.calc.get_dipole_moment()]
        out.write_text(json.dumps(data))
        print(name, tag, data[tag], flush=True)


if __name__ == "__main__":
    names = [sys.argv[2]] if sys.argv[2] != "all" else sorted(
        p.stem for p in HERE.glob("mode_*.extxyz"))
    for n in names:
        run(n)
'''

COMPARE_SCRIPT = '''"""GPAW static in-plane dα/dQ against tbkit's resonant tensors (written by
tbkit.recipes.coil_raman_check).

    python compare.py        # after run.sh; modes still running are skipped

α_ij = (μ_i(E_j) − μ_i(0)) / E · 14.3996 (Å³, μ in e·Å, E in V/Å); xy is the mean of
μ_x(E_y) and μ_y(E_x). dα/dQ = (α(+s) − α(−s)) / 2s. In-plane activity, both sides:
A = |xx|² + |yy|² + 2|xy|², normalised to the strongest mode checked. GPAW's is static,
tbkit's resonant (one column per laser): compare which modes are active and their order,
not values. Writes compare.json (and compare.png with matplotlib).
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
K = 14.3996
info = json.loads((HERE / "modes.json").read_text())
field = info["settings"]["field_V_per_A"]


def alpha(name):
    path = HERE / f"{name}.json"
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    if not all(t in d for t in ("0", "x", "y")):
        return None
    mx = [(d["x"][i] - d["0"][i]) / field * K for i in (0, 1)]
    my = [(d["y"][i] - d["0"][i]) / field * K for i in (0, 1)]
    return {"xx": mx[0], "yy": my[1], "xy": 0.5 * (mx[1] + my[0])}


def activity(t):
    return abs(t["xx"]) ** 2 + abs(t["yy"]) ** 2 + 2 * abs(t["xy"]) ** 2


rows = []
for m in info["modes"]:
    plus, minus = alpha(f"mode_{m['mode']}_p"), alpha(f"mode_{m['mode']}_m")
    if plus is None or minus is None:
        continue
    s = m["step_Q"]
    g = {c: (plus[c] - minus[c]) / (2 * s) for c in plus}
    tb = {laser: activity({c: complex(*v) for c, v in comps.items()})
          for laser, comps in m["tb_inplane_dalpha_dQ"].items()}
    rows.append({"mode": m["mode"], "frequency_cm1": m["frequency_cm1"], "kind": m["kind"],
                 "gpaw_dalpha_dQ": g, "gpaw_activity": activity(g), "tb_activity": tb,
                 "alpha0_plus": plus})
if not rows:
    raise SystemExit("aún no hay modos completos")
top = max(r["gpaw_activity"] for r in rows) or 1.0
lasers = list(rows[0]["tb_activity"])
tops = {L: max(r["tb_activity"][L] for r in rows) or 1.0 for L in lasers}
for r in rows:
    r["gpaw_relative"] = r["gpaw_activity"] / top
    r["tb_relative"] = {L: r["tb_activity"][L] / tops[L] for L in lasers}


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0] * len(values)
    for rank, i in enumerate(order):
        out[i] = rank
    return out


summary = {}
if len(rows) > 2:
    import statistics
    g = ranks([r["gpaw_relative"] for r in rows])
    for L in lasers:
        t = ranks([r["tb_relative"][L] for r in rows])
        summary[L] = {"spearman": statistics.correlation(g, t)}
out = {"rows": rows, "spearman_by_laser": summary}
(HERE / "compare.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(f"{'modo':>5} {'cm-1':>6} {'tipo':16} {'GPAW':>6} " + " ".join(f"tb@{L:>5}" for L in lasers))
for r in rows:
    print(f"{r['mode']:5d} {r['frequency_cm1']:6.0f} {r['kind']:16} {r['gpaw_relative']:6.2f} "
          + " ".join(f"{r['tb_relative'][L]:8.2f}" for L in lasers))
print(json.dumps(summary, indent=1))
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit
colors = ["#2a78d6", "#eb6834", "#1baf7a"]
fig, ax = plt.subplots(figsize=(7, 3.6))
x = range(len(rows))
w = 0.8 / (1 + len(lasers))
ax.bar([i - 0.4 + w / 2 for i in x], [r["gpaw_relative"] for r in rows], w, color="#0b0b0b",
       label="GPAW estático")
for k, L in enumerate(lasers):
    ax.bar([i - 0.4 + w * (k + 1.5) for i in x], [r["tb_relative"][L] for r in rows], w,
           color=colors[k % 3], label=f"tbkit {L} eV")
ax.set_xticks(list(x), [f"{r['frequency_cm1']:.0f}" for r in rows])
ax.set_xlabel("modo (cm⁻¹)")
ax.set_ylabel("actividad en el plano (relativa)")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "compare.png", dpi=150)
'''

README = """# Raman de la coil 204 con GPAW (campo finito): validación de tbkit

Escrito por `python -m tbkit.recipes.coil_raman_check gpaw-inputs`. {n} modos de la coil
{name}: {strong} intensos en el espectro de tbkit y {weak} débiles de control. Cada modo
tiene dos geometrías (`mode_K_p`, `mode_K_m`: x₀ ± s·L) y en cada una tres SCF (sin campo,
campo en x, campo en y): {runs} cálculos de 204 átomos.

## Correr

```bash
NP=8 bash run.sh                 # o RUN="mpiexec -n 8 python3" bash run.sh
python compare.py                # en cualquier momento; usa los modos completos
```

Se reanuda: cada geometría guarda sus dipolos en `mode_K_p.json` al terminar cada SCF.
Tiempo: del orden de 20-40 min por SCF con 8 núcleos (k 1×1×4); es una estimación, no lo
medí con 204 átomos. Si es demasiado, borra líneas de `run.sh` (cada modo son dos líneas).

## Qué se compara (y qué no)

tbkit no tiene gap en esta coil y su Raman es resonante (láseres 1,96 / 2,33 / 2,54 eV);
PBE le da un gap de 0,22 eV. Aquí GPAW calcula la derivada de la polarizabilidad estática
en el plano (xx, yy, xy) a lo largo de los mismos modos, en la misma geometría. Se compara
qué modos son activos y su orden (Spearman), no valores absolutos ni perfil de resonancia.
zz (a lo largo del eje periódico) necesita fase de Berry y queda fuera en los dos lados.

Manda `compare.json` y `compare.png` para agregarlos a docs/GRAFICOS.md.
"""


# --- Entradas GPAW: α por campo finito a lo largo de cada modo elegido -------------------
def gpaw_inputs(directory: Path) -> None:
    from ase.io import write

    from . import doped_raman

    info = json.loads(OUT.read_text())
    name = info["structure"]
    vib = doped_raman.vibrations(name)
    directory.mkdir(parents=True, exist_ok=True)
    for m in info["modes"]:
        L = vib.modes[m["mode"]]
        for tag, sign in (("p", 1), ("m", -1)):
            atoms = vib.atoms.copy()
            atoms.positions += sign * m["step_Q"] * L
            atoms.pbc = [False, False, True]
            write(directory / f"mode_{m['mode']}_{tag}.extxyz", atoms)
    (directory / "modes.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    (directory / "gpaw_alpha.py").write_text(GPAW_SCRIPT.format(field=info["settings"][
        "field_V_per_A"]))
    (directory / "compare.py").write_text(COMPARE_SCRIPT)
    lines = ["#!/bin/bash", "# dipolos con campo en cada geometría desplazada (se reanuda)",
             "set -e", "cd \"$(dirname \"$0\")\"", "NP=${NP:-4}",
             'RUN=${RUN:-"mpiexec -n $NP gpaw python"}']
    lines += [f"$RUN gpaw_alpha.py run mode_{m['mode']}_{t}" for m in info["modes"]
              for t in ("p", "m")]
    lines += ["python compare.py"]
    (directory / "run.sh").write_text("\n".join(lines) + "\n")
    (directory / "run.sh").chmod(0o755)
    n = len(info["modes"])
    strong = sum(1 for m in info["modes"] if m["kind"] == "intenso")
    (directory / "LEEME.md").write_text(README.format(n=n, name=name, strong=strong,
                                                      weak=n - strong, runs=6 * n))
    print(n, "modos ->", directory)


# --- Programa principal ---------------------------------------------------------------------
def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("choose", "gpaw-inputs"))
    parser.add_argument("target", nargs="?", help="choose: pristine, N o amine; "
                                                  "gpaw-inputs: carpeta")
    add_arguments(parser)
    args = parser.parse_args(argv)
    apply(sys.modules[__name__], args, record=WORK)
    if args.step == "choose":
        data = choose(args.target or "pristine")
        for m in data["modes"]:
            print(m["mode"], round(m["frequency_cm1"]), m["kind"],
                  [round(x, 2) for x in m["tb_activity_relative"]])
    else:
        gpaw_inputs(Path(args.target))


if __name__ == "__main__":
    main()

"""Entradas de GPAW para la Legion: L4 (XPS por ΔSCF) y L5 (Raman por campo finito) de la
hélice de 480 dopada. Escribe en validation/legion/helix480_xps y helix480_raman.

Uso, desde packages/tbkit:
    python out/helix480/legion_l4_l5.py l4              # estructuras, sitios y cola de L4
    python out/helix480/legion_l4_l5.py l5 NOMBRE       # modos de un dopante (tras su Raman TB)
    python out/helix480/legion_l4_l5.py l5-tb NOMBRE    # dα/dQ estático de tbkit en esos modos
    python out/helix480/legion_l4_l5.py l5-cola         # run_all.sh con lo que esté listo

L4 usa las mismas geometrías que el XPS de tbkit (out/helix480/xps) y L3 (las relajadas
del cribado); L5 los modos de la hessiana incrustada de cada dopante (dopados/espectros).
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from ase.io import read, write

# --- Rutas y estructuras -------------------------------------------------------------------
H = Path("out/helix480")
LEGION = Path("validation/legion")
GEOM = {
    "pristine": H / "pristine/relaxed.extxyz",
    "g024": H / "screen/graphitic_relax/g024_relaxed.extxyz",
    "a031_h037": H / "screen/amine_relax/a031_h037_relaxed.extxyz",
    "p037_038": H / "screen/pyridinic_relax/p037_038_relaxed.extxyz",
    "q029_034_030": H / "screen/pentagon_n_relax/q029_034_030_relaxed.extxyz",
}

# --- L4: sitios en orden de prioridad (estructura, índice, motivo) -------------------------
# Primero los N 1s (lo que más distingue los dopantes: tbkit da grafítico 0, amina −0.16,
# pentágono −0.70, piridínico −1.8 a −2.3 eV), con los dos N piridínicos más separados; luego
# los C 1s: dos de la pristine (el más cercano a la media y el extremo) y el C más desplazado
# de tres dopantes (el sp³ de q029, el C–N de la amina, el C junto a los N piridínicos).
L4_N = [("g024", 24), ("a031_h037", 480), ("q029_034_030", 33), ("p037_038", 31),
        ("p037_038", 40)]
L4_C = [("pristine", 2), ("pristine", 38), ("q029_034_030", 29), ("a031_h037", 31),
        ("p037_038", 27)]


def l4():
    out = LEGION / "helix480_xps"
    tb = json.loads((H / "xps/xps.json").read_text())["structures"]
    sites = {}
    # Una carpeta por estructura con su geometría (la misma que usó tbkit).
    for name, path in GEOM.items():
        (out / name).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, out / name / "structure.extxyz")
    # Valores de tbkit de cada sitio elegido (desplazamiento y energía de ionización cruda).
    for name, i in L4_N + L4_C:
        row = next(r for r in tb[name] if r["index"] == i)
        atoms = read(GEOM[name])
        assert atoms[i].symbol == row["element"], (name, i)
        sites.setdefault(name, {})[str(i)] = {
            "element": row["element"], "tb_shift_eV": row["shift_eV"],
            "tb_ionisation_eV": row["ionisation_eV"], "neighbours": row["neighbours"]}
    (out / "sites.json").write_text(json.dumps(
        {"what": "sitios del ΔSCF de GPAW y su XPS de tbkit (xu_chn+SCC, hueco, sin calibrar)",
         "shift_reference": "C 1s: media de la pristine; N 1s: N grafítico g024",
         "sites": sites}, indent=1, ensure_ascii=False))
    # Cola: setups, estados base de las estructuras con N, huecos N; luego la pristine y los C.
    lines = ["#!/bin/bash",
             "# ΔSCF de la hélice dopada, en orden de prioridad; se reanuda (cada resultado",
             "# lleva la huella de su geometría y se salta si ya está).",
             "set -e", 'cd "$(dirname "$0")"', "NP=${NP:-2}",
             "export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}",
             'RUN=${RUN:-"mpiexec -n $NP gpaw python"}',
             "# Setups con hueco 1s de C y N (una vez, sin MPI).",
             "PY=${PY:-python}            # el python del entorno de GPAW", "$PY gpaw_dscf.py setups",
             "# Bloque 1: N 1s (estado base de cada estructura y el hueco en su N)."]
    grounds = []
    for name, i in L4_N + L4_C:
        if name not in grounds:
            grounds.append(name)
            lines.append(f"(cd {name} && $RUN ../gpaw_dscf.py ground)")
        lines.append(f"(cd {name} && $RUN ../gpaw_dscf.py site {i})")
        if (name, i) == L4_N[-1]:
            lines += ["$PY compare.py || true",
                      "# Bloque 2: C 1s (pristine y el C más desplazado de tres dopantes)."]
    lines.append("$PY compare.py")
    (out / "run_all.sh").write_text("\n".join(lines) + "\n")
    print("L4 escrito en", out, "·", len(L4_N) + len(L4_C), "huecos,", len(grounds), "bases")


# --- L5: modos de un dopante para el α estático de GPAW -------------------------------------
MAX_DISPLACEMENT = 0.01    # Å, desplazamiento atómico máximo de x₀ ± s·L (el de la coil)


def l5(name):
    sys.path.insert(0, str(H / "dopados"))
    import espectros as E

    # Raman resonante de tbkit ya calculado (todos los tensores en caché) y sus modos; sin
    # espectros.json el Raman no ha terminado y E.raman se pondría a calcular aquí.
    if not E.carpeta(name).joinpath("espectros.json").exists():
        sys.exit(f"{name}: su Raman de tbkit aún no ha terminado")
    vib = E.vibraciones(name)
    sel = E.seleccion(name)
    res = E.raman(name)
    modes = sel["modos"]
    act = res.activities.max(axis=0)                 # actividad máxima sobre los láseres
    local = [j for j, k in enumerate(modes) if k in set(sel["locales"])]
    # Elegidos: el modo local más intenso (lo propio del dopante), el más intenso de todos
    # (banda G o D) si es otro, y un local débil en 1200–1700 cm⁻¹ como control.
    strong_local = max(local, key=lambda j: act[j])
    strongest = int(np.argmax(act))
    window = [j for j in local if 1200 <= res.frequencies[j] <= 1700 and j != strong_local]
    weak = min(window, key=lambda j: act[j]) if window else None
    picks = [(strong_local, "local intenso")]
    if strongest != strong_local:
        picks.append((strongest, "el más intenso"))
    if weak is not None:
        picks.append((weak, "local débil (control)"))
    # Geometrías desplazadas ±s·L para cada modo elegido, y los tensores de tbkit.
    out = LEGION / "helix480_raman" / name
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for j, kind in picks:
        k = modes[j]
        L = vib.modes[k]
        step = MAX_DISPLACEMENT / float(np.linalg.norm(L, axis=1).max())
        for sign, tag in ((1, "p"), (-1, "m")):
            a = vib.atoms.copy()
            a.positions += sign * step * L
            write(out / f"mode_{k:04d}_{tag}.extxyz", a)
        t = res.tensors[:, j]
        rows.append({"mode": int(k), "frequency_cm1": float(vib.frequencies[k]), "kind": kind,
                     "step_Q": step, "tb_activity_relative": (res.activities[:, j] /
                                                              res.activities.max(axis=1)).tolist(),
                     "tb_resonant_dalpha_dQ": {
                         f"{laser:g}": {c: [float(t[i][a_, b_].real), float(t[i][a_, b_].imag)]
                                        for c, (a_, b_) in (("xx", (0, 0)), ("yy", (1, 1)),
                                                            ("xy", (0, 1)))}
                         for i, laser in enumerate(res.lasers)}})
    data = {"what": f"modos de {name} para el α estático de GPAW (campo finito, en el plano)",
            "units": "dα/dQ en Å²/amu^½ (Q = s, geometría x₀ + s·L, L = e/√m)",
            "lasers_eV": [float(x) for x in res.lasers], "eta_eV": float(res.eta),
            "max_displacement_A": MAX_DISPLACEMENT, "modes": rows}
    (out / "modes.json").write_text(json.dumps(data, indent=1, ensure_ascii=False))
    print(name, [(r["mode"], round(r["frequency_cm1"]), r["kind"]) for r in rows])


# --- L5, lado de tbkit: dα/dQ estático en el plano a lo largo de los mismos modos ----------
TB_STATIC_ETA = 0.01       # eV: ω = 0 con un ensanchamiento pequeño, muy por debajo del gap


def l5_tb(name):
    sys.path.insert(0, str(H / "dopados"))
    import espectros as E
    from tbkit.params import load_parameters
    from tbkit.recipes import helix_study as hs
    from tbkit.resonance import resonant_raman

    # Mismos modos y mismo desplazamiento máximo que GPAW; α estático (ω = 0).
    out = LEGION / "helix480_raman" / name
    data = json.loads((out / "modes.json").read_text())
    vib = E.vibraciones(name)
    chosen = [r["mode"] for r in data["modes"]]
    res = resonant_raman(vib.atoms, load_parameters(hs.MODEL), [0.0], eta=TB_STATIC_ETA,
                         kmesh=hs.KZ, kT=hs.KT, phonons=(vib.frequencies, vib.modes),
                         select=chosen, cache_dir=E.carpeta(name) / "tensors_estatico",
                         delta=hs.RAMAN_DELTA)
    for r, t in zip(data["modes"], res.tensors[0]):
        r["tb_static_dalpha_dQ"] = {c: float(t[a, b].real)
                                    for c, (a, b) in (("xx", (0, 0)), ("yy", (1, 1)),
                                                      ("xy", (0, 1)))}
    data["tb_static_eta_eV"] = TB_STATIC_ETA
    (out / "modes.json").write_text(json.dumps(data, indent=1, ensure_ascii=False))
    print(name, [(r["mode"], r["tb_static_dalpha_dQ"]) for r in data["modes"]])


# --- L5: cola con los dopantes que ya tienen modos, por rondas ------------------------------
# Ronda 1: el modo local intenso de cada dopante; ronda 2: el más intenso; ronda 3: controles.
def l5_cola():
    root = LEGION / "helix480_raman"
    names = sorted(p.parent.name for p in root.glob("*/modes.json"))
    rounds = [[], [], []]
    for n in names:
        for r in json.loads((root / n / "modes.json").read_text())["modes"]:
            i = {"local intenso": 0, "el más intenso": 1}.get(r["kind"], 2)
            rounds[i].append(f"(cd {n} && $RUN ../gpaw_alpha.py mode_{r['mode']:04d})")
    lines = ["#!/bin/bash",
             "# α estático por campo finito en cada modo elegido, por rondas (primero el modo",
             "# local más intenso de cada dopante); se reanuda: cada SCF deja su dipolo.",
             "set -e", 'cd "$(dirname "$0")"', "NP=${NP:-2}",
             "export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}",
             'RUN=${RUN:-"mpiexec -n $NP gpaw python"}']
    for i, block in enumerate(rounds):
        if block:
            lines += [f"# Ronda {i + 1}"] + block + ["python compare.py || true"]
    (root / "run_all.sh").write_text("\n".join(lines) + "\n")
    print("cola L5:", names, [len(b) for b in rounds])


# --- Programa -------------------------------------------------------------------------------
if __name__ == "__main__":
    step = sys.argv[1]
    if step == "l4":
        l4()
    elif step == "l5":
        l5(sys.argv[2])
    elif step == "l5-tb":
        l5_tb(sys.argv[2])
    elif step == "l5-cola":
        l5_cola()

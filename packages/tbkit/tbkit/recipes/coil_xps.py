"""XPS of the 204-atom coil with tbkit: C 1s by ring environment, N 1s of the dopants.

Run from packages/tbkit, after ``doped_raman relax NAME`` (resumable, one file per site)::

    python -m tbkit.recipes.coil_xps tb NAME [--part r/n]   # NAME: pristine, N, amine
    python -m tbkit.recipes.coil_xps report                  # validation/coil204_xps_tb.json
    python -m tbkit.recipes.coil_xps gpaw-inputs DIR         # ΔSCF scripts for chosen sites

Method: :mod:`tbkit.xps`, "hole" (a +1 core hole inside the SCC, J of the free atom),
``xu_chn`` with SCC on the ``doped_raman`` geometry, k mesh 1×1×``KZ`` and Fermi-Dirac
``KT`` (the coil is gapless in TB). The ionised cell is periodic: the hole repeats every
Lz = 15 Å and the Ewald sum drops the G = 0 term (a neutralising background), which adds
the same constant to every site of cells of the same size. So only differences inside a
coil, or between the three coils, mean something: shifts are given against the
multiplicity-weighted mean C 1s of the pristine coil, never against CH₄.

Carbons are grouped in classes of equivalent environment (``site_screening.
environment_classes``: ring sizes and distance fingerprint); one per class is computed and
its value given to the whole class, which is the multiplicity of the spectrum. N and the
amine's atoms are computed one by one.

Validation, in molecules and coronene flakes against GPAW ΔSCF (``xps_validation``): C 1s
r 0.95, MAE 1.07 eV raw (no calibration shipped for C), N 1s r 0.99. Differences between
coil environments are expected to be a few tenths of an eV, inside that error: they are a
prediction to check with ΔSCF on the sites ``gpaw-inputs`` writes (GPAW core-hole setups).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from ..settings import Param, add_arguments, apply

WORK = Path("out/coil_xps")
OUT = Path("validation/coil204_xps_tb.json")
NAMES = ("pristine", "N", "amine")
MODEL = "xu_chn"
KZ, KT = 4, 0.05
RADIUS, TOLERANCE = 4.0, 0.05
FWHM = 0.8


# --- Geometría de cada coil, anillos de cada átomo y sitios a calcular (uno por clase) ----
def _atoms(name: str):
    from ase.io import read

    from . import doped_raman as dr

    path = dr.WORK / name / "relaxed.extxyz"
    if not path.exists():
        raise SystemExit(f"Falta {path}: corre antes `doped_raman relax {name}`.")
    return read(path)


def _rings_of(atoms) -> dict[int, tuple]:
    from .. import sites

    out: dict[int, list] = {}
    for ring in sites.rings(atoms):
        for i in ring:
            out.setdefault(int(i), []).append(len(ring))
    return {i: tuple(sorted(v)) for i, v in out.items()}


def sites_of(name: str, atoms) -> dict[int, list[int]]:
    """Representative -> members (C by class; every other element one by one)."""
    from .site_screening import environment_classes

    out = {members[0]: members for members in
           environment_classes(atoms, "C", RADIUS, TOLERANCE).values()}
    for i, s in enumerate(atoms.get_chemical_symbols()):
        if s not in ("C", "H"):
            out[i] = [i]
    return dict(sorted(out.items()))


# --- XPS con tbkit: estado base y un hueco por sitio (reanudable) -------------------------
def run_tb(name: str, part=(0, 1)) -> None:
    from ..params import load_parameters
    from ..xps import ground_energy, ionisation_parts

    model = load_parameters(MODEL)
    atoms = _atoms(name)
    folder = WORK / name
    folder.mkdir(parents=True, exist_ok=True)
    ground_file = folder / "ground.json"
    if ground_file.exists():
        ground = json.loads(ground_file.read_text())["energy_eV"]
    else:
        ground = ground_energy(atoms, model, KT, (1, 1, KZ))
        ground_file.write_text(json.dumps({"energy_eV": ground}))
    reps = list(sites_of(name, atoms))
    r, n = part
    for k, i in enumerate(reps):
        out = folder / f"site_{i:04d}.json"
        if k % n != r or out.exists():
            continue
        initial, relaxation = ionisation_parts(atoms, model, i, KT, (1, 1, KZ), ground)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps({"index": i, "element": atoms[i].symbol,
                                   "ionisation_eV": initial + relaxation,
                                   "initial_eV": initial, "relaxation_eV": relaxation}))
        tmp.replace(out)
        print(name, i, atoms[i].symbol, f"{initial + relaxation:.3f}", flush=True)


# Entorno de un C según sus anillos (pentágono, heptágono, ambos, solo hexágonos).
def _label(rings: tuple) -> str:
    sizes = set(rings)
    if 5 in sizes and 7 in sizes:
        return "5 y 7"
    if 5 in sizes:
        return "pentágono"
    if 7 in sizes:
        return "heptágono"
    return "solo hexágonos" if sizes else "fuera de anillos"


# --- Informe: desplazamientos respecto a la media C 1s de la coil sin dopar -------------
def report() -> dict:
    out = {"what": "XPS de la coil de 204 átomos con tbkit (método del hueco, sin calibrar): "
                   "desplazamientos respecto a la media C 1s de la coil sin dopar",
           "settings": {"model": MODEL, "kpts": [1, 1, KZ], "kT_eV": KT, "method": "hole",
                        "classes": {"radius_A": RADIUS, "tolerance_A": TOLERANCE},
                        "note": "celda periódica cargada: el término G = 0 de Ewald se "
                                "descarta, igual en cada sitio de celdas iguales; solo las "
                                "diferencias tienen sentido"},
           "structures": {}}
    zero = None
    for name in NAMES:
        folder = WORK / name
        if not (folder / "ground.json").exists():
            continue
        atoms = _atoms(name)
        rings = _rings_of(atoms)
        groups = sites_of(name, atoms)
        rows = []
        for rep, members in groups.items():
            f = folder / f"site_{rep:04d}.json"
            if not f.exists():
                continue
            d = json.loads(f.read_text())
            rows.append({**d, "members": members, "multiplicity": len(members),
                         "rings": list(rings.get(rep, ())), "environment": _label(rings.get(rep, ()))})
        if name == "pristine":
            c = [r for r in rows if r["element"] == "C"]
            if len(c) == sum(1 for e in groups if atoms[e].symbol == "C"):
                zero = float(sum(r["ionisation_eV"] * r["multiplicity"] for r in c)
                             / sum(r["multiplicity"] for r in c))
        out["structures"][name] = {"sites_done": len(rows), "sites_total": len(groups),
                                   "rows": rows}
    out["zero_eV"] = zero
    if zero is not None:
        for entry in out["structures"].values():
            for r in entry["rows"]:
                r["shift_eV"] = r["ionisation_eV"] - zero
            c = [r for r in entry["rows"] if r["element"] == "C"]
            by: dict[str, list] = {}
            for r in c:
                by.setdefault(r["environment"], []).extend([r["shift_eV"]] * r["multiplicity"])
            entry["c1s_by_environment"] = {k: {"atoms": len(v), "mean_eV": float(np.mean(v)),
                                               "min_eV": float(np.min(v)),
                                               "max_eV": float(np.max(v))}
                                           for k, v in by.items()}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


# Sitios para validar con ΔSCF: extremos y mediana de cada entorno, y los N.
def choose_sites(data: dict) -> dict[str, list[int]]:
    """For ΔSCF: per structure, the extreme and the median class of each environment, and
    every non-C atom (N) with its C neighbours' extreme."""
    chosen: dict[str, list[int]] = {}
    for name, entry in data["structures"].items():
        picks = []
        by: dict[str, list] = {}
        for r in entry["rows"]:
            if r["element"] == "C":
                by.setdefault(r["environment"], []).append(r)
            else:
                picks.append(r["index"])
        for rows in by.values():
            rows = sorted(rows, key=lambda r: r["shift_eV"])
            for r in {rows[0]["index"], rows[len(rows) // 2]["index"], rows[-1]["index"]}:
                picks.append(r)
        chosen[name] = sorted(set(picks))
    return chosen


GPAW_SCRIPT = '''"""ΔSCF core-level shifts of the coil with GPAW (written by tbkit.recipes.coil_xps).

Run with GPAW (LCAO dzp, PBE, the setups of tbkit.recipes.xps_validation)::

    python gpaw_dscf.py setups          # core-hole setups and bases, once, without MPI
    python gpaw_dscf.py ground          # neutral cell, once
    python gpaw_dscf.py site INDEX      # one core hole at INDEX (resumable, one file each)
    python gpaw_dscf.py report          # shifts against the first pristine C

Memory: ~4 GB per job with 204 atoms; one job uses all the cores given by mpiexec.
The core-hole setup (``{"INDEX": "1s1ch"}``) already carries the +1: no ``charge=1``.
It and its dzp basis are generated by the ``setups`` step in ./setups (``gpaw dataset
--core-hole 1s,1.0`` and ``gpaw basis``). Checked in LCAO dzp against the FD ΔSCF of
tbkit's validation: CO, C2H2 and C2H6 against CH4 within 0.17, 0.04 and 0.01 eV.
The coil is periodic along z; GPAW cannot solve a charged cell with mixed periodic and
zero boundaries, so the cell is made periodic in all three directions (≈23 Å of vacuum
across). The hole repeats every 15 Å along z and GPAW neutralises the charged cell with a
uniform background: the same constant for every site.

Pausing and moving: every result (ground.json, site_*.json) carries a fingerprint of
structure.extxyz (atoms, positions to 1e-4 Å, cell). A step whose result exists with the
same fingerprint is skipped; results of another geometry (an older structure.extxyz after
a git pull) are moved to superseded/ and recomputed, never mixed. A job stopped mid-way
leaves no result and is repeated from its start. To pause: Ctrl-C (or kill the mpiexec);
to resume, here or after copying the whole folder elsewhere: run run.sh again.
"""
import json
import subprocess
import sys
from pathlib import Path

import hashlib

import gpaw
import numpy as np
from ase.io import read
from gpaw import GPAW, FermiDirac

STRUCTURE = Path(__file__).with_name("structure.extxyz")
SETUPS = Path(__file__).with_name("setups")
STAMP = Path("geometry.json")
#: Geometries of results written before fingerprints existed (pristine and N never
#: changed; the amine did, twice): unstamped results are kept only for these.
LEGACY_OK = {"10930dd75eb470c6", "deffd6395d535a77"}


def fingerprint():
    a = read(STRUCTURE)
    h = hashlib.sha256()
    h.update(np.asarray(a.numbers, np.int64).tobytes())
    h.update((np.round(a.positions, 4) + 0.0).astype(np.float64).tobytes())
    h.update((np.round(np.asarray(a.cell), 4) + 0.0).astype(np.float64).tobytes())
    return h.hexdigest()[:16]


def check_results():
    """Move results of another geometry to superseded/ (they are never mixed)."""
    current = fingerprint()
    results = sorted(Path(".").glob("site_*.json")) + [p for p in [Path("ground.json")]
                                                         if p.exists()]
    if STAMP.exists():
        stamped = json.loads(STAMP.read_text())["fingerprint"]
    elif results:
        stamped = current if current in LEGACY_OK else "sin_huella"
    else:
        stamped = current
    if stamped != current:
        old = Path("superseded") / stamped
        old.mkdir(parents=True, exist_ok=True)
        for p in results + sorted(Path(".").glob("site_*.txt")) + \
                [p for p in [Path("ground.txt"), Path("report.json")] if p.exists()]:
            p.rename(old / p.name)
        print(f"resultados de otra geometría movidos a {old}: se recalculan", flush=True)
    STAMP.write_text(json.dumps({"fingerprint": current}))
    return current


def done(path):
    return path.exists() and json.loads(path.read_text()).get("fingerprint") in (
        None, fingerprint())


def make_setups():
    SETUPS.mkdir(exist_ok=True)
    exe = Path(sys.executable).with_name("gpaw")
    for element in sorted(set(read(STRUCTURE).get_chemical_symbols()) - {"H"}):
        if not (SETUPS / f"{element}.1s1ch.PBE").exists():
            subprocess.run([str(exe), "dataset", element, "-f", "PBE", "--core-hole=1s,1.0",
                            "-t", "1s1ch", "-w"], cwd=SETUPS, check=True)
        if not (SETUPS / f"{element}.1s1ch.dzp.basis").exists():
            subprocess.run([str(exe), "basis", f"{element}.1s1ch.PBE", "-t", "dzp"],
                           cwd=SETUPS, check=True)
            (SETUPS / f"{element}.dzp.basis").rename(SETUPS / f"{element}.1s1ch.dzp.basis")


def use_setups():
    if not any(SETUPS.glob("*.1s1ch.dzp.basis")):
        sys.exit("faltan los setups: corre primero  python gpaw_dscf.py setups  (sin mpiexec)")
    gpaw.setup_paths.insert(0, str(SETUPS.resolve()))


SETTINGS = dict(mode="lcao", basis="dzp", xc="PBE", h=0.2, kpts=(1, 1, 2),
                occupations=FermiDirac(0.05), convergence={"density": 1e-5})


def energy(setups, txt):
    atoms = read(STRUCTURE)
    atoms.pbc = True  # GPAW refuses a charged cell with mixed periodic/zero boundaries
    atoms.calc = GPAW(setups=setups, txt=txt, **SETTINGS)
    return atoms.get_potential_energy()


def main():
    step = sys.argv[1]
    if step == "setups":
        make_setups()
        return
    use_setups()
    from gpaw.mpi import world
    if world.rank == 0:
        check_results()
    world.barrier()
    stamp = fingerprint()
    if step == "ground":
        if done(Path("ground.json")):
            return
        e = energy({}, "ground.txt")
        if world.rank == 0:
            Path("ground.json").write_text(json.dumps({"energy_eV": e, "fingerprint": stamp}))
    elif step == "site":
        i = int(sys.argv[2])
        out = Path(f"site_{i:04d}.json")
        if done(out):
            return
        symbol = read(STRUCTURE)[i].symbol
        e = energy({i: "1s1ch"}, f"site_{i:04d}.txt")
        if world.rank == 0:
            out.write_text(json.dumps({"index": i, "element": symbol, "energy_eV": e,
                                       "fingerprint": stamp}))
    if step == "report":
        if not Path("ground.json").exists():
            sys.exit("falta ground.json de esta geometría: corre  run.sh")
        ground = json.loads(Path("ground.json").read_text())["energy_eV"]
        rows = [json.loads(p.read_text()) for p in sorted(Path(".").glob("site_*.json"))]
        for r in rows:
            r["ionisation_eV"] = r["energy_eV"] - ground
        Path("report.json").write_text(json.dumps(rows, indent=1))
        for r in rows:
            print(r["index"], r["element"], round(r["ionisation_eV"], 3))


if __name__ == "__main__":
    main()
'''


# --- Entradas GPAW ΔSCF para los sitios elegidos ------------------------------------------
def gpaw_inputs(directory: Path) -> None:
    from ase.io import write

    data = json.loads(OUT.read_text())
    chosen = choose_sites(data)
    for name, picks in chosen.items():
        folder = directory / name
        folder.mkdir(parents=True, exist_ok=True)
        write(folder / "structure.extxyz", _atoms(name))
        (folder / "gpaw_dscf.py").write_text(GPAW_SCRIPT)
        lines = ["#!/bin/bash", "# ΔSCF of the chosen sites, one after another (resumable)",
                 "set -e", "cd \"$(dirname \"$0\")\"", "NP=${NP:-4}",
                 'RUN=${RUN:-"mpiexec -n $NP gpaw python"}',
                 "python gpaw_dscf.py setups",
                 "$RUN gpaw_dscf.py ground"]
        lines += [f"$RUN gpaw_dscf.py site {i}" for i in picks]
        lines += ["python gpaw_dscf.py report"]
        (folder / "run.sh").write_text("\n".join(lines) + "\n")
        rows = {r["index"]: r for r in data["structures"][name]["rows"]}
        (folder / "sites.json").write_text(json.dumps(
            {"sites": picks,
             "tb": {str(i): {"element": rows[i]["element"], "shift_eV": rows[i].get("shift_eV"),
                             "environment": rows[i]["environment"],
                             "multiplicity": rows[i]["multiplicity"]} for i in picks}},
            indent=1, ensure_ascii=False))
        print(name, len(picks), "sitios ->", folder)
    (directory / "compare.py").write_text(COMPARE_SCRIPT)
    counts = ", ".join(f"{n} {len(p)}" for n, p in chosen.items())
    (directory / "LEEME.md").write_text(README.format(counts=counts,
                                                      total=sum(map(len, chosen.values()))))
    (directory / "run_all.sh").write_text(
        "#!/bin/bash\n# las tres coils una tras otra; NP=8 bash run_all.sh para 8 procesos\n"
        "set -e\ncd \"$(dirname \"$0\")\"\n"
        + "".join(f"bash {n}/run.sh\n" for n in chosen) + "python compare.py\n")
    for f in ("run_all.sh", *(f"{n}/run.sh" for n in chosen)):
        (directory / f).chmod(0o755)


README = """# XPS de la coil 204 con GPAW (ΔSCF): validación de tbkit

Escrito por `python -m tbkit.recipes.coil_xps gpaw-inputs`. Tres carpetas, una por coil
(sin dopar, N grafítico, amina), con la geometría relajada por tbkit (`structure.extxyz`):
la misma geometría en los dos métodos, así que la comparación mide solo la parte electrónica.

Sitios: {counts} ({total} cálculos ΔSCF más un estado base por coil). Por entorno de
anillos (pentágono, heptágono, 5 y 7, solo hexágonos) van el sitio más alto, la mediana y
el más bajo según tbkit, y todos los átomos que no son C ni H.

## Correr

```bash
NP=8 bash run_all.sh            # o una coil:  NP=8 bash pristine/run.sh
python compare.py               # en cualquier momento; usa lo que ya terminó
```

- `NP`: procesos MPI por cálculo (los núcleos físicos de la laptop). Si tu GPAW se lanza
  sin `gpaw python`: `RUN="mpiexec -n 8 python3" bash run_all.sh`.
- Se reanuda: cada sitio deja `site_XXXX.json` y se salta si ya existe con la misma
  geometría. Cada resultado lleva una huella de `structure.extxyz` (`geometry.json`): si un
  `git pull` cambia la geometría, los resultados viejos pasan a `superseded/` y se
  recalculan; nunca se mezclan dos geometrías.
- Pausar: Ctrl-C (o matar el `mpiexec`). El cálculo en curso se pierde y se repite entero;
  los terminados quedan. Reanudar, aquí o en otra máquina: copia la carpeta completa
  (`setups/` incluida, o se regenera) y vuelve a correr `run.sh` o `run_all.sh`.
- El primer paso genera en `setups/` el setup C (y N) con hueco 1s y su base dzp
  (`gpaw dataset --core-hole=1s,1.0`, `gpaw basis`), sin MPI.
- Memoria: unos 4 GB por cálculo con 204 átomos. Tiempo: del orden de 10-30 min por
  SCF con 8 núcleos; el total, una noche.

## Qué se compara

LCAO dzp, PBE, h 0.2 Å, k (1,1,2), Fermi-Dirac 0.05 eV. Validado antes contra ΔSCF en
FD: CO, C2H2 y C2H6 respecto a CH4 dentro de 0.17, 0.04 y 0.01 eV.

La celda cargada es periódica: el hueco se repite cada 15 Å y GPAW neutraliza con un
fondo; eso suma la misma constante a cada sitio, así que solo valen las diferencias.
`compare.py` toma ambas columnas (GPAW y tbkit) respecto al mismo C de la coil sin dopar
y da rms, error máximo y correlación por elemento; N 1s se compara solo entre sitios N.
Devuelve `compare.json` y `compare.png`. Manda esos dos archivos (y si quieres los
`report.json`) para agregarlos a docs/GRAFICOS.md.
"""


COMPARE_SCRIPT = '''"""GPAW ΔSCF against tbkit for the coil (written by tbkit.recipes.coil_xps).

    python compare.py          # after run_all.sh; partial results are fine

Both columns are taken against one common site, the pristine C whose tbkit shift is
nearest the pristine weighted mean: a periodic charged cell adds a constant to every
ionisation energy, the same in every cell of the same shape, so only differences mean
something. C 1s and N 1s are separate scales; N rows are compared with each other.
Writes compare.json and, when matplotlib is there, compare.png.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
rows = []
for folder in sorted(p for p in HERE.iterdir() if (p / "sites.json").exists()):
    tb = json.loads((folder / "sites.json").read_text())["tb"]
    if not (folder / "ground.json").exists():
        continue
    ground = json.loads((folder / "ground.json").read_text())["energy_eV"]
    for f in sorted(folder.glob("site_*.json")):
        d = json.loads(f.read_text())
        t = tb[str(d["index"])]
        rows.append({"structure": folder.name, "index": d["index"], "element": d["element"],
                     "environment": t["environment"], "tb_eV": t["shift_eV"],
                     "gpaw_eV": d["energy_eV"] - ground})
pristine_c = [r for r in rows if r["structure"] == "pristine" and r["element"] == "C"]
if not pristine_c:
    raise SystemExit("aún no hay sitios de la coil sin dopar")
ref = min(pristine_c, key=lambda r: abs(r["tb_eV"]))
out = {"reference": {"structure": "pristine", "index": ref["index"]}, "by_element": {}}
for element in sorted({r["element"] for r in rows}):
    sel = [r for r in rows if r["element"] == element]
    base = ref if element == "C" else sel[0]
    for r in sel:
        r["tb_rel_eV"] = r["tb_eV"] - base["tb_eV"]
        r["gpaw_rel_eV"] = r["gpaw_eV"] - base["gpaw_eV"]
    d = [r["tb_rel_eV"] - r["gpaw_rel_eV"] for r in sel]
    stats = {"sites": len(sel), "rms_eV": (sum(x * x for x in d) / len(d)) ** 0.5,
             "max_abs_eV": max(abs(x) for x in d)}
    if len(sel) > 2:
        import statistics
        stats["pearson_r"] = statistics.correlation([r["tb_rel_eV"] for r in sel],
                                                    [r["gpaw_rel_eV"] for r in sel])
        g = [r["gpaw_rel_eV"] for r in sel]
        stats["gpaw_spread_eV"] = max(g) - min(g)
    out["by_element"][element] = stats
out["rows"] = rows
(HERE / "compare.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(f"{'coil':9} {'sitio':>5} {'el':2} {'entorno':15} {'tbkit':>7} {'GPAW':>7} {'dif':>7}")
for r in rows:
    print(f"{r['structure']:9} {r['index']:5d} {r['element']:2} {r['environment']:15} "
          f"{r['tb_rel_eV']:7.2f} {r['gpaw_rel_eV']:7.2f} {r['tb_rel_eV'] - r['gpaw_rel_eV']:7.2f}")
print(json.dumps(out["by_element"], indent=1))
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit
colors = {"pristine": "#2a78d6", "N": "#eb6834", "amine": "#1baf7a"}
fig, axes = plt.subplots(1, len(out["by_element"]), figsize=(5 * len(out["by_element"]), 4.5))
axes = [axes] if len(out["by_element"]) == 1 else axes
for ax, element in zip(axes, out["by_element"]):
    sel = [r for r in rows if r["element"] == element]
    for name, c in colors.items():
        pts = [r for r in sel if r["structure"] == name]
        ax.scatter([r["gpaw_rel_eV"] for r in pts], [r["tb_rel_eV"] for r in pts], s=36,
                   color=c, edgecolor="white", linewidth=1, label=name, zorder=3)
    v = [x for r in sel for x in (r["gpaw_rel_eV"], r["tb_rel_eV"])]
    lo, hi = min(v) - 0.2, max(v) + 0.2
    ax.plot([lo, hi], [lo, hi], color="#888", lw=1, zorder=1)
    ax.set(xlabel="GPAW ΔSCF (eV)", ylabel="tbkit (eV)", title=f"{element} 1s, desplazamientos")
    ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(HERE / "compare.png", dpi=150)
'''


PARAMS = [Param("KZ", "puntos k a lo largo del eje de la coil", "", "", "convergencia"),
          Param("KT", "ensanchamiento de Fermi-Dirac", "eV", "", "cálculo")]


# --- Programa principal ---------------------------------------------------------------------
def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("tb", "report", "gpaw-inputs"))
    parser.add_argument("target", nargs="?", help="tb: pristine, N o amine; gpaw-inputs: carpeta")
    parser.add_argument("--part", default="0/1", help="r/n: solo los sitios ≡ r (mod n)")
    add_arguments(parser)
    args = parser.parse_args(argv)
    apply(sys.modules[__name__], args, record=WORK)
    if args.step == "tb":
        r, n = (int(x) for x in args.part.split("/"))
        run_tb(args.target, (r, n))
    elif args.step == "report":
        data = report()
        for name, entry in data["structures"].items():
            print(name, entry["sites_done"], "/", entry["sites_total"],
                  json.dumps(entry.get("c1s_by_environment", {}), ensure_ascii=False))
    else:
        gpaw_inputs(Path(args.target))


if __name__ == "__main__":
    main()

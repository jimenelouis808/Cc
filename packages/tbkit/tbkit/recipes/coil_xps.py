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


def _label(rings: tuple) -> str:
    sizes = set(rings)
    if 5 in sizes and 7 in sizes:
        return "5 y 7"
    if 5 in sizes:
        return "pentágono"
    if 7 in sizes:
        return "heptágono"
    return "solo hexágonos" if sizes else "fuera de anillos"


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

    python gpaw_dscf.py ground          # neutral cell, once
    python gpaw_dscf.py site INDEX      # one core hole at INDEX (resumable, one file each)
    python gpaw_dscf.py report          # shifts against the first pristine C

Memory: ~4 GB per job with 204 atoms; one job uses all the cores given by mpiexec.
The core-hole setup (``{"INDEX": "1s1ch"}``) already carries the +1: no ``charge=1``.
It and its dzp basis are generated on first use in ./setups (``gpaw dataset
--core-hole 1s,1.0`` and ``gpaw basis``). Checked in LCAO dzp against the FD ΔSCF of
tbkit's validation: CO, C2H2 and C2H6 against CH4 within 0.17, 0.04 and 0.01 eV.
The cell is periodic along z with vacuum across: the hole repeats every 15 Å; GPAW
neutralises the charged cell with a background, the same constant for every site.
"""
import json
import subprocess
import sys
from pathlib import Path

import gpaw
from ase.io import read
from gpaw import GPAW, FermiDirac

STRUCTURE = Path(__file__).with_name("structure.extxyz")
SETUPS = Path(__file__).with_name("setups")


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
    gpaw.setup_paths.insert(0, str(SETUPS.resolve()))
SETTINGS = dict(mode="lcao", basis="dzp", xc="PBE", h=0.2, kpts=(1, 1, 2),
                occupations=FermiDirac(0.05), convergence={"density": 1e-5})


def energy(setups, txt):
    atoms = read(STRUCTURE)
    atoms.calc = GPAW(setups=setups, txt=txt, **SETTINGS)
    return atoms.get_potential_energy()


def main():
    step = sys.argv[1]
    if step in ("ground", "site"):
        make_setups()
    if step == "ground":
        e = energy({}, "ground.txt")
        Path("ground.json").write_text(json.dumps({"energy_eV": e}))
    elif step == "site":
        i = int(sys.argv[2])
        out = Path(f"site_{i:04d}.json")
        if out.exists():
            return
        symbol = read(STRUCTURE)[i].symbol
        e = energy({i: "1s1ch"}, f"site_{i:04d}.txt")
        out.write_text(json.dumps({"index": i, "element": symbol, "energy_eV": e}))
    elif step == "report":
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
                 "[ -f ground.json ] || mpiexec -n $NP gpaw python gpaw_dscf.py ground"]
        lines += [f"mpiexec -n $NP gpaw python gpaw_dscf.py site {i}" for i in picks]
        lines += ["python gpaw_dscf.py report"]
        (folder / "run.sh").write_text("\n".join(lines) + "\n")
        (folder / "sites.json").write_text(json.dumps(
            {"sites": picks, "tb": {r["index"]: r.get("shift_eV") for r in
                                    data["structures"][name]["rows"] if r["index"] in picks}},
            indent=1))
        print(name, len(picks), "sitios ->", folder)


PARAMS = [Param("KZ", "puntos k a lo largo del eje de la coil", "", "", "convergencia"),
          Param("KT", "ensanchamiento de Fermi-Dirac", "eV", "", "cálculo")]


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

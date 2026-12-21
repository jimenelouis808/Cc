"""The 480-atom armchair helix of the article: pristine and doped, with its screw symmetry.

Run from packages/tbkit (each step resumable, files in out/helix480/<name>/)::

    python -m tbkit.recipes.helix_study relax   pristine
    python -m tbkit.recipes.helix_study hessian pristine [--part r/n]
    python -m tbkit.recipes.helix_study symmetry pristine     # |m| of every mode
    python -m tbkit.recipes.helix_study raman pristine [--part r/n]
    python -m tbkit.recipes.helix_study born pristine
    python -m tbkit.recipes.helix_study electronic pristine
    python -m tbkit.recipes.helix_study gpaw-inputs validation/legion/helix480

The structure is ``recipes/data/helix480_p8.219.extxyz``: 480 C, (5,5) armchair arms, ten
knees a turn, every pentagon and heptagon ringed by hexagons, period 8.219 Å so that the
turns sit 3.405 Å apart. The model has no van der Waals, so that period is a choice
(graphite's contact distance), not a minimum: the cell is held fixed.

Model ``xu_chn`` with SCC for every structure (on pure carbon it is Xu plus charges; at
the Xu geometry the charges move forces by up to 0.12 eV/Å, so the pristine reference
is relaxed again the same way the doped ones will be). k: two points along the axis;
four give the same energy and forces to 1 meV and 1 meV/Å (gap 0.35 eV).

Screw symmetry (``tbkit.screw``): the helix maps onto itself by a 36° turn with an L/10
shift to 0.16 Å; it is symmetrised (atoms move ≤ 0.09 Å) and relaxed with ``FixScrew``,
so it stays exactly symmetric. The pristine Hessian is then built from one atom per orbit
(48 atoms, 288 force calls instead of 2880) with ``screw.expand_rows``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read, write

from ..settings import Param, add_arguments, apply

WORK = Path("out/helix480")
STRUCTURE = Path(__file__).with_name("data") / "helix480_p8.219.extxyz"
ORDER = 10
MODEL = "xu_chn"
KZ = 2
KT = 0.05
FMAX = 0.02
DELTA = 0.005
NK = 21
LASERS_EV = (1.96, 2.33, 2.54)
ETA = 0.1
RAMAN_DELTA = 0.005
MIN_CM1 = 900.0
FIELD = 0.002

PARAMS = [
    Param("MODEL", "modelo de TB", "", "xu_chn: C, H y N con SCC; en carbono es Xu + cargas",
          "cálculo"),
    Param("KZ", "puntos k a lo largo del eje", "", "2 y 4 dan la misma energía y fuerzas "
          "(gap 0,35 eV)", "convergencia"),
    Param("KT", "temperatura electrónica", "eV", "la de la coil de 204 átomos", "cálculo"),
    Param("FMAX", "fuerza máxima al relajar", "eV/Å", "la de la coil de 204 átomos",
          "convergencia"),
    Param("DELTA", "desplazamiento de las diferencias finitas", "Å",
          "el de doped_raman", "convergencia"),
    Param("ORDER", "orden del tornillo (rodillas por vuelta)", "", "10 rodillas por período",
          "cálculo"),
    Param("LASERS_EV", "energías del láser", "eV", "633, 532 y 488 nm, como la coil de 204",
          "cálculo"),
    Param("ETA", "ensanchamiento de la resonancia", "eV", "el de la coil de 204", "cálculo"),
    Param("RAMAN_DELTA", "desplazamiento a lo largo de cada modo", "Å",
          "≤ 0,005 Å (guardarraíl de resonance)", "convergencia"),
    Param("MIN_CM1", "frecuencia mínima de los modos Raman", "cm⁻¹",
          "región D/G y estiramientos C–N, N–H, como la coil de 204", "cálculo"),
    Param("FIELD", "campo de las cargas de Born", "V/Å", "el valor por omisión de born_by_field",
          "convergencia"),
]


# --- Calculador TB común a todos los pasos (xu_chn+SCC, k 1×1×KZ, kT) ----------------------
def _calc():
    from ..calculator import TBCalculator
    from ..params import load_parameters

    return TBCalculator(load_parameters(MODEL), kpts=(1, 1, KZ), kT=KT)


def folder(name: str) -> Path:
    path = WORK / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def screw_of(atoms):
    from .. import screw as S

    return S.find(atoms, ORDER)


def relaxed(name: str = "pristine"):
    """The pristine helix symmetrised and relaxed with the screw held (resumes from its
    trajectory)."""
    from ase.optimize import BFGS

    from .. import screw as S

    # Ya relajada: se lee y listo.
    path = folder(name) / "relaxed.extxyz"
    if path.exists():
        return read(path)
    if name != "pristine":
        raise ValueError("Solo la hélice sin dopar se relaja con el tornillo.")
    # Punto de partida: el archivo de la hélice, o el último paso de una corrida cortada.
    frames = folder(name) / "relax_frames.extxyz"      # plain frames: a constraint-free resume
    start = read(STRUCTURE)
    if frames.exists() and frames.stat().st_size > 0:
        try:
            start = read(frames, -1)
        except Exception:                                   # truncated by a restart
            pass
    # Simetriza bajo el tornillo C10 y lo mantiene fijo durante la relajación (FixScrew):
    # solo se mueven las 48 posiciones independientes, las otras 432 las siguen.
    atoms, screw = S.symmetrize(start, ORDER)
    moved = float(np.abs(atoms.positions - read(STRUCTURE).positions).max())
    atoms.set_constraint(S.FixScrew(S.find(atoms, ORDER), float(atoms.cell[2, 2])))
    atoms.calc = _calc()
    # Optimizador precondicionado (pocos pasos en celdas grandes); BFGS si no está.
    try:
        from ase.optimize.precon import Exp, PreconLBFGS
        opt = PreconLBFGS(atoms, precon=Exp(A=3), logfile=str(folder(name) / "relax.log"),
                          use_armijo=True)
    except ImportError:
        opt = BFGS(atoms, logfile=str(folder(name) / "relax.log"))

    # Cada paso se guarda en relax_frames.extxyz para poder reanudar.
    def save_frame():
        frame = atoms.copy()
        frame.set_constraint()
        frame.calc = None
        write(frames, frame, append=True)

    opt.attach(save_frame, interval=1)
    # Relajación y resumen (energía, fuerza máxima, desviación del tornillo) en relax.json.
    converged = bool(opt.run(fmax=FMAX, steps=400))
    energy = float(atoms.get_potential_energy())
    fmax = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
    atoms.set_constraint()
    atoms.calc = None
    write(path, atoms)
    (folder(name) / "relax.json").write_text(json.dumps({
        "converged": converged, "steps": opt.get_number_of_steps(), "energy_eV": energy,
        "fmax_eV_A": fmax, "start_screw_deviation_A": screw.deviation,
        "moved_from_file_A": moved, "optimizer": type(opt).__name__, "final_screw_deviation_A": S.find(atoms, ORDER).deviation,
        "model": MODEL, "kz": KZ, "kT_eV": KT}, indent=1))
    return atoms


def hessian(name: str = "pristine", part=(0, 1)):
    """Pristine Hessian from one atom per screw orbit (None while parts are missing)."""
    from .. import screw as S
    from ..modes import hessian_rows

    # Desplaza solo un átomo por órbita (48) en ±x, ±y, ±z; cada fila se guarda en fd/.
    atoms = relaxed(name)
    screw = screw_of(atoms)
    reps = screw.representatives()
    rows = hessian_rows(atoms, _calc, folder(name) / "fd", reps, DELTA, part)
    if rows is None:
        return None
    # Las otras 432 filas se obtienen girando esas 48 con el tornillo.
    full = S.expand_rows(screw, reps, rows)
    np.save(folder(name) / "hessian.npy", full)
    return full


def vibrations(name: str = "pristine"):
    from ..modes import Vibrations

    path = folder(name) / "hessian.npy"
    if not path.exists():
        raise RuntimeError(f"{name}: falta la hessiana (paso hessian).")
    # Frecuencias y modos: diagonaliza la hessiana pesada por masas.
    return Vibrations.from_hessian(relaxed(name), np.load(path), source=f"{MODEL} {name}")


def mode_symmetry(name: str = "pristine") -> dict:
    """|m| of every mode under the screw and its purity (pristine only: a dopant breaks it)."""
    from .. import screw as S

    out = folder(name) / "modes_m.json"
    if out.exists():
        return json.loads(out.read_text())
    # m de cada modo: cuánto cambia de fase al aplicar el tornillo (pureza ~1 si es limpio).
    vib = vibrations(name)
    m, purity = S.mode_m(screw_of(vib.atoms), vib.modes)
    data = {"frequencies_cm1": vib.frequencies.tolist(), "m": m.tolist(),
            "purity": purity.tolist()}
    out.write_text(json.dumps(data))
    return data


def raman_modes(name: str = "pristine", only_m: int | None = None) -> list[int]:
    """Modes above MIN_CM1; in the pristine helix only those with |m| ≤ 2 (the others
    cannot change α by symmetry), or only those with ``|m| == only_m``."""
    # Modos por encima de MIN_CM1 y, en la pristine, solo los que la simetría deja activos.
    vib = vibrations(name)
    chosen = np.flatnonzero(vib.frequencies > MIN_CM1)
    if name == "pristine":
        sym = mode_symmetry(name)
        m = np.asarray(sym["m"])
        chosen = [k for k in chosen if m[k] <= 2 and (only_m is None or m[k] == only_m)]
    return [int(k) for k in chosen]


def raman(name: str = "pristine", part=(0, 1), limit: int | None = None,
          only_m: int | None = None):
    from ..params import load_parameters
    from ..progress import Progress
    from ..resonance import resonant_raman

    # Los modos de esta parte; para cada uno, α resonante a lo largo del modo (±δ) en cada
    # láser. Cada tensor se guarda en tensors/, así que una corrida cortada se reanuda.
    vib = vibrations(name)
    chosen = [k for k in raman_modes(name, only_m) if k % part[1] == part[0]][:limit]
    with Progress(len(chosen), f"Raman {name}, parte {part[0] + 1}/{part[1]}",
                  status=folder(name) / f"progreso_raman_{part[0]}.json") as bar:
        return resonant_raman(vib.atoms, load_parameters(MODEL), LASERS_EV, eta=ETA, kmesh=KZ,
                              kT=KT, phonons=(vib.frequencies, vib.modes), select=chosen,
                              cache_dir=folder(name) / "tensors", delta=RAMAN_DELTA,
                              progress=bar.callback())


def born(name: str = "pristine") -> np.ndarray:
    """Born charges by field (2 SCC solutions per open axis, x and y)."""
    from ..infrared import born_by_field, born_field_prefix
    from ..params import load_parameters

    atoms = relaxed(name)
    # Con bordes abiertos (lo normal en un hilo) el resultado va a born_hilo.npy: el born.npy
    # de la caja periódica, si existe, no se reutiliza.
    wire = born_field_prefix(atoms, load_parameters(MODEL)) == "force_wire"
    path = folder(name) / ("born_hilo.npy" if wire else "born.npy")
    if path.exists():
        return np.load(path)
    # Cargas de Born: fuerza que aparece en cada átomo con un campo eléctrico pequeño en x e y.
    z = born_by_field(atoms, load_parameters(MODEL), kmesh=KZ, kT=KT, field=FIELD,
                      folder=folder(name) / "born_field")
    np.save(path, z)
    return z


def start_geometry():
    """The file's helix, symmetrised under the screw (before any relaxation here)."""
    from .. import screw as S

    atoms, _ = S.symmetrize(read(STRUCTURE), ORDER)
    return atoms


def electronic(name: str = "pristine", atoms=None, out_json: Path | None = None) -> dict:
    """Bands Γ–Z (21 points), DOS and gap of the relaxed structure, with the SCC charges of
    its ground state frozen in (the model's band structure as the Raman sees it)."""
    from ..analysis import bands
    from ..hamiltonian import System

    out_json = out_json or folder(name) / "electronic.json"
    if out_json.exists():
        return json.loads(out_json.read_text())
    from .. import scc as scc_module
    from ..kpoints import mesh
    from ..params import load_parameters

    # Estado base SCC en la malla de puntos k del cálculo.
    atoms = relaxed(name) if atoms is None else atoms
    system = System.build(atoms, load_parameters(MODEL))
    kpts, weights = mesh(system, KZ)
    result = scc_module.self_consistent(system, kT=KT, tol=1e-8, kpts=kpts, weights=weights)
    solution = result.solution
    # Bandas de Γ a Z con las cargas SCC congeladas, medidas desde el nivel de Fermi; el gap
    # es la distancia entre la banda ocupada más alta y la vacía más baja en todo el camino.
    line = np.c_[np.zeros(NK), np.zeros(NK), np.linspace(0, 0.5, NK)]
    shift = result.shift if system.model.orthogonal else None     # S = 1: a diagonal shift
    eps = bands(system, line, None if shift is None else [shift])[0]
    eps = eps - solution.fermi
    occupied, empty = eps[eps <= 0].max(), eps[eps > 0].min()
    result = {"model": MODEL, "kz_ground": KZ, "fermi_eV": float(solution.fermi),
              "gap_eV": float(empty - occupied), "vbm_eV": float(occupied),
              "cbm_eV": float(empty), "scc_in_bands": shift is not None,
              "scc_iterations": result.iterations,
              "k_path": "Γ→Z, 21 puntos", "bands_eV": eps.tolist()}
    out_json.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    return result


GPAW_SCRIPT = """\"\"\"GPAW reference for the 480-atom helix (written by tbkit.recipes.helix_study).

    python gpaw_helix.py ground      # SCF at k (1,1,4): energy, forces, gap; ground.gpw
    python gpaw_helix.py bands       # non-self-consistent bands Γ→Z (21 points, KCHUNK at a time)

LCAO dzp, PBE, h 0.2 Å, Fermi-Dirac 0.05 eV, non-periodic across the axis (zero boundary)
and periodic along it. The forces at tbkit's geometry measure how far tbkit's relaxed
structure is from a PBE minimum; the bands and gap check the electronic structure the
resonant Raman rests on (tbkit's gap 0.35 eV; GPAW gave 0.47 eV at the 16.09 Å period).
Every step writes its JSON and is skipped if that JSON exists, so run.sh resumes.
\"\"\"
# --- Módulos ---------------------------------------------------------------------------
import json
import os
import sys
from pathlib import Path

import numpy as np
from ase.io import read
from gpaw import GPAW, FermiDirac

# --- Ajustes del cálculo -----------------------------------------------------------------
# La geometría es la de tbkit, en la misma carpeta que este script.
STRUCTURE = Path(__file__).with_name("structure.extxyz")
# LCAO con base dzp (orbitales atómicos dobles + polarización), funcional PBE, rejilla de
# 0.2 Å, 4 puntos k a lo largo del eje, ensanchamiento Fermi-Dirac de 0.05 eV y SCF
# convergido cuando la densidad cambia menos de 1e-5 entre iteraciones.
SETTINGS = dict(mode="lcao", basis="dzp", xc="PBE", h=0.2, kpts=(1, 1, 4),
                occupations=FermiDirac(0.05), convergence={"density": 1e-5})


# --- Paso 1: estado base (energía, gap y fuerzas) -----------------------------------------
def ground():
    # SCF, then ground.gpw and scf.json at once (before the forces: an out-of-memory in the
    # forces once lost six hours of SCF), then the forces. A rerun with ground.gpw and no
    # ground.json reads the SCF back and only does the forces.
    # Ya hecho: no se repite.
    if Path("ground.json").exists():
        return
    # SCF ya guardado de una corrida anterior: se lee y solo faltan las fuerzas.
    if Path("ground.gpw").exists() and Path("scf.json").exists():
        calc = GPAW("ground.gpw", txt="ground_forces.txt")
        atoms = calc.get_atoms()
    else:
        # SCF desde cero: la parte cara (horas).
        atoms = read(STRUCTURE)
        atoms.calc = GPAW(txt="ground.txt", **SETTINGS)
        energy = atoms.get_potential_energy()
        calc = atoms.calc
        calc.write("ground.gpw")
        # Gap: banda ocupada más alta (VBM) y vacía más baja (CBM) en los puntos k del SCF.
        fermi = calc.get_fermi_level()
        eps = np.array([calc.get_eigenvalues(kpt=k) for k in range(len(calc.get_ibz_k_points()))])
        vbm, cbm = eps[eps <= fermi].max(), eps[eps > fermi].min()
        Path("scf.json").write_text(json.dumps({
            "energy_eV": float(energy), "fermi_eV": float(fermi), "gap_eV": float(cbm - vbm)},
            indent=1))
    # Fuerzas sobre cada átomo en la geometría de tbkit: si fuese un mínimo de PBE serían ~0.
    forces = atoms.get_forces()
    norms = np.linalg.norm(forces, axis=1)
    Path("ground.json").write_text(json.dumps({
        **json.loads(Path("scf.json").read_text()),
        "fmax_eV_A": float(norms.max()), "frms_eV_A": float(np.sqrt((norms ** 2).mean())),
        "forces_eV_A": forces.tolist()}, indent=1))


# --- Paso 2: bandas a lo largo del eje ----------------------------------------------------
# 21 puntos k de Γ a Z con la densidad del paso 1 fija (sin SCF): da la forma de las
# bandas y el gap en todo el camino, no solo en los 4 puntos del SCF.
NK = 21
CHUNK = int(os.environ.get("KCHUNK", "2"))     # k points per fixed_density call


def bands():
    # Γ→Z in chunks of KCHUNK points (all 21 at once ran out of memory: 30 GB + swap with
    # 2 processes); each chunk leaves bands_part_XX.json, so a rerun resumes, and the parts
    # are joined into bands.json.
    if Path("bands.json").exists():
        return
    # Camino Γ→Z en coordenadas de la red recíproca: (0, 0, 0) → (0, 0, 1/2).
    line = np.c_[np.zeros(NK), np.zeros(NK), np.linspace(0, 0.5, NK)]
    fermi = json.loads(Path("ground.json").read_text())["fermi_eV"]
    parts = []
    for start in range(0, NK, CHUNK):
        part = Path(f"bands_part_{start:02d}.json")
        if not part.exists():
            k = line[start:start + CHUNK]
            calc = GPAW("ground.gpw").fixed_density(kpts=k, symmetry="off",
                                                    txt=f"bands_{start:02d}.txt")
            eps = [calc.get_eigenvalues(kpt=i).tolist() for i in range(len(k))]
            part.write_text(json.dumps(eps))
            del calc
        parts += json.loads(part.read_text())
    # Junta los trozos, mide las energías desde el nivel de Fermi y busca el gap.
    eps = np.array(parts) - fermi
    occupied, empty = eps[eps <= 0].max(), eps[eps > 0].min()
    Path("bands.json").write_text(json.dumps({
        "gap_eV": float(empty - occupied), "vbm_eV": float(occupied), "cbm_eV": float(empty),
        "k_chunk": CHUNK, "bands_eV": eps.tolist()}, indent=1))


# --- Entrada: python gpaw_helix.py ground | bands ----------------------------------------
if __name__ == "__main__":
    {"ground": ground, "bands": bands}[sys.argv[1]]()
"""

COMPARE_SCRIPT = """\"\"\"tbkit against GPAW for the helix: gap, band edges along Γ→Z, forces at tbkit's
geometry. Run after gpaw_helix.py; writes compare.json and compare.png.\"\"\"
import json
from pathlib import Path

import numpy as np

# --- Datos: bandas y gap de tbkit, energía/gap/fuerzas de GPAW ---------------------------
tb = json.loads(Path("tb_electronic.json").read_text())
g = json.loads(Path("ground.json").read_text())
# --- Gap de los dos y fuerzas PBE en la geometría de tbkit --------------------------------
out = {"gap_tb_eV": tb["gap_eV"], "gap_gpaw_eV": g["gap_eV"],
       "fmax_gpaw_at_tb_geometry_eV_A": g["fmax_eV_A"],
       "frms_gpaw_at_tb_geometry_eV_A": g["frms_eV_A"]}
# --- Si ya están las bandas de GPAW: gap en todo Γ→Z y figura de las dos bandas ---------
if Path("bands.json").exists():
    b = json.loads(Path("bands.json").read_text())
    out["gap_gpaw_path_eV"] = b["gap_eV"]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.5, 5))
    x = np.linspace(0, 1, 21)
    for e in np.array(b["bands_eV"]).T:
        ax.plot(x, e, color="#0b0b0b", lw=1.4)
    for e in np.array(tb["bands_eV"]).T:
        ax.plot(x, e, color="#2a78d6", lw=1.1)
    ax.set_ylim(-1.5, 1.5); ax.set_xticks([0, 1], ["Γ", "Z"])
    ax.set_ylabel("E − E_F (eV)"); ax.set_title("negro GPAW, azul tbkit", loc="left")
    fig.savefig("compare.png", dpi=150, bbox_inches="tight")
# --- Salida ------------------------------------------------------------------------------
Path("compare.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
"""

README_GPAW = """# Hélice de 480 C: referencia GPAW (L1 y L2)

Escrito por `python -m tbkit.recipes.helix_study gpaw-inputs`. {geometry_note}

```bash
NP=2 bash run.sh        # SCF (energía, fuerzas, gap) y bandas Γ→Z
python compare.py       # tbkit frente a GPAW: compare.json y compare.png
```

- `NP`: procesos MPI. En la Legion (4 núcleos físicos, 31 GB) usa `NP=2` con
  `OMP_NUM_THREADS=2` (lo que pone `run.sh`): con `NP=4` las fuerzas se quedan sin memoria.
  Si GPAW se lanza sin `gpaw python`: `RUN="mpiexec -n 2 python3" bash run.sh`.
- Medido en la Legion (8.219 Å, k 1×1×4, NP=2): ~9.4 GB por proceso (~19 GB en total) en el
  SCF; 27 iteraciones en ~6 h (~13 min cada una) y ~37 min de fuerzas.
- Se reanuda: `ground.gpw` y `scf.json` se escriben justo al terminar el SCF, antes de las
  fuerzas; si las fuerzas fallan, rerun lee el SCF y solo calcula las fuerzas. Las bandas
  van de `KCHUNK` puntos k en `KCHUNK` (2 por omisión, ~12 GB por proceso, ~14 min por
  trozo) y cada trozo deja `bands_part_XX.json`. Ctrl-C repite solo el paso en curso.
- Qué medir: las fuerzas de PBE en la geometría de tbkit (cuánto se aleja de un mínimo PBE)
  y el gap y las bandas cerca de E_F (sobre ellas descansa el Raman resonante).

Manda `compare.json`, `compare.png` y `ground.json` (sin el `.gpw`).
"""


def gpaw_inputs(directory: Path, geometry: str = "relaxed") -> None:
    """GPAW inputs on tbkit's relaxed helix, or (``geometry="start"``) on the file's
    helix symmetrised, which needs no relaxation here first."""
    # Geometría (la relajada aquí o la del archivo) y los dos scripts GPAW en la carpeta.
    atoms = relaxed("pristine") if geometry == "relaxed" else start_geometry()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write(directory / "structure.extxyz", atoms)
    (directory / "gpaw_helix.py").write_text(GPAW_SCRIPT)
    (directory / "compare.py").write_text(COMPARE_SCRIPT)
    note = ("`structure.extxyz` es la hélice relajada por tbkit (xu_chn + SCC, tornillo de "
            "orden 10, período 8.219 Å, vueltas a 3.405 Å)." if geometry == "relaxed" else
            "`structure.extxyz` es la hélice del archivo (relajada antes con Xu, sin cargas) "
            "simetrizada al tornillo de orden 10 (átomos movidos ≤ 0.09 Å), período 8.219 Å. "
            "`tb_electronic.json` es tbkit (xu_chn + SCC) en esta misma geometría, así que la "
            "comparación de bandas es directa; las fuerzas de PBE aquí miden la distancia de "
            "esta geometría a un mínimo PBE, no la de la relajación final de tbkit.")
    (directory / "LEEME.md").write_text(README_GPAW.replace("{geometry_note}", note))
    # Bandas de tbkit en esa misma geometría, para que compare.py las ponga lado a lado.
    tb = electronic("pristine", atoms, folder("pristine") / f"electronic_{geometry}.json")
    tb["geometry"] = geometry
    (directory / "tb_electronic.json").write_text(json.dumps(tb, indent=1, ensure_ascii=False))
    # run.sh: SCF, bandas y comparación, con 2 procesos MPI por defecto.
    (directory / "run.sh").write_text(
        "#!/bin/bash\n# GPAW de la hélice de 480 C: SCF y bandas (se reanuda)\nset -e\n"
        "cd \"$(dirname \"$0\")\"\nNP=${NP:-2}\nexport OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}\nRUN=${RUN:-\"mpiexec -n $NP gpaw python\"}\n"
        "$RUN gpaw_helix.py ground\n$RUN gpaw_helix.py bands\npython compare.py\n")
    (directory / "run.sh").chmod(0o755)
    print("entradas GPAW ->", directory)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("relax", "hessian", "symmetry", "raman", "born",
                                           "electronic", "gpaw-inputs"))
    parser.add_argument("name", nargs="?", default="pristine",
                        help="estructura (relax, hessian, electronic) o carpeta (gpaw-inputs)")
    parser.add_argument("--part", default="0/1", help="r/n: esta parte de n procesos")
    parser.add_argument("--limite", type=int, default=None,
                        help="raman: solo los primeros N modos de esta parte (para medir)")
    parser.add_argument("--m", type=int, default=None, dest="only_m",
                        help="raman: solo los modos con este |m| (prístina)")
    parser.add_argument("--geometria", choices=("relaxed", "start"), default="relaxed",
                        help="gpaw-inputs: la hélice relajada aquí o la del archivo simetrizada")
    add_arguments(parser)
    args = parser.parse_args(argv)
    # Aplica los ajustes de PARAMS que se hayan cambiado y deja registro en out/helix480.
    apply(sys.modules[__name__], args, record=WORK)
    part = tuple(int(x) for x in args.part.split("/"))
    # Cada paso llama a su función; todas se reanudan desde lo que ya esté en disco.
    if args.step == "relax":
        relaxed(args.name)
        print(json.loads((folder(args.name) / "relax.json").read_text()))
    elif args.step == "hessian":
        h = hessian(args.name, part)
        print("hessiana", "completa" if h is not None else "parcial (faltan partes)")
    elif args.step == "symmetry":
        sym = mode_symmetry(args.name)
        m = np.asarray(sym["m"])
        print("modos por |m|:", np.bincount(m).tolist(), "pureza mínima",
              round(min(sym["purity"]), 4))
    elif args.step == "raman":
        raman(args.name, part, args.limite, args.only_m)
    elif args.step == "born":
        z = born(args.name)
        print("cargas de Born: regla de suma", np.round(z[:, :, :2].sum(axis=0), 4).tolist())
    elif args.step == "electronic":
        e = electronic(args.name)
        print(f"gap {e['gap_eV']:.3f} eV")
    elif args.step == "gpaw-inputs":
        gpaw_inputs(Path(args.name), args.geometria)


if __name__ == "__main__":
    main()

"""Split each insertion energy into frame deformation and metal interaction, DFT against TB.

    uv run python estudios/iones_tb/descomponer.py        # writes descomposicion.md

At the geometry the GPAW relaxation of ``<folder>`` reached (``estudios/marco_sin_metal.py``):

    E_ins = [E(frame) - E(host)] + [E(frame + M) - E(frame) - μ_M] = E_def + E_int

where the frame is that geometry without the metal and the host is the relaxed bare host
(``grafeno_4x4`` or ``P_GC10_dist``). Every TB number is a single point on those same DFT
geometries, so the split compares the two energy functions and nothing else (no TB
relaxation enters). 3ob gives both parts; tbkit's own carbon sets (Xu, Xu with interlayer
dispersion, Tang) have no metal and give E_def only, which says whether a different
description of the carbon would move the part 3ob gets wrong.

The bare symmetric P_GC10 against P_GC10_dist (DFT 2.57 eV apart) is added as one more
E_def row: the same question about the carbon, with no metal at all.

DFT columns need the ``<folder>_marco`` single points; until they finish they print as "–".
TB single points are cached in ``marcos/descomposicion.json`` (not in git).
"""
import json
import sys
from pathlib import Path

from ase.io import read

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tb_iones import DFT, KT, MODEL as MODEL_3OB, OUT as TB_OUT  # noqa: E402

from tbkit.calculator import TBCalculator  # noqa: E402
from tbkit.params import load_parameters  # noqa: E402

# --- Casos: carpeta DFT con metal, anfitrión relajado y metal ------------------------------
HERE = Path(__file__).resolve().parent
CASES = [("grafeno_4x4_Na", "grafeno_4x4", "Na"), ("grafeno_4x4_K", "grafeno_4x4", "K"),
         ("P_GC10_Na_s1", "P_GC10_dist", "Na"), ("P_GC10_K_s1_dist", "P_GC10_dist", "K")]
CARBON_SETS = ["xu_carbon", "xu_capas", "tang_carbon"]
CACHE = HERE / "marcos" / "descomposicion.json"


def dft_energy(folder: str) -> float | None:
    """Final energy of a finished DFT folder (relaxation or single point), else None."""
    path = DFT / folder / "resultado.json"
    if not path.exists():
        return None
    result = json.loads(path.read_text())
    if not result.get("terminado"):
        return None
    task = next(iter(result["tareas"].values()))
    return task["energia"]


def dft_geometry(folder: str):
    """Last frame of the folder's GPAW relaxation (positions, cell and symbols)."""
    return read(DFT / folder / "tareas" / "relax" / "relax.traj", -1)


def kpoints(folder: str) -> tuple:
    request = json.loads((DFT / folder / "solicitud.json").read_text())
    return tuple(request["ajustes"]["kpts"])


# --- Puntos simples TB, guardados por (modelo, geometría) ----------------------------------
cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}


def tb_energy(model, label: str, atoms, kpts) -> float:
    key = f"{model.name}|{label}"
    if key not in cache:
        atoms = atoms.copy()
        atoms.calc = TBCalculator(model, kpts=kpts, kT=KT)
        cache[key] = float(atoms.get_potential_energy())
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_text(json.dumps(cache, indent=1))
        print(f"  {key}: {cache[key]:.4f} eV", flush=True)
    return cache[key]


# --- Potenciales químicos del metal (por átomo del metal en volumen) -----------------------
def mu_dft(symbol: str) -> float:
    return dft_energy(f"ref_{symbol}_metal") / len(read(DFT / f"ref_{symbol}_metal" /
                                                        "estructura.extxyz"))


def mu_tb(symbol: str) -> float:
    row = json.loads((TB_OUT / f"ref_{symbol}_metal.json").read_text())
    return row["energia_eV"] / row["atomos"]


models = [MODEL_3OB] + [load_parameters(name) for name in CARBON_SETS]


def fmt(value) -> str:
    return "–" if value is None else f"{value:+.2f}"


rows = []
# --- Cada inserción: E_def y E_int en DFT y en 3ob; E_def con los demás modelos de C -------
for folder, host, symbol in CASES:
    kpts = kpoints(folder)
    full = dft_geometry(folder)
    frame, bare = full[:-1], dft_geometry(host)
    e_full, e_frame, e_host = dft_energy(folder), dft_energy(f"{folder}_marco"), dft_energy(host)
    dft_def = None if e_frame is None else e_frame - e_host
    dft_int = None if e_frame is None else e_full - e_frame - mu_dft(symbol)
    dft_ins = e_full - e_host - mu_dft(symbol)
    tb = {}
    for model in models:
        t_frame = tb_energy(model, f"{folder}_marco", frame, kpts)
        t_host = tb_energy(model, host, bare, kpts)
        tb[model.name] = {"def": t_frame - t_host}
        if model is MODEL_3OB:
            t_full = tb_energy(model, folder, full, kpts)
            tb[model.name]["int"] = t_full - t_frame - mu_tb(symbol)
    rows.append((folder, dft_ins, dft_def, dft_int, tb))

# --- Fila extra: el armazón simétrico frente al distorsionado, sin metal -------------------
sym = dft_geometry("P_GC10")
dist = dft_geometry("P_GC10_dist")
kpts = kpoints("P_GC10")
sym_row = {"dft": dft_energy("P_GC10") - dft_energy("P_GC10_dist")}
for model in models:
    sym_row[model.name] = (tb_energy(model, "P_GC10", sym, kpts)
                           - tb_energy(model, "P_GC10_dist", dist, kpts))

# --- Tabla en Markdown --------------------------------------------------------------------
names = [m.name for m in models]
lines = [
    "# E_ins = E_def + E_int en las geometrías DFT (Na, K)",
    "",
    "Generado por `descomponer.py`. Todas las energías en eV, puntos simples sobre la última "
    "geometría GPAW de cada carpeta (sin relajación TB). E_def = E(armazón sin metal) − "
    "E(anfitrión relajado); E_int = E(armazón + M) − E(armazón) − μ_M (metal en volumen). "
    "Los conjuntos de carbono de tbkit no tienen metal: solo dan E_def. DFT «–»: el punto "
    "simple del armazón aún no ha terminado.",
    "",
    "| carpeta | E_ins DFT | E_def DFT | E_int DFT | E_def 3ob | E_int 3ob | "
    + " | ".join(f"E_def {n}" for n in names[1:]) + " |",
    "|---|---|---|---|---|---|" + "---|" * (len(names) - 1),
]
for folder, ins, d_def, d_int, tb in rows:
    lines.append(f"| {folder} | {fmt(ins)} | {fmt(d_def)} | {fmt(d_int)} | "
                 f"{fmt(tb[names[0]]['def'])} | {fmt(tb[names[0]]['int'])} | "
                 + " | ".join(fmt(tb[n]["def"]) for n in names[1:]) + " |")
lines += [
    "",
    "Armazón simétrico P_GC10 frente a P_GC10_dist, sin metal (E(sim) − E(dist), cada método "
    "en las dos geometrías DFT):",
    "",
    "| DFT | " + " | ".join(names) + " |",
    "|---|" + "---|" * len(names),
    f"| {fmt(sym_row['dft'])} | " + " | ".join(fmt(sym_row[n]) for n in names) + " |",
    "",
]
(HERE / "descomposicion.md").write_text("\n".join(lines))
print("\n".join(lines))

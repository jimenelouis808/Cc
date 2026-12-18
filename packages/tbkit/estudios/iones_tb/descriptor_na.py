"""Phase 2b of step 4: a geometric descriptor for the Na insertion energy, applied to large cells.

    uv run python estudios/iones_tb/descriptor_na.py

The TB screening (``cribado_na.py``) stops at ~1000 atoms. The bigger 3D carbons of the
catalogue need a cheaper estimate, so this fits the screened E_ins against descriptors that
come from the catalogue geometry alone, with no calculation:

* ``hueco``: the free radius of the cavity, the local maximum of the distance to the nearest
  C, found as in ``cribado_na.cavity_sites`` (site k is the k-th widest class);
* ``f_def``: non-hexagonal rings per atom from the catalogue census, a measure of how much
  Gaussian curvature the cell carries.

Every descriptor is computed on the unrelaxed catalogue geometry, for the screened cells too,
so the fit and the prediction see the same thing. Models are compared by leave-one-out
error. The prediction covers every periodic 3D carbon of the catalogue above the screening
range, plus the screened range's pending cells as a check for later. It is a screen of a
screen: the TB numbers carry the phase-1 error against DFT (+0.08 to +0.19 eV for Na) on top.

Writes ``descriptor_na.md`` and ``descriptor_na.png``.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cribado_na import CATALOGUE, MIN_ROOM, SITES, screened_rows  # noqa: E402

# --- Rutas y límites ----------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
SPACING = 0.2          # Å: malla de la distancia al C (la misma que el cribado)
MAX_ATOMS = 20000      # celdas mayores: la malla ya no cabe en memoria con este paso
ROOMS_CACHE = HERE / "resultados_cribado" / "huecos_catalogo.json"   # huecos ya calculados


# --- Descriptores geométricos de una celda del catálogo ------------------------------------
def cavity_rooms(atoms, spacing: float = SPACING) -> list[float]:
    """Free radius of every distinct cavity class, widest first (as cribado_na.cavity_sites).

    The distance grid is filled slab by slab so that cells of 60-90 Å fit in memory.
    """
    cell = np.diag(np.asarray(atoms.cell))
    tree = cKDTree(np.mod(atoms.get_positions(), cell), boxsize=cell)
    counts = np.ceil(cell / spacing).astype(int)
    axes = [np.linspace(0.0, c, n, endpoint=False) for c, n in zip(cell, counts)]
    dist = np.empty(counts, dtype=np.float32)
    yz = np.stack(np.meshgrid(axes[1], axes[2], indexing="ij"), axis=-1).reshape(-1, 3 - 1)
    for i, x in enumerate(axes[0]):
        points = np.column_stack([np.full(len(yz), x), yz])
        dist[i] = tree.query(points, workers=2)[0].reshape(counts[1], counts[2])
    peak = (dist == ndimage.maximum_filter(dist, size=5, mode="wrap")) & (dist >= MIN_ROOM)
    rooms = sorted((float(v) for v in dist[peak]), reverse=True)
    classes: list[float] = []
    for room in rooms:
        if all(abs(room - r) > 0.05 for r in classes):
            classes.append(room)
    return classes


def defect_density(census: str, atoms: int) -> float:
    """Non-hexagonal rings per atom, from the catalogue census ('5:24 6:588 7:96')."""
    rings = dict(item.split(":") for item in census.split())
    return sum(int(n) for size, n in rings.items() if size != "6") / atoms


def is_3d_carbon(atoms) -> bool:
    """Periodic on every axis, orthorhombic and all carbon: the screening's host criterion."""
    return (bool(atoms.pbc.all()) and atoms.cell.orthorhombic
            and set(atoms.get_chemical_symbols()) == {"C"})


# --- Ajuste por mínimos cuadrados y error de dejar uno fuera -------------------------------
def fit(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones(len(y)), x])
    return np.linalg.lstsq(design, y, rcond=None)[0]


def predict(coef: np.ndarray, x: np.ndarray) -> np.ndarray:
    return coef[0] + np.atleast_2d(x) @ coef[1:]


def loo_rmse(x: np.ndarray, y: np.ndarray, groups=None) -> float:
    """Leave-one-out error; with groups, each group (a host's sites) is left out at once."""
    groups = np.arange(len(y)) if groups is None else np.asarray(groups)
    errors = []
    for g in np.unique(groups):
        out = groups == g
        coef = fit(x[~out], y[~out])
        errors.extend(predict(coef, x[out]) - y[out])
    return float(np.sqrt(np.mean(np.square(errors))))


# --- Figura: E_ins frente al hueco, por familia de celda -----------------------------------
def figure(train: list[dict], coef: np.ndarray, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    families = [("Goldberg primitiva (P)", "goldberg-primitive", "#257de0", "o"),
                ("Goldberg diamante (D)", "goldberg-diamond", "#f47230", "s"),
                ("Otras (schwarzita knee, super-cubic)", "", "#00b894", "^")]
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    for label, prefix, colour, marker in families:
        rows = [r for r in train if (r["stem"].startswith(prefix) if prefix else
                                     not r["stem"].startswith("goldberg"))]
        ax.scatter([r["hueco"] for r in rows], [r["E_ins"] for r in rows], s=46, c=colour,
                   marker=marker, edgecolors="white", linewidths=1.2, label=label, zorder=3)
    xs = np.linspace(min(r["hueco"] for r in train) - 0.3,
                     max(r["hueco"] for r in train) + 0.3, 50)
    ax.plot(xs, coef[0] + coef[1] * xs, color="#666666", lw=2, zorder=2,
            label=f"ajuste: {coef[0]:+.2f} {coef[1]:+.3f}·hueco")
    ax.axhline(0.0, color="#cccccc", lw=1, zorder=1)
    ax.set_xlabel("radio libre de la cavidad, hueco (Å)", color="#191919")
    ax.set_ylabel("E_ins de Na, TB 3ob (eV)", color="#191919")
    ax.tick_params(colors="#666666")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.grid(axis="y", color="#eeeeee", lw=0.8, zorder=0)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)


def main() -> None:
    # --- Censo del catálogo y celdas candidatas -------------------------------------------
    index = {r["file"][:-4]: r for r in csv.DictReader(open(CATALOGUE / "index.csv"))}
    # Los huecos dependen solo de la geometría del catálogo y de SPACING: se guardan en disco.
    cache: dict[str, list[float]] = {}
    if ROOMS_CACHE.exists():
        stored = json.loads(ROOMS_CACHE.read_text())
        if stored.get("spacing") == SPACING and stored.get("min_room") == MIN_ROOM:
            cache = stored["huecos"]

    def rooms_of(stem: str) -> list[float]:
        if stem not in cache:
            cache[stem] = cavity_rooms(read(CATALOGUE / f"{stem}.xyz"))
            ROOMS_CACHE.parent.mkdir(exist_ok=True)
            ROOMS_CACHE.write_text(json.dumps({"spacing": SPACING, "min_room": MIN_ROOM,
                                               "huecos": cache}))
        return cache[stem]

    # --- Datos de entrenamiento: cada sitio cribado con sus descriptores -------------------
    train = []
    for stem, n, site, e_ins, _, _ in screened_rows():
        rooms = rooms_of(stem)
        # s1, s2: las clases más anchas; se: la más estrecha.
        room = rooms[-1] if site == "se" else rooms[int(site[1:]) - 1]
        train.append({"stem": stem, "atoms": n, "site": site, "E_ins": e_ins,
                      "hueco": room,
                      "f_def": defect_density(index[stem]["census"], int(index[stem]["atoms"]))})
    y = np.array([r["E_ins"] for r in train])
    features = {"hueco": ["hueco"], "f_def": ["f_def"], "hueco + f_def": ["hueco", "f_def"]}
    models = {}
    for name, cols in features.items():
        x = np.array([[r[c] for c in cols] for r in train])
        coef = fit(x, y)
        resid = predict(coef, x) - y
        models[name] = (cols, coef, float(np.sqrt(np.mean(resid ** 2))), loo_rmse(x, y),
                        loo_rmse(x, y, [r["stem"] for r in train]))
    spread = float(np.std(y))
    # Se elige por el error dejando fuera una celda entera (sus sitios no son independientes).
    best = min(models, key=lambda m: models[m][4])
    cols, coef, _, _, best_loo = models[best]

    # --- Predicción: celdas 3D del catálogo sin cribar -------------------------------------
    screened = {r["stem"] for r in train}
    predictions = []
    for stem, entry in sorted(index.items(), key=lambda kv: int(kv[1]["atoms"])):
        n = int(entry["atoms"])
        if stem in screened or n > MAX_ATOMS:
            continue
        atoms = read(CATALOGUE / f"{stem}.xyz")
        if not is_3d_carbon(atoms):
            continue
        rooms = rooms_of(stem)
        f_def = defect_density(entry["census"], n)
        sites = []
        for k, room in enumerate(rooms[:SITES], start=1):
            value = {"hueco": room, "f_def": f_def}
            sites.append((f"s{k}", room, predict(coef, np.array([[value[c] for c in cols]]))[0]))
        narrow = min(rooms) if rooms else None
        predictions.append((stem, n, sites, narrow, "pendiente" if n <= 1000 else "grande"))
        print(f"{stem}: {n} átomos, huecos {[round(r, 2) for r in rooms[:4]]}", flush=True)

    # --- Informe ------------------------------------------------------------------------------
    lo, hi = min(r["hueco"] for r in train), max(r["hueco"] for r in train)
    lines = ["# Fase 2b: descriptor geométrico de E_ins(Na)", "",
             "Generado por `descriptor_na.py`. Ajuste lineal de la E_ins del cribado TB "
             "(`cribado_na.md`) frente a descriptores que solo usan la geometría del catálogo, "
             "y predicción para las celdas 3D que el cribado no cubre. Es un cribado de un "
             "cribado: al error del ajuste se suma el de 3ob frente a DFT (+0.08 a +0.19 eV "
             "para Na en la fase 1).", "",
             f"## Modelos ({len(y)} sitios; desviación típica de E_ins {spread:.2f} eV)", "",
             "| descriptores | coeficientes | RMSE ajuste (eV) | RMSE dejando un sitio fuera "
             "(eV) | RMSE dejando una celda fuera (eV) |",
             "|---|---|---|---|---|"]
    for name, (c, k, rmse, loo, loo_host) in models.items():
        terms = f"{k[0]:+.2f}" + "".join(f" {v:+.3f}·{n}" for v, n in zip(k[1:], c))
        mark = " **(elegido)**" if name == best else ""
        lines.append(f"| {name}{mark} | {terms} | {rmse:.2f} | {loo:.2f} | {loo_host:.2f} |")
    lines += ["", "## Datos de entrenamiento", "",
              "| anfitrión | átomos C | sitio | hueco (Å) | f_def | E_ins TB | E_ins ajuste |",
              "|---|---|---|---|---|---|---|"]
    for r in sorted(train, key=lambda r: r["hueco"]):
        fitted = predict(coef, np.array([[r[c] for c in cols]]))[0]
        lines.append(f"| {r['stem']} | {r['atoms']} | {r['site']} | {r['hueco']:.2f} | "
                     f"{r['f_def']:.3f} | {r['E_ins']:+.2f} | {fitted:+.2f} |")
    lines += ["", f"## Predicción (modelo «{best}», error esperado ±{best_loo:.2f} eV)", "",
              f"Huecos de entrenamiento: {lo:.2f}–{hi:.2f} Å; fuera de ese intervalo la "
              "predicción es una extrapolación (marcada con *). «Pendiente»: celda dentro del "
              "rango del cribado que aún no ha terminado, para comparar después. «Hueco "
              "mínimo»: la cavidad más estrecha de la celda (≥ 2.4 Å), que el cribado no "
              "prueba si no está entre las dos más anchas.", "",
              "| celda | átomos C | estado | sitio | hueco (Å) | E_ins prevista (eV) | "
              "hueco mínimo (Å) |", "|---|---|---|---|---|---|---|"]
    for stem, n, sites, narrow, state in predictions:
        for site, room, value in sites:
            flag = "" if lo <= room <= hi else "*"
            narrow_txt = "–" if narrow is None else f"{narrow:.2f}"
            lines.append(f"| {stem} | {n} | {state} | {site} | {room:.2f}{flag} | "
                         f"{value:+.2f} | {narrow_txt} |")
    (HERE / "descriptor_na.md").write_text("\n".join(lines) + "\n")
    figure(train, models["hueco"][1], HERE / "descriptor_na.png")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

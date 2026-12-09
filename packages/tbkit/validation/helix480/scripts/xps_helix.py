"""XPS (C 1s y N 1s) de la hélice de 480 átomos con tbkit: pristine y dopantes.

Uso, desde packages/tbkit:

    python out/helix480/xps_helix.py run [r/n]     # calcula los sitios de la parte r de n
    python out/helix480/xps_helix.py report        # junta todo en out/helix480/xps/xps.json

Método: el "hueco" de tbkit.xps. Se pone una carga +1 en el núcleo del átomo elegido,
se deja que los electrones de valencia se reacomoden con SCC, y la energía de ionización
es E[con hueco] − E[estado base]. Modelo xu_chn con SCC, k 1×1×2 y kT 0.05 eV, los mismos
ajustes que la relajación de la hélice.

Sin calibrar: xu_chn no tiene calibración de N 1s frente a GPAW (solo xu_chno la tiene),
así que los valores son crudos. El error absoluto es ~1 eV, pero las diferencias entre
sitios del mismo cálculo son más fiables. Por eso todo se da como desplazamiento:
  - C 1s respecto a la media de los C de la hélice pristine;
  - N 1s respecto al N grafítico (g024), como se suele leer en los espectros.

La celda es periódica a lo largo del eje (8.219 Å): el hueco se repite en cada celda y la
suma de Ewald quita el término G = 0. Eso suma la misma constante a todos los sitios de
celdas del mismo tamaño, así que solo las diferencias tienen sentido.
"""
import json
import sys
from pathlib import Path

from ase.io import read
from ase.neighborlist import neighbor_list

from tbkit.params import load_parameters
from tbkit.xps import ground_energy, ionisation_parts

# --- Ajustes y rutas ---------------------------------------------------------------
H = Path("out/helix480")
OUT = H / "xps"
KPTS, KT = (1, 1, 2), 0.05

# Cada estructura: dónde está su geometría relajada.
STRUCTURES = {
    "pristine": H / "pristine/relaxed.extxyz",
    "g024": H / "screen/graphitic_relax/g024_relaxed.extxyz",
    "a031_h037": H / "screen/amine_relax/a031_h037_relaxed.extxyz",
    "p037_038": H / "screen/pyridinic_relax/p037_038_relaxed.extxyz",
}
# El pirrólico nuevo (N en pentágono) se añade cuando acabe su relajación.
for f in sorted((H / "screen/pentagon_n_relax").glob("*_relaxed.extxyz")):
    STRUCTURES[f.name.replace("_relaxed.extxyz", "")] = f


# --- Qué átomos calcular en cada estructura -----------------------------------------
def sites(name, atoms):
    """Devuelve {átomo calculado: lista de átomos equivalentes a los que se asigna}."""
    if name == "pristine":
        # Por la simetría de tornillo, los 480 C caen en 48 órbitas de 10 átomos
        # equivalentes: basta calcular uno por órbita (screen/orbits.json).
        orbits = json.loads((H / "screen/orbits.json").read_text())["atom_orbits"]
        return {o["atom"]: 10 for o in orbits}
    # En las dopadas no hay simetría: se calcula cada N y los C enlazados a ellos.
    i, j = neighbor_list("ij", atoms, 1.75)
    out = {}
    for n in [k for k, s in enumerate(atoms.get_chemical_symbols()) if s == "N"]:
        out[n] = 1
        for c in j[i == n]:
            if atoms[c].symbol == "C":
                out[int(c)] = 1
    # En la amina también el C que lleva el H suelto en la pared.
    for h in [k for k, s in enumerate(atoms.get_chemical_symbols()) if s == "H"]:
        for c in j[i == h]:
            if atoms[c].symbol == "C":
                out[int(c)] = 1
    return dict(sorted(out.items()))


# --- Cálculo: estado base una vez por estructura y un hueco por sitio ---------------
def run(part=(0, 1)):
    model = load_parameters("xu_chn")
    # Lista de todos los trabajos (estructura, átomo) en un orden fijo, para repartir
    # entre procesos con part = (r, n): el proceso r hace los trabajos k con k % n == r.
    jobs = []
    for name, path in STRUCTURES.items():
        if not path.exists():
            continue
        atoms = read(path)
        for idx in sites(name, atoms):
            jobs.append((name, idx))
    r, n = part
    cache = {}
    for k, (name, idx) in enumerate(jobs):
        folder = OUT / name
        out = folder / f"site_{idx:04d}.json"
        if k % n != r or out.exists():          # de otra parte, o ya hecho: se salta
            continue
        folder.mkdir(parents=True, exist_ok=True)
        atoms = cache.setdefault(name, read(STRUCTURES[name]))
        # Estado base (SCC sin hueco): una sola vez por estructura, guardado en disco.
        gfile = folder / "ground.json"
        if gfile.exists():
            ground = json.loads(gfile.read_text())["energy_eV"]
        else:
            ground = ground_energy(atoms, model, KT, KPTS)
            gfile.write_text(json.dumps({"energy_eV": ground}))
        # Hueco en el átomo idx. ionisation_parts separa la energía en dos partes:
        #   inicial: el potencial que siente el núcleo por las cargas del estado base
        #            (lo que cambia el entorno químico: enlaces, carga del vecino);
        #   relajación: lo que ganan los electrones al reacomodarse alrededor del hueco.
        # El SCC con hueco arranca de las cargas del estado base y mezcla despacio (0.1):
        # con la mezcla por defecto (0.3) la carga oscilaba ~1 e sin converger en esta hélice.
        initial, relax = ionisation_parts(atoms, model, idx, KT, KPTS, ground, mixing=0.1)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps({"index": idx, "element": atoms[idx].symbol,
                                   "ionisation_eV": initial + relax,
                                   "initial_eV": initial, "relaxation_eV": relax}))
        tmp.replace(out)                         # escritura atómica: nunca un archivo a medias
        print(name, idx, atoms[idx].symbol, f"{initial + relax:.3f}", flush=True)


# --- Informe: desplazamientos respecto a las referencias ----------------------------
def report():
    data = {"what": "XPS TB de la hélice 480 (xu_chn+SCC, método del hueco, sin calibrar)",
            "structures": {}}
    for name, path in STRUCTURES.items():
        folder = OUT / name
        if not path.exists() or not folder.exists():
            continue
        atoms = read(path)
        i, j = neighbor_list("ij", atoms, 1.75)
        rows = []
        for idx, mult in sites(name, atoms).items():
            f = folder / f"site_{idx:04d}.json"
            if f.exists():
                d = json.loads(f.read_text())
                # Vecinos del átomo, para saber qué es (C–N, C–H, N con 2 o 3 C...).
                d["neighbours"] = sorted(atoms[int(x)].symbol for x in j[i == idx])
                d["multiplicity"] = mult
                rows.append(d)
        data["structures"][name] = rows
    # Cero de C 1s: media de la pristine pesada por cuántos átomos hay en cada órbita.
    pc = [r for r in data["structures"].get("pristine", []) if r["element"] == "C"]
    c0 = (sum(r["ionisation_eV"] * r["multiplicity"] for r in pc) /
          sum(r["multiplicity"] for r in pc)) if len(pc) == 48 else None
    # Cero de N 1s: el N grafítico.
    gn = [r for r in data["structures"].get("g024", []) if r["element"] == "N"]
    n0 = gn[0]["ionisation_eV"] if gn else None
    data["zero_C_eV"], data["zero_N_eV"] = c0, n0
    for rows in data["structures"].values():
        for r in rows:
            zero = c0 if r["element"] == "C" else n0
            r["shift_eV"] = None if zero is None else r["ionisation_eV"] - zero
    if pc and c0 is not None:
        s = [r["ionisation_eV"] - c0 for r in pc]
        data["pristine_C_spread_eV"] = [min(s), max(s)]
    (OUT / "xps.json").write_text(json.dumps(data, indent=1))
    # Resumen en pantalla.
    for name, rows in data["structures"].items():
        for r in rows:
            if name != "pristine" and r["shift_eV"] is not None:
                print(f"{name:14s} {r['element']}{r['index']:<4d} {''.join(r['neighbours']):6s}"
                      f" {r['shift_eV']:+.2f} eV")
    return data


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(tuple(int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "0/1").split("/")))
    else:
        report()

"""GPAW frente a tbkit en la hélice de 480 dopada: orden de sitios dentro de cada motivo,
gap y fuerzas de PBE en la geometría de tbkit (cerca del dopante y lejos). Usa lo que haya
terminado; escribe compare.json."""
import json
from pathlib import Path

import numpy as np
from ase.io import read

# --- Datos de entrada: energías de tbkit (tb.json) y la pristine de GPAW ----------------
here = Path(__file__).parent
tb = json.loads((here / "tb.json").read_text())
pristine = here.parent / "helix480" / "ground.json"
# --- Por sitio: energía y gap de GPAW, y fuerzas PBE cerca y lejos del dopante -----------
rows = {}
for name in tb["order"]:
    g = here / name / "ground.json"
    if not g.exists():                       # sitio aún sin calcular: se salta
        continue
    d = json.loads(g.read_text())
    atoms = read(here / name / "structure.extxyz")
    F = np.linalg.norm(np.array(d["forces_eV_A"]), axis=1)
    # Distancia de cada átomo al dopante más cercano (N o H); "cerca" es a menos de 6 Å,
    # la misma región que tbkit dejó libre al relajar.
    dop = [i for i, s in enumerate(atoms.get_chemical_symbols()) if s != "C"]
    dist = atoms.get_distances(slice(None), dop[0], mic=True) if dop else np.full(len(atoms), 99.0)
    for k in dop[1:]:
        dist = np.minimum(dist, atoms.get_distances(slice(None), k, mic=True))
    near = dist < 6.0
    rows[name] = {**tb["sites"][name], "energy_gpaw_eV": d["energy_eV"], "gap_gpaw_eV": d["gap_eV"],
                  "fmax_gpaw": d["fmax_eV_A"], "fmax_near_dopant": float(F[near].max()),
                  "frms_near_dopant": float(np.sqrt((F[near] ** 2).mean())),
                  "frms_far": float(np.sqrt((F[~near] ** 2).mean()))}
# --- Orden dentro de cada motivo: ΔE respecto al mejor sitio según tbkit -----------------
# Solo se comparan sitios del mismo motivo (misma fórmula); entre motivos no tiene sentido.
by_motif = {}
for name, r in rows.items():
    by_motif.setdefault(r["motif"], []).append(name)
order = {}
for motif, names in by_motif.items():
    e_tb = {n: rows[n]["energy_tb_eV"] for n in names}
    e_gp = {n: rows[n]["energy_gpaw_eV"] for n in names}
    ref = min(e_tb, key=e_tb.get)
    order[motif] = {n: {"dE_tb_eV": e_tb[n] - e_tb[ref], "dE_gpaw_eV": e_gp[n] - e_gp[ref]} for n in names}
# --- Salida: compare.json y un resumen en pantalla ----------------------------------------
out = {"sites": rows, "within_motif_vs_tb_best": order}
if pristine.exists():
    p = json.loads(pristine.read_text())
    out["pristine"] = {"gap_gpaw_eV": p["gap_eV"], "fmax_gpaw": p["fmax_eV_A"], "frms_gpaw": p["frms_eV_A"]}
(here / "compare.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
for motif, d in order.items():
    for n, v in d.items():
        r = rows[n]
        print(f"{motif:10s} {n:10s} ΔE tb {v['dE_tb_eV']:+.3f}  gpaw {v['dE_gpaw_eV']:+.3f} eV · gap {r['gap_gpaw_eV']:.3f} · "
              f"F cerca {r['fmax_near_dopant']:.2f} / rms lejos {r['frms_far']:.2f} eV/Å")

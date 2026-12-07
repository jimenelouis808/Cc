"""ΔSCF de GPAW frente al XPS de tbkit en la hélice de 480 dopada (L4). Usa lo que haya
terminado y escribe compare.json.

Desplazamientos: N 1s respecto al N grafítico (g024, átomo 24); C 1s respecto al C 2 de la
pristine (el más cercano a la media de la pristine en tbkit). Los mismos en los dos métodos."""
import json
from pathlib import Path

import numpy as np

# --- Datos: sitios y valores de tbkit, energías de GPAW de cada carpeta ----------------------
here = Path(__file__).parent
info = json.loads((here / "sites.json").read_text())["sites"]
REF = {"N": ("g024", "24"), "C": ("pristine", "2")}


def ionisation(name, index):
    # E(hueco) − E(base) de GPAW, o None si falta alguno de los dos.
    g, s = here / name / "ground.json", here / name / f"site_{int(index):04d}.json"
    if not (g.exists() and s.exists()):
        return None
    return json.loads(s.read_text())["energy_eV"] - json.loads(g.read_text())["energy_eV"]


# --- Desplazamientos de cada sitio con su referencia del mismo elemento ---------------------
rows = []
for name, sites in info.items():
    for index, d in sites.items():
        ref_name, ref_index = REF[d["element"]]
        e, e_ref = ionisation(name, index), ionisation(ref_name, ref_index)
        tb_ref = info[ref_name][ref_index]["tb_shift_eV"]
        row = {"structure": name, "index": int(index), "element": d["element"],
               "neighbours": d["neighbours"], "tb_shift_eV": d["tb_shift_eV"] - tb_ref}
        if e is not None and e_ref is not None:
            row["gpaw_shift_eV"] = e - e_ref
            row["tb_minus_gpaw_eV"] = row["tb_shift_eV"] - row["gpaw_shift_eV"]
        rows.append(row)

# --- Resumen por elemento: correlación y error, sin contar la referencia --------------------
summary = {}
for el in ("N", "C"):
    pts = [r for r in rows if r["element"] == el and "gpaw_shift_eV" in r
           and (r["structure"], str(r["index"])) != REF[el]]
    if pts:
        tb = np.array([r["tb_shift_eV"] for r in pts])
        gp = np.array([r["gpaw_shift_eV"] for r in pts])
        summary[el] = {"n": len(pts), "rms_eV": float(np.sqrt(((tb - gp) ** 2).mean())),
                       "r": float(np.corrcoef(tb, gp)[0, 1]) if len(pts) > 2 else None}
(here / "compare.json").write_text(json.dumps({"sites": rows, "summary": summary,
                                               "reference": REF}, indent=1, ensure_ascii=False))
for r in rows:
    g = f"{r['gpaw_shift_eV']:+.2f}" if "gpaw_shift_eV" in r else "  —  "
    print(f"{r['structure']:13s} {r['element']}{r['index']:<4d} {''.join(r['neighbours']):5s} "
          f"tbkit {r['tb_shift_eV']:+.2f}  GPAW {g} eV")
print(summary)

# ruff: noqa: E701, E702, E731  (registro del cálculo tal como corrió; estilo sin tocar)
"""Piridínico p037_038 con el centro corregido por PBE: geometría para L4 y XPS de tbkit en ella.

El centro del fragmento (31 átomos a ≤ 3 enlaces de un N) se relajó con GPAW PBE y abrió la
divacancia (N33–N40 1.94 → 2.64 Å, N40–C37 1.84 → 2.21 Å). Aquí se llevan esos
desplazamientos a la hélice entera (el resto queda en la geometría de tbkit) y se calcula el
XPS de tbkit (hueco, xu_chn+SCC, k 1×1×2, kT 0.05, como out/helix480/xps_helix.py) en los N y
los C del cambio, para que L4 compare tbkit y GPAW en una geometría que PBE acepta.

Uso, desde packages/tbkit:
    python out/helix480/piridinico_fragmento/incrustar.py geometria   # p037_038_pbe.extxyz
    python out/helix480/piridinico_fragmento/incrustar.py xps         # xps_pbe.json (horas)
"""
# --- Módulos ---------------------------------------------------------------------------
import json
import sys
from pathlib import Path

from ase.io import read, write

# --- Rutas y ajustes -----------------------------------------------------------------------
AQUI = Path(__file__).resolve().parent
HELICE = Path("validation/legion/helix480_dopants/p037_038/structure.extxyz")
SALIDA = AQUI / "p037_038_pbe.extxyz"
XPS_TB = Path("out/helix480/xps/xps.json")       # referencia N 1s: g024 N24 (mismo modelo)
SITIOS = [31, 33, 40, 72, 27, 37, 41]           # los cuatro N, el C de L4 y los C junto a N40
KPTS, KT = (1, 1, 2), 0.05


# --- Paso 1: llevar los desplazamientos de PBE a la hélice -----------------------------------
def geometria():
    if SALIDA.exists():
        return
    helice = read(HELICE)
    frag = read(AQUI / "fragmento.extxyz")
    pbe = read(AQUI / "relajado_gpaw.extxyz")
    sel = json.loads(frag.info["indices_helice"])
    libres = json.loads(frag.info["libres"])
    # El fragmento es la hélice desenrollada y trasladada: los desplazamientos valen tal cual.
    for n in libres:
        helice.positions[sel[n]] += pbe.positions[n] - frag.positions[n]
    helice.info["origen"] = ("p037_038 de tbkit con 31 átomos del centro relajados con GPAW "
                             "PBE en un fragmento (out/helix480/piridinico_fragmento)")
    write(SALIDA, helice)
    d = lambda x, y: round(float(helice.get_distance(x, y, mic=True)), 3)
    print("N33-N40", d(33, 40), "N31-N72", d(31, 72), "N40-C37", d(40, 37))


# --- Paso 2: XPS de tbkit en la geometría corregida -----------------------------------------
def xps():
    from tbkit.params import load_parameters
    from tbkit.xps import ground_energy, ionisation_parts

    out = AQUI / "xps_pbe.json"
    data = json.loads(out.read_text()) if out.exists() else {"sitios": {}}
    atoms = read(SALIDA)
    model = load_parameters("xu_chn")
    # Estado base una vez; luego un hueco por sitio (se guarda cada uno: reanudable).
    if "ground_eV" not in data:
        data["ground_eV"] = ground_energy(atoms, model, KT, KPTS)
        out.write_text(json.dumps(data, indent=1))
    for i in SITIOS:
        if str(i) in data["sitios"]:
            continue
        ini, rel = ionisation_parts(atoms, model, i, KT, KPTS, data["ground_eV"], mixing=0.1)
        data["sitios"][str(i)] = {"element": atoms[i].symbol, "ionisation_eV": ini + rel,
                                  "initial_eV": ini, "relaxation_eV": rel}
        out.write_text(json.dumps(data, indent=1))
        print(i, atoms[i].symbol, round(ini + rel, 3), flush=True)
    # Desplazamientos con las mismas referencias que xps_helix (N: g024 N24; C: media pristine).
    tb = json.loads(XPS_TB.read_text())
    ref = {r["element"]: r["ionisation_eV"] - r["shift_eV"]
           for r in tb["structures"]["g024"] if r["index"] == 24}
    cref = [r["ionisation_eV"] - r["shift_eV"] for r in tb["structures"]["pristine"]][0]
    antes = {r["index"]: r["shift_eV"] for r in tb["structures"]["p037_038"]}
    for i, s in data["sitios"].items():
        r0 = ref["N"] if s["element"] == "N" else cref
        s["shift_eV"] = s["ionisation_eV"] - r0
        s["shift_geometria_tbkit_eV"] = antes.get(int(i))
    out.write_text(json.dumps(data, indent=1))
    print(json.dumps(data["sitios"], indent=1))


# --- Programa -------------------------------------------------------------------------------
if __name__ == "__main__":
    {"geometria": geometria, "xps": xps}[sys.argv[1]]()

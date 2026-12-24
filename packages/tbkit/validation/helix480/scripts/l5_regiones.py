"""Descomposición por regiones de ∂α/∂Q de tbkit: ¿qué parte del modo no cancela?

El pentágono 1378 (1681 cm⁻¹) salió en GPAW con A = 93.5, el 5 % del pentágono 1252, y tbkit
con kT 0.01 lo da ×20 (prueba a ciegas fallada, Legión 90a8a1b). Si el modo débil de GPAW es
una cancelación entre regiones que tbkit no reproduce, se ve aquí: se mueve solo una región del
modo (x0 ± d en sus átomos, d = (x₊ − x₋)/2, el resto en x0) y se mide α. A primer orden
∂α/∂Q = Σ_regiones ∂α/∂Q_R; la suma frente al modo completo es el control.

Regiones: cáscaras por distancia al centro de los N del dopante (Å): [0,8), [8,20), [20,28),
[28,∞) (el 1378 tiene el 80 % de su desplazamiento a más de 20 Å). Mismo α que l5_kt_tbkit.py (bordes abiertos, solo cargas, kz 2, campo 0.005).

Uso, desde packages/tbkit:
    python validation/helix480/scripts/l5_regiones.py DOPANTE MODO KT
Escribe validation/helix480/l5_hilo/regiones/DOPANTE_MODO_ktKT.json (reanudable por región).
"""
# --- Módulos ---------------------------------------------------------------------------
import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read

from tbkit.dipoles import polarizability_wire
from tbkit.hamiltonian import System
from tbkit.kpoints import mesh
from tbkit.params import load_parameters

# --- Ajustes: los de l5_kt_tbkit.py ----------------------------------------------------------
KZ, CAMPO = 2, 0.005
CASCARAS = [0.0, 8.0, 20.0, 28.0, np.inf]
L5 = Path("validation/legion/helix480_raman")
SALIDA = Path("validation/helix480/l5_hilo/regiones")


# --- α de una geometría (bordes abiertos, solo cargas) ----------------------------------------
def alfa(atoms, model, kT):
    system = System.build(atoms, model)
    kpts, weights = mesh(system, KZ)
    a = polarizability_wire(system, field=CAMPO, kT=kT, kpts=kpts, weights=weights,
                            onsite_dipoles=False, extra_polarizability=False)
    return {"xx": float(a[0, 0]), "yy": float(a[1, 1]), "xy": float(a[0, 1])}


# --- Programa: cada región ± y la suma frente al modo completo ---------------------------------
if __name__ == "__main__":
    dop, modo, kT = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    SALIDA.mkdir(parents=True, exist_ok=True)
    out = SALIDA / f"{dop}_{modo:04d}_kt{kT:g}.json"
    res = json.loads(out.read_text()) if out.exists() else {"kT_eV": kT, "kz": KZ,
                                                            "regiones": {}}
    model = load_parameters("xu_chn")
    p = read(L5 / dop / f"mode_{modo:04d}_p.extxyz")
    m = read(L5 / dop / f"mode_{modo:04d}_m.extxyz")
    x0, d = 0.5 * (p.positions + m.positions), 0.5 * (p.positions - m.positions)
    s = [q for q in json.loads((L5 / dop / "modes.json").read_text())["modes"]
         if q["mode"] == modo][0]["step_Q"]
    # Centro: los N del dopante; distancia por la imagen más cercana a lo largo del eje
    centro = x0[np.array(p.get_chemical_symbols()) == "N"].mean(0)
    rel = x0 - centro
    eje = int(np.argmax(p.pbc)) if p.pbc.any() else 2
    largo = p.cell.lengths()[eje]
    rel[:, eje] -= largo * np.round(rel[:, eje] / largo)
    dist = np.linalg.norm(rel, axis=1)
    peso_total = (d ** 2).sum()
    for r0, r1 in zip(CASCARAS[:-1], CASCARAS[1:]):
        nombre = f"{r0:g}-{r1:g}"
        mascara = (dist >= r0) & (dist < r1)
        reg = res["regiones"].setdefault(nombre, {
            "atomos": int(mascara.sum()),
            "peso_desplazamiento": float((d[mascara] ** 2).sum() / peso_total)})
        for g, signo in (("p", 1.0), ("m", -1.0)):
            if g in reg:
                continue
            geo = p.copy()
            geo.positions = x0 + signo * d * mascara[:, None]
            reg[g] = alfa(geo, model, kT)
            out.write_text(json.dumps(res, indent=1))
            print(nombre, g, reg[g], flush=True)
        reg["dalpha_dQ"] = {c: (reg["p"][c] - reg["m"][c]) / (2 * s) for c in ("xx", "yy", "xy")}
    # Control: la suma de las regiones frente al modo completo (l5_hilo/kt)
    suma = {c: sum(r["dalpha_dQ"][c] for r in res["regiones"].values()) for c in ("xx", "yy", "xy")}
    res["suma_regiones"] = suma
    completo = Path("validation/helix480/l5_hilo/kt") / f"{dop}_{modo:04d}_kt{kT:g}.json"
    if completo.exists():
        res["modo_completo"] = json.loads(completo.read_text())["dalpha_dQ"]
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v["dalpha_dQ"] for k, v in res["regiones"].items()}, indent=1))
    print("suma", suma, "completo", res.get("modo_completo"))

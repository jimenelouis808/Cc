"""¿El Raman de las espirales lo producen los pentágonos y heptágonos? Prueba de robustez.

Dos medidas para la hélice de 480 (pristine) y la coil de 204 (pristine), en los tres láseres:
  1. Sin umbral: peso de la actividad en cada tipo de anillo,
         P_r = Σ_k S_k · w_k(r) / Σ_k S_k     (w_k(r) = |e_k|² sobre los átomos del anillo r)
     y su enriquecimiento E_r = P_r / (fracción de átomos de r). E > 1: el anillo pesa más en
     el Raman de lo que le toca por número de átomos.
  2. Con umbral (la clasificación de origen_modos.py): fracción de la actividad en modos
     «pentágonos»/«heptágonos» con UMBRAL = 1.15, 1.3 (el de las figuras) y 1.5.
Hexágonos: los átomos que no están en ningún 5 ni 7.

Uso, desde packages/tbkit:
    python validation/helix480/scripts/robustez_5_7.py
Lee out/helix480/pristine (hessiana, Raman) y out/doped_raman/pristine (coil 204: hessiana y
report.json). Escribe validation/helix480/dopados/robustez_5_7.json.
"""
# --- Módulos ---------------------------------------------------------------------------
import json
from pathlib import Path

import numpy as np
from ase.io import read

from tbkit.modes import Vibrations
from tbkit.sites import ring_atoms

# --- Entradas: estructura, hessiana y Raman (frecuencias y actividades por láser) --------------
LASERS = ("1.96", "2.33", "2.54")
UMBRALES = (1.15, 1.3, 1.5)
SALIDA = Path("validation/helix480/dopados/robustez_5_7.json")


def helice():
    h = Path("out/helix480/pristine")
    r = json.loads((h / "raman_full.json").read_text())
    return (read(h / "relaxed.extxyz"), np.load(h / "hessian.npy"),
            np.array(r["frequencies_cm1"]), np.array(r["activities"]))


def coil():
    c = Path("out/doped_raman/pristine")
    r = json.loads(Path("out/doped_raman/report.json").read_text())["pristine"]
    return (read(c / "relaxed.extxyz"), np.load(c / "hessian.npy"),
            np.array(r["raman_frequencies_cm1"]),
            np.array([r[f"activities_{x}"] for x in LASERS]))


# --- Pesos de cada modo Raman sobre pentágonos, heptágonos y hexágonos -------------------------
def pesos(atoms, hess, freqs):
    vib = Vibrations.from_hessian(atoms, hess, source="robustez")
    # Cada frecuencia del Raman se empareja con el modo propio más cercano de la hessiana.
    idx = [int(np.argmin(abs(vib.frequencies - f))) for f in freqs]
    desvio = float(max(abs(vib.frequencies[idx] - freqs)))
    w = (vib.eigenvectors[idx] ** 2).sum(axis=2)
    w /= w.sum(axis=1, keepdims=True)
    an = ring_atoms(atoms, sizes=(5, 7))
    n = len(atoms)
    hexa = sorted(set(range(n)) - set(an[5]) - set(an[7]))
    grupos = {"pentágonos": list(an[5]), "heptágonos": list(an[7]), "hexágonos": hexa}
    frac = {g: len(v) / n for g, v in grupos.items()}
    wg = {g: w[:, v].sum(axis=1) for g, v in grupos.items()}
    return wg, frac, desvio


# --- Medida 1 (sin umbral) y medida 2 (con umbral) por láser -----------------------------------
def medidas(wg, frac, act):
    out = {"fraccion_atomos": {g: round(x, 3) for g, x in frac.items()}}
    for i, L in enumerate(LASERS):
        s = act[i] / act[i].sum()
        p = {g: float(s @ wg[g]) for g in wg}
        out[L] = {"peso_actividad": {g: round(x, 3) for g, x in p.items()},
                  "enriquecimiento": {g: round(p[g] / frac[g], 2) for g in wg}}
        r5 = wg["pentágonos"] / frac["pentágonos"]
        r7 = wg["heptágonos"] / frac["heptágonos"]
        for u in UMBRALES:
            es5 = (np.maximum(r5, r7) >= u) & (r5 >= r7)
            es7 = (np.maximum(r5, r7) >= u) & (r7 > r5)
            out[L][f"umbral_{u}"] = {"pentágonos": round(float(s[es5].sum()), 3),
                                     "heptágonos": round(float(s[es7].sum()), 3)}
    return out


# --- Programa -------------------------------------------------------------------------------
if __name__ == "__main__":
    res = {"que": "Raman resonante (xu_chn+SCC) de las espirales pristine: peso de la actividad "
                  "en pentágonos, heptágonos y hexágonos, sin umbral y con tres umbrales"}
    for nombre, datos in (("helice480", helice()), ("coil204", coil())):
        atoms, hess, freqs, act = datos
        wg, frac, desvio = pesos(atoms, hess, freqs)
        res[nombre] = medidas(wg, frac, act)
        res[nombre]["n_modos"] = len(freqs)
        res[nombre]["desvio_emparejamiento_cm1"] = round(desvio, 3)
    SALIDA.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))

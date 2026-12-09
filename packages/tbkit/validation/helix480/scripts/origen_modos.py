"""Qué modos producen el Raman resonante de la hélice de 480 y de cada dopante: barras por modo
coloreadas según dónde vive el modo (pentágonos, heptágonos, dopante o repartido) y el espectro
ensanchado con dos anchos (10 y 60 cm⁻¹). Figuras en español e inglés y tabla de modos.

Uso, desde packages/tbkit (después de comparativa.py, que deja las líneas en caché):
    python out/helix480/dopados/origen_modos.py [ESCALA]
ESCALA (opcional): factor de frecuencias de la calibración con la G del grafeno
(out/helix480/calibracion_G/calibracion_G.json); si está, se añade un eje superior con las
frecuencias escaladas. Las barras y el espectro quedan siempre en frecuencias del modelo.

Clasificación de cada modo (peso w_i = |e_i|² del vector propio normalizado):
  - «dopante»: modo local del dopado (> 20 % de su peso a menos de 6 Å del cambio; espectros.py)
  - «pentágonos» o «heptágonos»: el peso en esos átomos es ≥ 1.3 veces su fracción de átomos,
    y mayor (relativo a su fracción) que en el otro tipo de anillo
  - «repartido»: el resto
Pristine: todos sus modos > 900 cm⁻¹ (raman_full.json). Dopados: los modos elegidos en
espectros.py (locales ∪ parecidos a los fuertes de la pristine).
"""
# --- Módulos ---------------------------------------------------------------------------
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import espectros as E                       # noqa: E402
from comparativa import (CLAVE, DOPANTES, DUDOSA, NOMBRES, NOTA, OUT,  # noqa: E402
                         lineas, lorentz)
from tbkit.sites import ring_atoms          # noqa: E402

# --- Ajustes y textos ----------------------------------------------------------------------
UMBRAL = 1.3                       # peso / fracción de átomos para asignar a un tipo de anillo
FWHM = (10, 60)                    # cm⁻¹, los dos anchos
MALLA = np.arange(900.0, 1900.01, 1.0)
CLASES = ["dopante", "pentágonos", "heptágonos", "repartido"]
COLOR = {"dopante": "#d1495b", "pentágonos": "#e09f3e", "heptágonos": "#2a6fdb",
         "repartido": "#9aa0a6"}
T = {"es": {"clases": {"dopante": "dopante (local)", "pentágonos": "pentágonos",
                       "heptágonos": "heptágonos", "repartido": "repartido"},
            "x": "desplazamiento Raman (cm⁻¹, modelo)",
            "xs": "escalado a la G del grafeno (×{:.3f}) (cm⁻¹)",
            "y1": "intensidad (norm.)", "y2": "actividad por modo (norm.)",
            "titulo": "Raman resonante a {:.2f} eV: qué modos producen el espectro",
            "archivo": "origen_modos_{:.2f}eV.png"},
     "en": {"clases": {"dopante": "dopant (local)", "pentágonos": "pentagons",
                       "heptágonos": "heptagons", "repartido": "delocalized"},
            "x": "Raman shift (cm⁻¹, model)",
            "xs": "scaled to graphene G (×{:.3f}) (cm⁻¹)",
            "y1": "intensity (norm.)", "y2": "activity per mode (norm.)",
            "titulo": "Resonant Raman at {:.2f} eV: which modes make the spectrum",
            "archivo": "mode_origin_{:.2f}eV_en.png"}}


# --- Clasificación de los modos de una estructura --------------------------------------------
def clasificar(vib, modos, locales):
    anillos = ring_atoms(vib.atoms, sizes=(5, 7))
    n = len(vib.atoms)
    frac = {5: len(anillos[5]) / n, 7: len(anillos[7]) / n}
    w = (vib.eigenvectors[modos] ** 2).sum(axis=2)          # (modos, átomos)
    w /= w.sum(axis=1, keepdims=True)
    clases = []
    for j, k in enumerate(modos):
        if k in locales:
            clases.append("dopante")
            continue
        r5 = w[j, anillos[5]].sum() / frac[5] if frac[5] else 0
        r7 = w[j, anillos[7]].sum() / frac[7] if frac[7] else 0
        if max(r5, r7) < UMBRAL:
            clases.append("repartido")
        else:
            clases.append("pentágonos" if r5 >= r7 else "heptágonos")
    return clases, {s: len(v) for s, v in anillos.items()}


def estructuras():
    data = lineas()
    out = {}
    # Pristine: todos los modos > 900 cm⁻¹ de su Raman completo.
    pv = E.hs.vibrations("pristine")
    r = json.loads((E.H / "pristine/raman_full.json").read_text())
    fr = np.array(r["frequencies_cm1"])
    idx = [int(np.argmin(abs(pv.frequencies - x))) for x in fr]
    cl, an = clasificar(pv, idx, set())
    out["pristine"] = {"f": fr, "act": np.array(r["activities"]), "clases": cl, "anillos": an}
    # Dopados: sus modos elegidos, en el orden del cálculo Raman.
    for name in DOPANTES:
        sel = E.seleccion(name)
        vib = E.vibraciones(name)
        cl, an = clasificar(vib, sel["modos"], set(sel["locales"]))
        f = data[name]["raman"][0][0]
        act = np.array([a for _, a in data[name]["raman"]])
        out[name] = {"f": f, "act": act, "clases": cl, "anillos": an}
    return out


# --- Figura por láser: una fila por estructura, espectro arriba y barras abajo ------------------
def figura(est, i_laser, idioma, escala):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = T[idioma]
    laser = E.hs.LASERS_EV[i_laser]
    filas = ["pristine"] + DOPANTES
    # Misma escala para todas las estructuras (la de la pristine).
    p = est["pristine"]
    ref_c = {fw: lorentz(MALLA, p["f"], p["act"][i_laser], fw).max() for fw in FWHM}
    ref_b = p["act"][i_laser].max()
    fig, axs = plt.subplots(2 * len(filas), 1, figsize=(8.5, 2.1 * len(filas) + 1.2),
                            sharex=True, gridspec_kw={"height_ratios": [1.4, 1] * len(filas)})
    for j, n in enumerate(filas):
        d = est[n]
        a = d["act"][i_laser]
        ax = axs[2 * j]
        # Cada ancho en su propia escala: 1 = máximo de la pristine con ese ancho.
        for fw in FWHM:
            y = lorentz(MALLA, d["f"], a, fw) / ref_c[fw]
            ax.plot(MALLA, y, color="#222222" if fw == FWHM[0] else "#8a8f94",
                    lw=0.9 if fw == FWHM[0] else 1.6, label=f"FWHM {fw} cm⁻¹",
                    ls="--" if n == DUDOSA else "-")
        ax.text(0.01, 0.92, NOMBRES[idioma][n], transform=ax.transAxes, va="top",
                fontsize=10, fontweight="bold")
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        if j == 0:
            ax.legend(loc="upper right", fontsize=8, frameon=False)
        # Barras: una por modo, coloreadas por su clase.
        bx = axs[2 * j + 1]
        for c in CLASES:
            m = [k for k, cc in enumerate(d["clases"]) if cc == c]
            if m:
                bx.vlines(d["f"][m], 0, a[m] / ref_b, color=COLOR[c], lw=1.1,
                          label=t["clases"][c])
        bx.set_yticks([])
        bx.spines[["top", "right", "left"]].set_visible(False)
    # Leyenda de clases una sola vez, arriba.
    handles = [plt.Line2D([], [], color=COLOR[c], lw=2) for c in CLASES]
    fig.legend(handles, [t["clases"][c] for c in CLASES], loc="upper center", ncol=4,
               fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.975))
    axs[-1].set_xlim(900, 1900)
    axs[-1].set_xlabel(t["x"])
    # Eje superior con frecuencias escaladas (si hay calibración).
    if escala:
        top = axs[0].secondary_xaxis("top", functions=(lambda x: x * escala,
                                                       lambda x: x / escala))
        top.set_xlabel(t["xs"].format(escala), fontsize=9)
    fig.suptitle(t["titulo"].format(laser), fontsize=11, y=0.995)
    # Nota al pie del piridínico (geometría colapsada en xu_chn).
    fig.text(0.01, 0.003, NOTA[idioma], fontsize=7, color="#444444", wrap=True)
    fig.tight_layout(rect=(0, 0.025, 1, 0.96))
    fig.savefig(OUT / t["archivo"].format(laser), dpi=200)
    plt.close(fig)


# --- Tabla de modos: frecuencia, clase y actividad por láser ---------------------------------
def tabla(est, escala):
    with open(OUT / "mode_origin.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["structure", "frequency_cm-1"]
                   + (["frequency_scaled_cm-1"] if escala else [])
                   + ["origin"] + [f"raman_activity_{x:.2f}eV_A4_per_amu"
                                   for x in E.hs.LASERS_EV])
        ingles = T["en"]["clases"]
        for n, d in est.items():
            for k in range(len(d["f"])):
                w.writerow([CLAVE[n], f"{d['f'][k]:.2f}"]
                           + ([f"{d['f'][k] * escala:.2f}"] if escala else [])
                           + [ingles[d["clases"][k]]]
                           + [f"{d['act'][i][k]:.6g}" for i in range(len(E.hs.LASERS_EV))])
    # Resumen: fracción de la actividad de cada clase, por estructura y láser.
    res = {}
    for n, d in est.items():
        res[CLAVE[n]] = {"anillos": d["anillos"], "fraccion_actividad": {
            f"{x:.2f}": {c: float(d["act"][i][[k for k, cc in enumerate(d["clases"])
                                              if cc == c]].sum() / d["act"][i].sum())
                         for c in CLASES} for i, x in enumerate(E.hs.LASERS_EV)}}
    (OUT / "origen_modos.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


# --- Programa -------------------------------------------------------------------------------
if __name__ == "__main__":
    escala = float(sys.argv[1]) if len(sys.argv) > 1 else None
    est = estructuras()
    for i in range(len(E.hs.LASERS_EV)):
        for idioma in ("es", "en"):
            figura(est, i, idioma, escala)
    print(json.dumps(tabla(est, escala), indent=1, ensure_ascii=False)[:3000])

"""Figura de REFERENCIA: XPS de tbkit calibrado contra GPAW, junto a GPAW ΔSCF.

No sustituye a figuras/xps_tbkit* ni xps_gpaw*: es una figura aparte (figuras/xps_calibrado.png y
xps_calibrado_en.png) con los valores de xps_calibrado/calibracion.json
(scripts/xps_calibracion.py: Δ = a·Δinicial + b·Δrelajación, ajustada en moléculas C/H/N; la
hélice queda fuera del ajuste).

Uso, desde packages/tbkit:
    python validation/helix480/scripts/figura_xps_calibrado.py
"""
# --- Módulos (ejes, colores y GPAW se toman de figura_xps.py) --------------------------------
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figura_xps as F  # noqa: E402

# --- Datos: la calibración y sus métricas en la hélice ----------------------------------------
CAL = json.loads((F.AQUI / "xps_calibrado/calibracion.json").read_text())
SITIOS = {}
for s in CAL["todos_los_sitios"]:
    SITIOS.setdefault((s["estructura"], s["elemento"]), []).append(
        (f"{s['elemento']}{s['indice']}", s["tbkit_calibrado"]))
# Piridínico: solo los sitios calculados sobre la geometría corregida por PBE (los de
# xps_pbe.json); los demás son de la geometría colapsada y no se mezclan aquí.
CORREGIDOS = {f"{F.PBE[i]['element']}{i}" for i in F.PBE}
for el in ("C", "N"):
    SITIOS[("p037_038", el)] = [p for p in SITIOS.get(("p037_038", el), []) if p[0] in CORREGIDOS]

T = {"es": {"tb": "tbkit calibrado (referencia)", "titulo": "XPS de REFERENCIA: tbkit calibrado "
            "contra GPAW (no sustituye a los valores sin calibrar)",
            "nota": "Calibración: Δ = a·Δinicial + b·Δrelajación, ajustada en {nc} sitios C y {nn} "
                    "N de moléculas C/H/N (GPAW ΔSCF); la hélice no entra en el ajuste. En la "
                    "hélice (RMS frente a GPAW, sin → con calibrar): N 1s {rn0:.2f} → {rn1:.2f} eV; "
                    "C 1s {rc0:.2f} → {rc1:.2f} eV. † Piridínico: solo sitios sobre la "
                    "geometría corregida. Eje superior: constante de la literatura.",
            "archivo": "xps_calibrado.png"},
     "en": {"tb": "calibrated tbkit (reference)", "titulo": "REFERENCE XPS: tbkit calibrated "
            "against GPAW (does not replace the uncalibrated values)",
            "nota": "Calibration: Δ = a·Δinitial + b·Δrelaxation, fitted on {nc} C and {nn} N sites "
                    "of C/H/N molecules (GPAW ΔSCF); the helix is not in the fit. On the helix "
                    "(RMS vs GPAW, uncalibrated → calibrated): N 1s {rn0:.2f} → {rn1:.2f} eV; C 1s "
                    "{rc0:.2f} → {rc1:.2f} eV. † Pyridinic: only sites on the PBE-corrected "
                    "geometry. Top axis: literature constant.",
            "archivo": "xps_calibrado_en.png"}}


# --- Figura: GPAW (rombos de color) y tbkit calibrado (círculos negros) ------------------------
def figura(idioma):
    t = {**F.T[idioma], **T[idioma]}
    e = CAL["elementos"]
    nota = t["nota"].format(
        nc=e["C"]["moleculas"]["n"], nn=e["N"]["moleculas"]["n"],
        rn0=e["N"]["helice_fuera_del_ajuste"]["sin_calibrar"]["rms_eV"],
        rn1=e["N"]["helice_fuera_del_ajuste"]["calibrado"]["rms_eV"],
        rc0=e["C"]["helice_fuera_del_ajuste"]["sin_calibrar"]["rms_eV"],
        rc1=e["C"]["helice_fuera_del_ajuste"]["calibrado"]["rms_eV"])
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw={"width_ratios": [1, 1.25]})
    for ax, elemento in ((axs[0], "N"), (axs[1], "C")):
        filas = [(n, c) for n, c in F.FILAS if SITIOS.get((n, elemento))]
        for y, (n, color) in enumerate(reversed(filas)):
            con_gpaw = F.rombos(ax, n, elemento, y, color)
            yt = y - 0.24
            pts = SITIOS[(n, elemento)]
            if n == "pristine":
                # Pristine: rango de sus 48 sitios calibrados, como barra.
                xs = [x for _, x in pts]
                ax.hlines(yt, min(xs), max(xs), color="#222222", lw=5, alpha=0.25)
                pts = [p for p in pts if p[0] in con_gpaw]
            k = 0
            for lab, x in sorted(pts, key=lambda p: p[1]):
                ax.plot(x, yt, "o", ms=6.5, mfc="#222222", mec="#222222")
                if lab not in con_gpaw:
                    ax.annotate(lab, (x, yt), xytext=(0, (-12, -21, -30)[k % 3]),
                                textcoords="offset points", ha="center", fontsize=7,
                                color="#555555")
                    k += 1
        F.ejes(ax, filas, elemento, t)
    h = [plt.Line2D([], [], ls="", marker="D", ms=7, mfc="#2a6fdb", mec="white"),
         plt.Line2D([], [], ls="", marker="o", ms=6.5, mfc="#222222", mec="#222222")]
    fig.legend(h, [t["gpaw"], t["tb"]], loc="upper right", fontsize=8.5, frameon=False,
               bbox_to_anchor=(0.99, 0.995))
    fig.suptitle(t["titulo"], fontsize=10.5, x=0.4)
    fig.text(0.01, 0.01, nota, fontsize=7.5, color="#444444", wrap=True)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(F.AQUI / "figuras" / t["archivo"], dpi=200)
    plt.close(fig)


# --- Programa -------------------------------------------------------------------------------
if __name__ == "__main__":
    for idioma in ("es", "en"):
        figura(idioma)
    print("listo")

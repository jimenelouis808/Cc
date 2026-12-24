"""Figuras de XPS (C 1s y N 1s) de la hélice de 480 y sus dopantes: GPAW ΔSCF y tbkit.

Uso, desde packages/tbkit:
    python validation/helix480/scripts/figura_xps.py
Lee validation/helix480/xps/xps.json (tbkit, todas las estructuras, geometrías de tbkit),
fragmento_piridinico/xps_pbe.json (tbkit, piridínico sobre la geometría corregida por PBE) y
../legion/helix480_xps/compare.json (GPAW ΔSCF, L4). Escribe en figuras/:
    xps_tbkit.png / xps_tbkit_en.png   GPAW (rombos de color) y tbkit (círculos grises)
    xps_gpaw.png  / xps_gpaw_en.png    solo GPAW ΔSCF
"""
# --- Módulos ---------------------------------------------------------------------------
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# --- Datos de entrada ------------------------------------------------------------------------
AQUI = Path(__file__).resolve().parent.parent
XPS = json.loads((AQUI / "xps/xps.json").read_text())["structures"]
PBE = json.loads((AQUI / "fragmento_piridinico/xps_pbe.json").read_text())["sitios"]
# ΔSCF de GPAW (L4, Legion): N 1s respecto a g024 N24 y C 1s respecto a pristine C2.
L4 = AQUI.parent / "legion/helix480_xps/compare.json"
GPAW = {}
if L4.exists():
    for x in json.loads(L4.read_text())["sites"]:
        if "gpaw_shift_eV" in x:
            GPAW.setdefault((x["structure"], x["element"]), []).append(
                (f"{x['element']}{x['index']}", x["gpaw_shift_eV"]))
# Anclas de la literatura para el eje superior de energía de enlace: solo suman una constante a
# cada panel (no se ajusta nada). N grafítico 401.1 eV y C sp² 284.5 eV (Susi, Pichler y Ayala,
# Beilstein J. Nanotechnol. 6, 177 (2015)).
ANCLA = {"N": 401.1, "C": 284.5}
# Colores por estructura (los de las otras figuras); tbkit va en gris.
FILAS = [("pristine", "#555555"), ("g024", "#2a6fdb"), ("a031_h037", "#d1495b"),
         ("q029_034_030", "#e09f3e"), ("p037_038", "#00916e")]
GRIS = "#6b6b6b"

# --- Textos ---------------------------------------------------------------------------------
T = {"es": {"nombres": {"pristine": "pristine", "g024": "N grafítico",
                        "a031_h037": "amina", "q029_034_030": "N en pentágono",
                        "p037_038": "piridínico†"},
            "n": "N 1s: desplazamiento respecto al N grafítico (eV)",
            "c": "C 1s: desplazamiento respecto a la pristine (eV)",
            "rango": "tbkit: rango de los 480 C",
            "eje": "energía de enlace (eV), con {} = {} eV",
            "ancla": {"N": "N grafítico", "C": "C sp² medio"},
            "gpaw": "GPAW ΔSCF (PBE)", "tb": "tbkit (método del hueco, sin calibrar)",
            "titulo": "XPS: GPAW ΔSCF y tbkit",
            "titulo_gpaw": "XPS por ΔSCF con GPAW (PBE, LCAO dzp)",
            "nota": "† Piridínico sobre la geometría corregida por PBE (círculos huecos de tbkit: "
                    "geometría colapsada de xu_chn). Eje superior: desplazamientos más una "
                    "constante de la literatura (Susi et al., Beilstein J. Nanotechnol. 6, 177 "
                    "(2015)); el orden y la separación son los calculados.",
            "nota_gpaw": "Referencias: N 1s, N grafítico (g024 N24); C 1s, pristine C2. † Piridínico "
                         "sobre la geometría corregida por PBE. Eje superior: desplazamientos más una "
                         "constante de la literatura (Susi et al., Beilstein J. Nanotechnol. 6, 177 "
                         "(2015)); el orden y la separación son los calculados.",
            "archivo": "xps_tbkit.png", "archivo_gpaw": "xps_gpaw.png"},
     "en": {"nombres": {"pristine": "pristine", "g024": "graphitic N",
                        "a031_h037": "amine", "q029_034_030": "N in pentagon",
                        "p037_038": "pyridinic†"},
            "n": "N 1s: shift relative to graphitic N (eV)",
            "c": "C 1s: shift relative to the pristine helix (eV)",
            "rango": "tbkit: range of the 480 C",
            "eje": "binding energy (eV), with {} = {} eV",
            "ancla": {"N": "graphitic N", "C": "mean sp² C"},
            "gpaw": "GPAW ΔSCF (PBE)", "tb": "tbkit (core-hole method, uncalibrated)",
            "titulo": "XPS: GPAW ΔSCF and tbkit",
            "titulo_gpaw": "ΔSCF XPS with GPAW (PBE, LCAO dzp)",
            "nota": "† Pyridinic on the PBE-corrected geometry (open tbkit circles: collapsed "
                    "xu_chn geometry). Top axis: shifts plus one literature constant (Susi et al., "
                    "Beilstein J. Nanotechnol. 6, 177 (2015)); order and separation are computed.",
            "nota_gpaw": "References: N 1s, graphitic N (g024 N24); C 1s, pristine C2. † Pyridinic "
                         "on the PBE-corrected geometry. Top axis: shifts plus one literature "
                         "constant (Susi et al., Beilstein J. Nanotechnol. 6, 177 (2015)); order "
                         "and separation are computed.",
            "archivo": "xps_tbkit_en.png", "archivo_gpaw": "xps_gpaw_en.png"}}


# --- Sitios de tbkit de cada estructura y elemento: (etiqueta, desplazamiento, ¿colapsada?) ---
def sitios(nombre, elemento):
    out = []
    for s in XPS[nombre]:
        if s["element"] != elemento:
            continue
        idx = str(s["index"])
        etiqueta = f"{elemento}{s['index']}"
        if nombre == "p037_038" and idx in PBE:
            out.append((etiqueta, PBE[idx]["shift_eV"], False))     # corregida
            out.append((etiqueta, s["shift_eV"], True))              # colapsada
        else:
            out.append((etiqueta, s["shift_eV"], nombre == "p037_038"))
    return out


# --- Ejes comunes: filas, eje inferior invertido y eje superior de energía de enlace ----------
def ejes(ax, filas, elemento, t):
    ax.set_yticks(range(len(filas)))
    ax.set_yticklabels([t["nombres"][n] for n, _ in reversed(filas)])
    ax.set_ylim(-0.7, len(filas) - 0.3)
    ax.axvline(0, color="#999999", lw=0.8, ls=":")
    ax.set_xlabel(t["n"] if elemento == "N" else t["c"])
    ax.grid(axis="x", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    # Como en los espectros experimentales: energía de enlace creciendo hacia la izquierda.
    ax.invert_xaxis()
    c = ANCLA[elemento]
    top = ax.secondary_xaxis("top", functions=(lambda x, c=c: x + c, lambda x, c=c: x - c))
    top.set_xlabel(t["eje"].format(t["ancla"][elemento], c), fontsize=9)


# --- Rombos de GPAW de una fila, con su sitio encima --------------------------------------------
def rombos(ax, n, elemento, y, color):
    pts = sorted(GPAW.get((n, elemento), []), key=lambda p: p[1])
    previo = None
    for lab, x in pts:
        ax.plot(x, y, "D", ms=8.5, mfc=color, mec="white", mew=0.9, zorder=3)
        # Encima; debajo solo si el sitio anterior está a menos de 0.25 eV (no se enciman).
        arriba = previo is None or abs(x - previo[0]) > 0.25 or not previo[1]
        ax.annotate(lab, (x, y), xytext=(0, 10 if arriba else -15),
                    textcoords="offset points", ha="center", fontsize=7.5, color="#333333")
        previo = (x, arriba)
    return {lab for lab, _ in pts}


# --- Figura 1: GPAW (rombos de color) y tbkit (círculos grises, un poco por debajo) ------------
def figura(idioma):
    t = T[idioma]
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw={"width_ratios": [1, 1.25]})
    for ax, elemento in ((axs[0], "N"), (axs[1], "C")):
        filas = [(n, c) for n, c in FILAS if sitios(n, elemento)]
        for y, (n, color) in enumerate(reversed(filas)):
            pts = sitios(n, elemento)
            con_gpaw = rombos(ax, n, elemento, y, color)
            yt = y - 0.24
            if n == "pristine":
                # La pristine de tbkit tiene 48 sitios distintos: su rango como una barra gris.
                xs = [p[1] for p in pts]
                ax.hlines(yt, min(xs), max(xs), color=GRIS, lw=5, alpha=0.3)
                ax.text(max(xs) + 0.05, yt, t["rango"], va="center", ha="right", fontsize=7.5,
                        color="#333333")
                pts = [p for p in pts if p[0] in con_gpaw]
            # tbkit: círculos grises (huecos en la geometría colapsada del piridínico); se
            # rotulan solo los sitios que GPAW no calculó.
            k = 0
            for lab, x, viejo in sorted(pts, key=lambda p: p[1]):
                ax.plot(x, yt, "o", ms=6.5, mfc="white" if viejo else GRIS, mec=GRIS, mew=1.3)
                if lab not in con_gpaw and not viejo:
                    # Etiquetas escalonadas en tres alturas para sitios cercanos.
                    ax.annotate(lab, (x, yt), xytext=(0, (-12, -21, -30)[k % 3]),
                                textcoords="offset points", ha="center", fontsize=7,
                                color="#555555")
                    k += 1
        ejes(ax, filas, elemento, t)
    h = [plt.Line2D([], [], ls="", marker="D", ms=7, mfc="#2a6fdb", mec="white"),
         plt.Line2D([], [], ls="", marker="o", ms=6.5, mfc=GRIS, mec=GRIS)]
    fig.legend(h, [t["gpaw"], t["tb"]], loc="upper right", fontsize=8.5, frameon=False,
               bbox_to_anchor=(0.99, 0.995))
    fig.suptitle(t["titulo"], fontsize=11)
    fig.text(0.01, 0.01, t["nota"], fontsize=7.5, color="#444444", wrap=True)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(AQUI / "figuras" / t["archivo"], dpi=200)
    plt.close(fig)


# --- Figura 2: solo GPAW ΔSCF ------------------------------------------------------------------
def figura_gpaw(idioma):
    t = T[idioma]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, elemento in ((axs[0], "N"), (axs[1], "C")):
        filas = [(n, c) for n, c in FILAS if GPAW.get((n, elemento))]
        for y, (n, color) in enumerate(reversed(filas)):
            rombos(ax, n, elemento, y, color)
        ejes(ax, filas, elemento, t)
    fig.suptitle(t["titulo_gpaw"], fontsize=11)
    fig.text(0.01, 0.01, t["nota_gpaw"], fontsize=7.5, color="#444444", wrap=True)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(AQUI / "figuras" / t["archivo_gpaw"], dpi=200)
    plt.close(fig)


# --- Programa -------------------------------------------------------------------------------
if __name__ == "__main__":
    for idioma in ("es", "en"):
        figura(idioma)
        if GPAW:
            figura_gpaw(idioma)
    print("listo")

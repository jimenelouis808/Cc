"""Figura de los desplazamientos XPS de tbkit (C 1s y N 1s) de la hélice de 480 y sus dopantes.

Uso, desde packages/tbkit:
    python validation/helix480/scripts/figura_xps.py
Lee validation/helix480/xps/xps.json (todas las estructuras, geometrías de tbkit) y
fragmento_piridinico/xps_pbe.json (piridínico sobre la geometría corregida por PBE).
Escribe figuras/xps_tbkit.png (español) y figuras/xps_tbkit_en.png (inglés).
"""
# --- Módulos ---------------------------------------------------------------------------
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# --- Datos de entrada, colores (los mismos de las otras figuras) y textos --------------------
AQUI = Path(__file__).resolve().parent.parent
XPS = json.loads((AQUI / "xps/xps.json").read_text())["structures"]
PBE = json.loads((AQUI / "fragmento_piridinico/xps_pbe.json").read_text())["sitios"]
# ΔSCF de GPAW (L4, Legion): los sitios que ya terminaron, con la misma referencia que tbkit.
L4 = AQUI.parent / "legion/helix480_xps/compare.json"
GPAW = {}
if L4.exists():
    for x in json.loads(L4.read_text())["sites"]:
        if "gpaw_shift_eV" in x:
            GPAW.setdefault((x["structure"], x["element"]), []).append(
                (f"{x['element']}{x['index']}", x["gpaw_shift_eV"]))
# Anclas de la literatura para el eje superior de energía de enlace: solo suman una constante a
# cada panel (no se ajusta nada). N grafítico 401.1 eV y C sp² 284.5 eV (Susi, Pichler y Ayala,
# Beilstein J. Nanotechnol. 6, 177 (2015)). Las tablas y el eje inferior siguen en desplazamientos.
ANCLA = {"N": 401.1, "C": 284.5}
FILAS = [("pristine", "#555555"), ("g024", "#2a6fdb"), ("a031_h037", "#d1495b"),
         ("q029_034_030", "#e09f3e"), ("p037_038", "#00916e")]
T = {"es": {"nombres": {"pristine": "pristine", "g024": "N grafítico",
                        "a031_h037": "amina", "q029_034_030": "N en pentágono",
                        "p037_038": "piridínico†"},
            "n": "N 1s: desplazamiento respecto al N grafítico (eV)",
            "c": "C 1s: desplazamiento respecto a la media de la pristine (eV)",
            "rango": "rango de los 480 C",
            "eje": "energía de enlace (eV), con {} = {} eV",
            "ancla": {"N": "N grafítico", "C": "C sp² medio"},
            "gpaw": "◆ GPAW ΔSCF (PBE, L4)", "tb": "● tbkit",
            "lleno": "● geometría corregida (PBE)", "hueco": "○ geometría de xu_chn",
            "titulo": "XPS: tbkit (método del hueco, sin calibrar) y GPAW ΔSCF",
            "nota": "† Piridínico: puntos llenos sobre la geometría corregida por PBE; "
                    "huecos sobre la colapsada de xu_chn. Eje superior: desplazamientos más una "
                    "constante de la literatura (Susi et al., Beilstein J. Nanotechnol. 6, 177 "
                    "(2015)); el orden y la separación son del modelo.",
            "archivo": "xps_tbkit.png"},
     "en": {"nombres": {"pristine": "pristine", "g024": "graphitic N",
                        "a031_h037": "amine", "q029_034_030": "N in pentagon",
                        "p037_038": "pyridinic†"},
            "n": "N 1s: shift relative to graphitic N (eV)",
            "c": "C 1s: shift relative to the pristine mean (eV)",
            "rango": "range of the 480 C",
            "eje": "binding energy (eV), with {} = {} eV",
            "ancla": {"N": "graphitic N", "C": "mean sp² C"},
            "gpaw": "◆ GPAW ΔSCF (PBE, L4)", "tb": "● tbkit",
            "lleno": "● corrected geometry (PBE)", "hueco": "○ xu_chn geometry",
            "titulo": "XPS: tbkit (core-hole method, uncalibrated) and GPAW ΔSCF",
            "nota": "† Pyridinic: filled markers on the PBE-corrected geometry; open markers "
                    "on the collapsed xu_chn geometry. Top axis: shifts plus one literature "
                    "constant (Susi et al., Beilstein J. Nanotechnol. 6, 177 (2015)); order and "
                    "separation are the model's.",
            "archivo": "xps_tbkit_en.png"}}


# --- Sitios de cada estructura y elemento: (etiqueta, desplazamiento, ¿geometría vieja?) ------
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


# --- Figura: dos paneles (N 1s, C 1s), una fila por estructura, cada punto con su sitio --------
def figura(idioma):
    t = T[idioma]
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw={"width_ratios": [1, 1.25]})
    for ax, elemento, xl in ((axs[0], "N", t["n"]), (axs[1], "C", t["c"])):
        filas = [(n, c) for n, c in FILAS if sitios(n, elemento)]
        for y, (n, color) in enumerate(reversed(filas)):
            pts = sitios(n, elemento)
            if n == "pristine":
                # La pristine tiene 48 sitios distintos: se muestra su rango como una barra.
                xs = [p[1] for p in pts]
                ax.hlines(y, min(xs), max(xs), color=color, lw=6, alpha=0.35)
                # Eje invertido: el texto va a la izquierda de la barra (energías más altas).
                ax.text(max(xs) + 0.05, y, t["rango"], va="center", ha="right", fontsize=8,
                        color="#333333")
                # Sitios de la pristine calculados también con GPAW (C2 es la referencia de GPAW;
                # difiere de la media de tbkit en 0.005 eV): rombo de GPAW y círculo de tbkit.
                tb = {lab: x for lab, x, _ in pts}
                for lab, x in GPAW.get((n, elemento), []):
                    ax.plot(tb[lab], y, "o", ms=7, mfc=color, mec=color)
                    ax.plot(x, y - 0.22, "D", ms=6.5, mfc="#222222", mec="white", mew=0.8)
                    ax.annotate(lab, (tb[lab], y), xytext=(0, 9), textcoords="offset points",
                                ha="center", fontsize=7.5, color="#333333")
                continue
            # Etiquetas alternadas arriba/abajo para que no choquen sitios cercanos.
            for k, (lab, x, viejo) in enumerate(sorted(pts, key=lambda p: p[1])):
                ax.plot(x, y, "o", ms=8, mfc="white" if viejo else color, mec=color, mew=1.6)
                if not viejo or n != "p037_038":
                    ax.annotate(lab, (x, y), xytext=(0, 9 if k % 2 == 0 else -14),
                                textcoords="offset points", ha="center", fontsize=7.5,
                                color="#333333")
            # GPAW ΔSCF (L4), un rombo negro por sitio, un poco por debajo de la fila de tbkit.
            for lab, x in GPAW.get((n, elemento), []):
                ax.plot(x, y - 0.22, "D", ms=6.5, mfc="#222222", mec="white", mew=0.8)
        ax.set_yticks(range(len(filas)))
        ax.set_yticklabels([t["nombres"][n] for n, _ in reversed(filas)])
        ax.set_ylim(-0.7, len(filas) - 0.3)
        ax.axvline(0, color="#999999", lw=0.8, ls=":")
        ax.set_xlabel(xl)
        ax.grid(axis="x", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        # Como en los espectros experimentales: energía de enlace creciendo hacia la izquierda.
        ax.invert_xaxis()
        # Eje superior: el mismo desplazamiento más la constante de la literatura del panel.
        c = ANCLA[elemento]
        top = ax.secondary_xaxis("top", functions=(lambda x, c=c: x + c, lambda x, c=c: x - c))
        top.set_xlabel(t["eje"].format(t["ancla"][elemento], c), fontsize=9)
    # Leyenda de métodos: círculos de color (tbkit) y rombos negros (GPAW).
    if GPAW:
        h = [plt.Line2D([], [], ls="", marker="o", ms=7, mfc="#777777", mec="#777777"),
             plt.Line2D([], [], ls="", marker="D", ms=6, mfc="#222222", mec="white")]
        fig.legend(h, [t["tb"][2:], t["gpaw"][2:]], loc="upper right", fontsize=8.5,
                   frameon=False, bbox_to_anchor=(0.99, 0.995))
    fig.suptitle(t["titulo"], fontsize=11)
    fig.text(0.01, 0.01, t["nota"], fontsize=7.5, color="#444444", wrap=True)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(AQUI / "figuras" / t["archivo"], dpi=200)
    plt.close(fig)


# --- Programa -------------------------------------------------------------------------------
if __name__ == "__main__":
    for idioma in ("es", "en"):
        figura(idioma)
    print("listo")

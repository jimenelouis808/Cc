"""Figuras de la fase 3 (Raman estático en el plano, tbkit frente a GPAW), en español e inglés.

Uso, desde packages/tbkit:
    python validation/helix480/scripts/figura_fase3.py
Lee los dipolos de GPAW (../legion/helix480_raman/DOPANTE/mode_KKKK*.json, con modes.json) y las
respuestas de tbkit (l5_hilo/kt y l5_hilo/escala, bordes abiertos, cargas, kT 0.01). Escribe en
figuras/:
    fase3_actividad.png / fase3_activity_en.png   A de tbkit frente a A de GPAW, desarrollo y prueba
    fase3_alfa_q.png    / fase3_alpha_q_en.png    α(Q) del pentágono 1378 en los dos códigos
"""
# --- Módulos ---------------------------------------------------------------------------
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# --- Rutas y constantes ----------------------------------------------------------------------
AQUI = Path(__file__).resolve().parent.parent
L5 = AQUI.parent / "legion/helix480_raman"
KT = AQUI / "l5_hilo/kt"
ESC = AQUI / "l5_hilo/escala"
COULOMB, CAMPO = 14.3996, 0.005
Q_ZP = 0.10                     # amu^½·Å, amplitud de punto cero de un modo de ~1680 cm⁻¹
COLOR = {"amina_a031_h037": "#d1495b", "grafitico_g024": "#2a6fdb",
         "pentagono_q029_034_030": "#e09f3e"}
GRIS = "#6b6b6b"
DESARROLLO = [("amina_a031_h037", 1259), ("amina_a031_h037", 1388), ("grafitico_g024", 955),
              ("grafitico_g024", 1252), ("pentagono_q029_034_030", 1252)]
# Etiquetas que se pisan: desplazamiento propio (puntos).
DESPLAZA = {("grafitico_g024", 955): (-30, -12)}
PRUEBA = [("amina_a031_h037", 1143), ("grafitico_g024", 976), ("pentagono_q029_034_030", 1325),
          ("pentagono_q029_034_030", 1378)]


# --- α de GPAW en el plano desde los dipolos, y dα/dQ ------------------------------------------
def alfa_gpaw(d, g, campo=CAMPO):
    mx = [(d[f"{g}_x"][i] - d[f"{g}_0"][i]) / campo * COULOMB for i in (0, 1)]
    my = [(d[f"{g}_y"][i] - d[f"{g}_0"][i]) / campo * COULOMB for i in (0, 1)]
    return {"xx": mx[0], "yy": my[1], "xy": 0.5 * (mx[1] + my[0])}


def paso(dop, modo):
    modos = json.loads((L5 / dop / "modes.json").read_text())["modes"]
    return next(m for m in modos if m["mode"] == modo)["step_Q"]


def actividad(d):
    return d["xx"] ** 2 + d["yy"] ** 2 + 2 * d["xy"] ** 2


def gpaw_dq(dop, modo, archivo=None, k=1.0):
    d = json.loads((L5 / dop / (archivo or f"mode_{modo:04d}.json")).read_text())
    ap, am = alfa_gpaw(d, "p"), alfa_gpaw(d, "m")
    s = paso(dop, modo)
    return {c: (ap[c] - am[c]) / (2 * k * s) for c in ap}


def tbkit_dq(dop, modo):
    # La amina 1388 con kT 0.01 quedó en las pruebas de ese modo (l5_amina1388_pruebas.py).
    if (dop, modo) == ("amina_a031_h037", 1388):
        d = json.loads((AQUI / "l5_hilo/pruebas_amina_1388/amina_kt01.json").read_text())
        return d["amina_kt01_dalpha_dQ"]
    return json.loads((KT / f"{dop}_{modo:04d}_kt0.01.json").read_text())["dalpha_dQ"]


# --- Textos ---------------------------------------------------------------------------------
T = {"es": {"nombres": {"amina_a031_h037": "amina", "grafitico_g024": "N grafítico",
                        "pentagono_q029_034_030": "N en pentágono"},
            "ax": "A de GPAW (Å⁴/amu)", "ay": "A de tbkit (Å⁴/amu)",
            "dev": "desarrollo", "prueba": "prueba a ciegas", "f2": "factor 2",
            "titulo_a": "Actividad estática en el plano: tbkit frente a GPAW (kT 0.01 eV)",
            "nota_a": "A = xx² + yy² + 2·xy² de ∂α/∂Q. Pentágono 1378: el mismo modo con paso ±s "
                      "y ±2s (flecha); GPAW no es lineal en Q y su A no está bien definida. "
                      "Ningún modo de la prueba a ciegas es activo en GPAW.",
            "archivo_a": "fase3_actividad.png",
            "qx": "Q (amu^½·Å)", "qy": "α(Q) − α(0) (Å³)", "zp": "|Q| ≤ amplitud de punto cero",
            "titulo_q": "Pentágono 1378: α en el plano a lo largo del modo",
            "nota_q": "α(0): media de α(+s) y α(−s) de cada código. GPAW: LCAO dzp, PBE, sin espín; "
                      "tbkit: bordes abiertos, cargas. kT 0.01 eV en los dos.",
            "archivo_q": "fase3_alfa_q.png"},
     "en": {"nombres": {"amina_a031_h037": "amine", "grafitico_g024": "graphitic N",
                        "pentagono_q029_034_030": "N in pentagon"},
            "ax": "GPAW A (Å⁴/amu)", "ay": "tbkit A (Å⁴/amu)",
            "dev": "development", "prueba": "blind test", "f2": "factor 2",
            "titulo_a": "Static in-plane activity: tbkit vs GPAW (kT 0.01 eV)",
            "nota_a": "A = xx² + yy² + 2·xy² of ∂α/∂Q. Pentagon 1378: the same mode with steps ±s "
                      "and ±2s (arrow); GPAW is not linear in Q and its A is not well defined. "
                      "No blind-test mode is active in GPAW.",
            "archivo_a": "fase3_activity_en.png",
            "qx": "Q (amu^½·Å)", "qy": "α(Q) − α(0) (Å³)", "zp": "|Q| ≤ zero-point amplitude",
            "titulo_q": "Pentagon 1378: in-plane α along the mode",
            "nota_q": "α(0): mean of α(+s) and α(−s) for each code. GPAW: LCAO dzp, PBE, "
                      "spin-paired; tbkit: open boundaries, charges. kT 0.01 eV in both.",
            "archivo_q": "fase3_alpha_q_en.png"}}


# --- Figura 1: A de tbkit frente a A de GPAW --------------------------------------------------
def figura_actividad(t):
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    x = np.logspace(-1.5, 4.2, 50)
    ax.plot(x, x, color=GRIS, lw=1)
    ax.fill_between(x, x / 2, x * 2, color=GRIS, alpha=0.12, lw=0, label=t["f2"])
    for conjunto, marca, lleno in ((DESARROLLO, "o", True), (PRUEBA, "D", False)):
        for dop, modo in conjunto:
            ag, at = actividad(gpaw_dq(dop, modo)), actividad(tbkit_dq(dop, modo))
            c = COLOR[dop]
            ax.scatter(ag, at, s=64, marker=marca, facecolor=c if lleno else "white",
                       edgecolor=c, lw=1.8, zorder=3)
            ax.annotate(str(modo), (ag, at), textcoords="offset points",
                        xytext=DESPLAZA.get((dop, modo), (7, 4)), fontsize=8.5, color="#333333")
    # Pentágono 1378 con ±2s: GPAW (escala2) y tbkit (escala 2), unido al punto de ±s.
    dop = "pentagono_q029_034_030"
    a1 = (actividad(gpaw_dq(dop, 1378)), actividad(tbkit_dq(dop, 1378)))
    t2 = json.loads((ESC / f"{dop}_1378_escala2.json").read_text())["dalpha_dQ"]
    a2 = (actividad(gpaw_dq(dop, 1378, "mode_1378_escala2.json", 2.0)), actividad(t2))
    ax.annotate("", xy=a2, xytext=a1, arrowprops=dict(arrowstyle="->", color=COLOR[dop], lw=1.2))
    ax.scatter(*a2, s=64, marker="D", facecolor="white", edgecolor=COLOR[dop], lw=1.8,
               linestyle="--", zorder=3)
    ax.annotate("1378 (±2s)", a2, textcoords="offset points", xytext=(-40, 10), fontsize=8.5,
                color="#333333")
    # Leyenda: dopantes por color, conjuntos por marca.
    for dop, c in COLOR.items():
        ax.scatter([], [], s=50, color=c, label=t["nombres"][dop])
    ax.scatter([], [], s=50, marker="o", facecolor=GRIS, edgecolor=GRIS, label=t["dev"])
    ax.scatter([], [], s=50, marker="D", facecolor="white", edgecolor=GRIS, lw=1.5,
               label=t["prueba"])
    ax.set(xscale="log", yscale="log", xlim=(0.05, 2e4), ylim=(0.05, 2e4),
           xlabel=t["ax"], ylabel=t["ay"], title=t["titulo_a"])
    ax.grid(color="#e6e6e6", lw=0.6)
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    fig.text(0.02, 0.01, t["nota_a"], fontsize=7.5, color="#444444", wrap=True)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(AQUI / "figuras" / t["archivo_a"], dpi=200)
    plt.close(fig)


# --- Figura 2: α(Q) del pentágono 1378 en los dos códigos -------------------------------------
def figura_alfa_q(t):
    dop = "pentagono_q029_034_030"
    s = paso(dop, 1378)
    base = json.loads((L5 / dop / "mode_1378.json").read_text())
    esc2 = json.loads((L5 / dop / "mode_1378_escala2.json").read_text())
    g = {-2: alfa_gpaw(esc2, "m"), -1: alfa_gpaw(base, "m"), 1: alfa_gpaw(base, "p"),
         2: alfa_gpaw(esc2, "p")}
    tk = json.loads((KT / f"{dop}_1378_kt0.01.json").read_text())
    t2 = json.loads((ESC / f"{dop}_1378_escala2.json").read_text())
    t5 = json.loads((ESC / f"{dop}_1378_escala0.5.json").read_text())
    tb = {-2: t2["m"], -1: tk["m"], -0.5: t5["m"], 0.5: t5["p"], 1: tk["p"], 2: t2["p"]}
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
    for ax, comp in zip(axs, ("xx", "yy")):
        ax.axvspan(-Q_ZP, Q_ZP, color=GRIS, alpha=0.12, lw=0, label=t["zp"])
        for datos, color, marca, nombre in ((g, COLOR[dop], "D", "GPAW"),
                                            (tb, GRIS, "o", "tbkit")):
            k = sorted(datos)
            cero = 0.5 * (datos[1][comp] + datos[-1][comp])
            ax.plot([q * s for q in k], [datos[q][comp] - cero for q in k], color=color,
                    marker=marca, lw=2, ms=7, label=nombre)
        ax.axhline(0, color="#cccccc", lw=0.8)
        ax.set(xlabel=t["qx"], title=f"α{comp}")
        ax.grid(color="#eeeeee", lw=0.6)
    axs[0].set_ylabel(t["qy"])
    axs[0].legend(loc="upper left", fontsize=9, frameon=False)
    fig.suptitle(t["titulo_q"])
    fig.text(0.02, 0.01, t["nota_q"], fontsize=7.5, color="#444444")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(AQUI / "figuras" / t["archivo_q"], dpi=200)
    plt.close(fig)


# --- Programa ---------------------------------------------------------------------------------
if __name__ == "__main__":
    for idioma in ("es", "en"):
        figura_actividad(T[idioma])
        figura_alfa_q(T[idioma])
    print("figuras de la fase 3 escritas en", AQUI / "figuras")

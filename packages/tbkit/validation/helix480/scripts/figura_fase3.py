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
            "nota_a": "A = xx² + yy² + 2·xy² de ∂α/∂Q, paso ±s. Estrella: pentágono 1378 con GPAW "
                      "con espín (estado fundamental; linealidad sin comprobar, A como cota);\ntbkit sin "
                      "espín. Ningún modo de la prueba a ciegas es activo en GPAW.",
            "espin": "1378, GPAW con espín",
            "archivo_a": "fase3_actividad.png",
            "qx": "Q (amu^½·Å)", "qy": "α(Q) − α(0) (Å³)", "zp": "|Q| ≤ amplitud de punto cero",
            "titulo_q": "Pentágono 1378: α en el plano a lo largo del modo",
            "nota_q": "α(0): media de α(+s) y α(−s) de cada código. GPAW: LCAO dzp, PBE, sin espín; "
                      "el +2s (hueco) falla la comprobación de Maxwell (−68 Å³) y no es válido.\n"
                      "tbkit: bordes abiertos, cargas. kT 0.01 eV en los dos.",
            "invalido": "GPAW +2s, no válido",
            "archivo_q": "fase3_alfa_q.png"},
     "en": {"nombres": {"amina_a031_h037": "amine", "grafitico_g024": "graphitic N",
                        "pentagono_q029_034_030": "N in pentagon"},
            "ax": "GPAW A (Å⁴/amu)", "ay": "tbkit A (Å⁴/amu)",
            "dev": "development", "prueba": "blind test", "f2": "factor 2",
            "titulo_a": "Static in-plane activity: tbkit vs GPAW (kT 0.01 eV)",
            "nota_a": "A = xx² + yy² + 2·xy² of ∂α/∂Q, step ±s. Star: pentagon 1378 with "
                      "spin-polarised GPAW (ground state; linearity unchecked, A as a bound);\ntbkit "
                      "spin-paired. No blind-test mode is active in GPAW.",
            "espin": "1378, spin-polarised GPAW",
            "archivo_a": "fase3_activity_en.png",
            "qx": "Q (amu^½·Å)", "qy": "α(Q) − α(0) (Å³)", "zp": "|Q| ≤ zero-point amplitude",
            "titulo_q": "Pentagon 1378: in-plane α along the mode",
            "nota_q": "α(0): mean of α(+s) and α(−s) for each code. GPAW: LCAO dzp, PBE, "
                      "spin-paired; +2s (hollow) fails the Maxwell check (−68 Å³) and is invalid.\n"
                      "tbkit: open boundaries, charges. kT 0.01 eV in both.",
            "invalido": "GPAW +2s, invalid",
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
    # Pentágono 1378 con GPAW con espín (±s): estrella, unida con una flecha al punto sin espín.
    dop = "pentagono_q029_034_030"
    a1 = (actividad(gpaw_dq(dop, 1378)), actividad(tbkit_dq(dop, 1378)))
    d = json.loads((L5 / dop / "mode_1378_espin.json").read_text())
    d = {k: v["dipolo"] for k, v in d.items() if isinstance(v, dict) and "dipolo" in v}
    ap, am = alfa_gpaw(d, "p"), alfa_gpaw(d, "m")
    s = paso(dop, 1378)
    a2 = (actividad({c: (ap[c] - am[c]) / (2 * s) for c in ap}), a1[1])
    ax.annotate("", xy=a2, xytext=a1, arrowprops=dict(arrowstyle="->", color=COLOR[dop], lw=1.2))
    ax.scatter(*a2, s=140, marker="*", facecolor="white", edgecolor=COLOR[dop], lw=1.5, zorder=3)
    ax.annotate(t["espin"], a2, textcoords="offset points", xytext=(-20, 10), fontsize=8.5,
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
            cero = 0.5 * (datos[1][comp] + datos[-1][comp])
            # El +2s de GPAW no pasa la comprobación de Maxwell: fuera de la línea, hueco.
            k = [q for q in sorted(datos) if not (datos is g and q == 2)]
            ax.plot([q * s for q in k], [datos[q][comp] - cero for q in k], color=color,
                    marker=marca, lw=2, ms=7, label=nombre)
        ax.scatter(2 * s, g[2][comp] - 0.5 * (g[1][comp] + g[-1][comp]), s=50, marker="D",
                   facecolor="white", edgecolor=COLOR[dop], lw=1.5, zorder=3,
                   label=t["invalido"])
        ax.axhline(0, color="#cccccc", lw=0.8)
        ax.set(xlabel=t["qx"], title=f"α{comp}")
        ax.grid(color="#eeeeee", lw=0.6)
    axs[0].set_ylabel(t["qy"])
    axs[0].legend(loc="upper left", fontsize=9, frameon=False)
    fig.suptitle(t["titulo_q"])
    fig.text(0.02, 0.01, t["nota_q"], fontsize=7.5, color="#444444")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(AQUI / "figuras" / t["archivo_q"], dpi=200)
    plt.close(fig)


# --- Programa ---------------------------------------------------------------------------------
if __name__ == "__main__":
    for idioma in ("es", "en"):
        figura_actividad(T[idioma])
        figura_alfa_q(T[idioma])
    print("figuras de la fase 3 escritas en", AQUI / "figuras")

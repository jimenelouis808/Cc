"""Comparativa de los cuatro dopantes de la hélice de 480: Raman resonante e IR de tbkit
(xu_chn+SCC) frente a la pristine, en figuras (español e inglés), espectros exportados y un
resumen.

Uso, desde packages/tbkit:
    python out/helix480/dopados/comparativa.py
Escribe en out/helix480/dopados/comparativa/:
    comparativa.png / comparison_en.png     figura (español / inglés)
    spectra_broadened.csv                  curvas ensanchadas, una columna por espectro
    spectra_lines.csv                      líneas sin ensanchar (frecuencia, intensidad)
    lineas.npz                             caché de las líneas (evita recalcular α)
    comparativa.json                       totales, gaps y bandas propias

El Raman de cada dopante cubre sus modos elegidos (locales ∪ parecidos a los fuertes de la
pristine) y la pristine sus modos fuertes, como en espectros.py; todos en la misma escala
por láser (el máximo de la pristine = 1). Frecuencias de xu_chn sin escalar.
"""
# --- Módulos ---------------------------------------------------------------------------
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import espectros as E                       # noqa: E402
from tbkit.infrared import mode_intensities  # noqa: E402

# --- Dopantes, orden, nombres y colores fijos ----------------------------------------------
DOPANTES = ["grafitico_g024", "amina_a031_h037", "piridinico_p037_038",
            "pentagono_q029_034_030"]
NOMBRES = {"es": {"pristine": "pristine", "grafitico_g024": "N grafítico",
                  "amina_a031_h037": "amina", "piridinico_p037_038": "piridínico (4 N)†",
                  "pentagono_q029_034_030": "N en pentágono"},
           "en": {"pristine": "pristine", "grafitico_g024": "graphitic N",
                  "amina_a031_h037": "amine", "piridinico_p037_038": "pyridinic (4 N)†",
                  "pentagono_q029_034_030": "N in pentagon"}}
CLAVE = {"pristine": "pristine", "grafitico_g024": "graphitic_N_g024",
         "amina_a031_h037": "amine_a031_h037", "piridinico_p037_038": "pyridinic_p037_038",
         "pentagono_q029_034_030": "pentagon_N_q029_034_030"}
COLORES = {"pristine": "#555555", "grafitico_g024": "#2a6fdb", "amina_a031_h037": "#d1495b",
           "piridinico_p037_038": "#00916e", "pentagono_q029_034_030": "#e09f3e"}
TEXTOS = {
    "es": {"raman": "Raman resonante, {:.2f} eV", "ir": "IR (cargas de Born por campo)",
           "xr": "desplazamiento Raman (cm⁻¹)", "xi": "número de onda (cm⁻¹)",
           "titulo": "Hélice armchair de 480 átomos, xu_chn+SCC: dopantes frente a la pristine "
                     "(frecuencias sin escalar; cada panel en la escala de la pristine)",
           "archivo": "comparativa.png"},
    "en": {"raman": "Resonant Raman, {:.2f} eV", "ir": "IR (Born charges from finite field)",
           "xr": "Raman shift (cm⁻¹)", "xi": "wavenumber (cm⁻¹)",
           "titulo": "480-atom armchair helix, tight binding xu_chn+SCC: N dopants vs pristine "
                     "(unscaled frequencies; each panel on the pristine's scale)",
           "archivo": "comparison_en.png"}}
OUT = Path("out/helix480/dopados/comparativa")
# Factor de frecuencias experimento/modelo de la G del grafeno (calibracion_G): solo para el eje
# superior de las figuras; las curvas y los CSV quedan en frecuencias del modelo.
CALIBRACION = Path("out/helix480/calibracion_G/calibracion_G.json")
ESCALA_G = (json.loads(CALIBRACION.read_text())["factor_experimento_sobre_tbkit"]
            if CALIBRACION.exists() else None)
# Estructura cuya geometría de xu_chn no es fiable (PBE reabre la divacancia): línea discontinua
# y nota al pie en todas las figuras.
DUDOSA = "piridinico_p037_038"
NOTA = {"es": "† Piridínico: xu_chn colapsa la divacancia 4N (N–N 1.97 Å; PBE en un fragmento "
              "la reabre a 2.64 Å). Sus espectros son un límite del modelo, no una predicción.",
        "en": "† Pyridinic: xu_chn collapses the 4N divacancy (N–N 1.97 Å; PBE on a fragment "
              "reopens it to 2.64 Å). Its spectra are a limitation of the model, not a prediction."}
EJE_G = {"es": "escalado a la G del grafeno (×{:.3f}) (cm⁻¹)",
         "en": "scaled to graphene G (×{:.3f}) (cm⁻¹)"}
GAPS = Path("out/helix480/dopados/electronica/resumen.json")
FWHM_RAMAN, FWHM_IR = 12, 10        # cm⁻¹, ancho de las lorentzianas
MALLA_RAMAN = np.arange(900.0, 1900.01, 1.0)
MALLA_IR = np.arange(50.0, 3500.01, 1.0)


# --- Líneas: Raman por láser e IR, de las cachés (una vez; luego de lineas.npz) -----------------
def lineas():
    cache = OUT / "lineas.npz"
    if cache.exists():
        z = np.load(cache)
        return {n: {"raman": [(z[f"{n}_rf"], z[f"{n}_ra{i}"])
                              for i in range(len(E.hs.LASERS_EV))],
                    "ir": (z[f"{n}_if"], z[f"{n}_ia"])} for n in ["pristine"] + DOPANTES}
    _, _, act_p, fr_p = E.fuertes_pristine()
    pv = E.hs.vibrations("pristine")
    pk = np.flatnonzero(pv.frequencies > E.IR_MIN_CM1)
    ir_p, _ = mode_intensities(E.hs.born("pristine"), pv.modes[pk])
    data = {"pristine": {"raman": [(fr_p, act_p[i]) for i in range(len(E.hs.LASERS_EV))],
                         "ir": (pv.frequencies[pk], ir_p)}}
    for name in DOPANTES:
        vib = E.vibraciones(name)
        res = E.raman(name)          # tensores en caché; recalcula solo α de equilibrio
        keep = np.flatnonzero(vib.frequencies > E.IR_MIN_CM1)
        ir, _ = mode_intensities(E.born(name), vib.modes[keep])
        data[name] = {"raman": [(res.frequencies, res.activities[i])
                                for i in range(len(E.hs.LASERS_EV))],
                      "ir": (vib.frequencies[keep], ir)}
    # Guardar las líneas: la próxima vez no hace falta ningún cálculo.
    OUT.mkdir(parents=True, exist_ok=True)
    arr = {}
    for n, d in data.items():
        arr[f"{n}_rf"] = np.asarray(d["raman"][0][0])
        for i, (_, a) in enumerate(d["raman"]):
            arr[f"{n}_ra{i}"] = np.asarray(a)
        arr[f"{n}_if"], arr[f"{n}_ia"] = map(np.asarray, d["ir"])
    np.savez(cache, **arr)
    return data


def lorentz(malla, freqs, pesos, fwhm):
    # Suma de lorentzianas normalizadas (área = peso de la línea).
    h = fwhm / 2
    return ((h / np.pi) / ((malla[:, None] - freqs[None, :]) ** 2 + h ** 2)) @ pesos


# --- Figura: Raman en los tres láseres y el IR, curvas apiladas ------------------------------
def figura(data, idioma):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = TEXTOS[idioma]
    filas = ["pristine"] + DOPANTES
    fig, axs = plt.subplots(1, 4, figsize=(15, 6.5),
                            gridspec_kw={"width_ratios": [1, 1, 1, 1.25]})
    # Un panel por láser: misma escala para todos (máximo de la pristine = 1).
    for i, laser in enumerate(E.hs.LASERS_EV):
        ax = axs[i]
        escala = lorentz(MALLA_RAMAN, *data["pristine"]["raman"][i], FWHM_RAMAN).max()
        for j, n in enumerate(filas):
            y = lorentz(MALLA_RAMAN, *data[n]["raman"][i], FWHM_RAMAN)
            off = 1.3 * (len(filas) - 1 - j)
            ax.plot(MALLA_RAMAN, y / escala + off, color=COLORES[n], lw=1.2,
                    ls="--" if n == DUDOSA else "-")
            if i == 0:
                ax.text(905, off + 0.75, NOMBRES[idioma][n], color=COLORES[n], fontsize=9)
        ax.set_xlim(900, 1900)
        ax.set_yticks([])
        ax.set_title(t["raman"].format(laser), fontsize=10)
        ax.set_xlabel(t["xr"])
        # Eje superior: las mismas frecuencias escaladas con la G del grafeno.
        if ESCALA_G:
            top = ax.secondary_xaxis("top", functions=(lambda x: x * ESCALA_G,
                                                       lambda x: x / ESCALA_G))
            top.set_xlabel(EJE_G[idioma].format(ESCALA_G), fontsize=8)
    # IR: cada curva con la escala de la pristine (máximo = 1), hasta los N–H.
    ax = axs[3]
    malla = MALLA_IR[MALLA_IR >= 900]
    escala = lorentz(malla, *data["pristine"]["ir"], FWHM_IR).max()
    for j, n in enumerate(filas):
        y = lorentz(malla, *data[n]["ir"], FWHM_IR)
        ax.plot(malla, y / escala + 2.2 * (len(filas) - 1 - j), color=COLORES[n], lw=1.2,
                ls="--" if n == DUDOSA else "-")
    ax.set_xlim(900, 3450)
    ax.set_yticks([])
    ax.set_title(t["ir"], fontsize=10)
    ax.set_xlabel(t["xi"])
    if ESCALA_G:
        top = ax.secondary_xaxis("top", functions=(lambda x: x * ESCALA_G,
                                                   lambda x: x / ESCALA_G))
        top.set_xlabel(EJE_G[idioma].format(ESCALA_G), fontsize=8)
    for ax in axs:
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.suptitle(t["titulo"], fontsize=11)
    # Nota al pie del piridínico.
    fig.text(0.01, 0.005, NOTA[idioma], fontsize=8, color="#444444")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / t["archivo"], dpi=200)
    plt.close(fig)


# --- Exportar: curvas ensanchadas y líneas, en CSV (para Origin, Excel, gnuplot...) ------------
def exportar(data):
    lasers = [f"{x:.2f}eV" for x in E.hs.LASERS_EV]
    filas = ["pristine"] + DOPANTES
    # Curvas: una columna por estructura y espectro, sin normalizar (unidades de tbkit).
    cab = ["wavenumber_cm-1"]
    cols = []
    for n in filas:
        for i, L in enumerate(lasers):
            cab.append(f"{CLAVE[n]}_raman_{L}")
            y = lorentz(MALLA_IR, *data[n]["raman"][i], FWHM_RAMAN)
            cols.append(np.where((MALLA_IR >= 900) & (MALLA_IR <= 1900), y, np.nan))
        cab.append(f"{CLAVE[n]}_IR_km_mol_per_cm-1")
        cols.append(lorentz(MALLA_IR, *data[n]["ir"], FWHM_IR))
    with open(OUT / "spectra_broadened.csv", "w", newline="") as fh:
        fh.write(f"# 480-atom armchair helix, tbkit xu_chn+SCC (k 2, kT 0.05 eV); resonant "
                 f"Raman eta 0.1 eV, Lorentzian FWHM {FWHM_RAMAN} cm-1 (Raman, 900-1900 only: "
                 f"selected modes) and {FWHM_IR} cm-1 (IR, km/mol per cm-1); frequencies "
                 "unscaled; Raman activities in tbkit units (A^4/amu), comparable between "
                 "structures at the same laser\n")
        w = csv.writer(fh)
        w.writerow(cab)
        for k, x in enumerate(MALLA_IR):
            w.writerow([f"{x:.1f}"] + ["" if np.isnan(c[k]) else f"{c[k]:.6g}" for c in cols])
    # Líneas sin ensanchar: estructura, tipo, láser, frecuencia, intensidad.
    with open(OUT / "spectra_lines.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["structure", "spectrum", "laser_eV", "frequency_cm-1", "intensity"])
        for n in filas:
            for i, L in enumerate(E.hs.LASERS_EV):
                for f, a in zip(*data[n]["raman"][i]):
                    w.writerow([CLAVE[n], "raman_activity_A4_per_amu", f"{L:.2f}",
                                f"{f:.2f}", f"{a:.6g}"])
            for f, a in zip(*data[n]["ir"]):
                w.writerow([CLAVE[n], "IR_km_per_mol", "", f"{f:.2f}", f"{a:.6g}"])


# --- Resumen numérico: totales, gaps y bandas propias de cada dopante -------------------------
def resumen():
    gaps = {k: v["gap_eV"] for k, v in json.loads(GAPS.read_text()).items()
            if isinstance(v, dict) and "gap_eV" in v} if GAPS.exists() else {}
    filas = {}
    for name in DOPANTES:
        d = json.loads((E.carpeta(name) / "espectros.json").read_text())
        fila = {"etiqueta": NOMBRES["es"][name],
                "ir_total_relativo": d["ir_total_km_mol"] / d["ir_total_pristine_km_mol"]}
        for laser in E.hs.LASERS_EV:
            r = d[f"raman_{laser}"]
            fila[f"raman_total_relativo_{laser}"] = r["total"] / r["total_pristine"]
            # Bandas propias: picos del dopado sin pico de la pristine a menos de 5 cm⁻¹.
            fila[f"raman_bandas_propias_{laser}"] = [
                p for p in r["picos"] if all(abs(p[0] - q[0]) > 5 for q in r["picos_pristine"])]
        fila["ir_bandas_propias"] = [
            p for p in d["ir_picos"] if all(abs(p[0] - q[0]) > 8 for q in d["ir_picos_pristine"])]
        filas[name] = fila
    out = {"modelo": "xu_chn+SCC, k 2, láseres " + ", ".join(f"{x:g}" for x in E.hs.LASERS_EV)
           + " eV, η 0.1 eV", "gaps": gaps, "dopantes": filas}
    (OUT / "comparativa.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


# --- Programa -------------------------------------------------------------------------------
if __name__ == "__main__":
    data = lineas()
    for idioma in ("es", "en"):
        figura(data, idioma)
    exportar(data)
    resumen()
    print("listo:", sorted(p.name for p in OUT.iterdir()))

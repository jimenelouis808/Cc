"""Figura del barrido con una sola puerta: gap de la cinta infinita y niveles de la finita.

    uv run --with matplotlib python majorana_zgnr/dft/contacto/figura_barrido.py SALIDA.png ARCHIVO.json...

Una columna por archivo. Arriba, el gap y la fase del tramo con puerta; abajo, los niveles más
bajos de la cinta de dos tramos (un punto por sorteo de desorden).
"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TINTA, GRIS, REJILLA = "#191919", "#666666", "#e6e6e6"
AZUL, NARANJA = "#257de0", "#f47230"
plt.rcParams.update({"font.size": 10, "text.color": TINTA, "axes.labelcolor": GRIS,
                     "xtick.color": GRIS, "ytick.color": GRIS, "axes.edgecolor": REJILLA})

archivos = [json.load(open(a)) for a in sys.argv[2:]]
fig, ejes = plt.subplots(2, len(archivos), figsize=(5.2 * len(archivos), 6.4), sharex=True,
                         sharey="row", squeeze=False, height_ratios=[1, 1.5])
for (arriba, abajo), r in zip(ejes.T, archivos, strict=True):
    d = np.array([f["d"] for f in r["filas"]])
    gap = np.array([f["gap"] for f in r["filas"]])
    menos = np.array([f["fase"] for f in r["filas"]]) < 0
    a, b = d[menos].min() - 5, d[menos].max() + 5
    # --- Arriba: el gap y el tramo donde la fase es la opuesta ---
    for eje in (arriba, abajo):
        eje.axvspan(a, b, color="#f1f1f1", lw=0)
        eje.axvline(r["contacto"], color=GRIS, lw=1, ls=(0, (3, 3)))
        eje.grid(axis="y", color=REJILLA, lw=0.8)
        eje.set_axisbelow(True)
        eje.spines[["top", "right", "left"]].set_visible(False)
    arriba.plot(d, gap, color=TINTA, lw=2)
    arriba.text((a + b) / 2, 0.44, "fase −1", ha="center", color=GRIS)
    arriba.text(r["contacto"] + 4, 0.44, "sin puerta", color=GRIS)
    arriba.set_ylim(0, 0.48)
    arriba.set_title(f"{r['metal']}, desorden ±{r['desorden']:g} meV", loc="left", fontsize=11)
    # --- Abajo: los niveles; el segundo es el que baja a cero cuando hay frontera ---
    E = np.array([[s["E"] for s in f["sorteos"]] for f in r["filas"]])
    x = np.broadcast_to(d[:, None, None], E.shape)
    otros = np.ones(E.shape, bool)
    otros[..., :2] = False
    abajo.scatter(x[otros], E[otros], s=8, color="#bdbdbd", lw=0, label="niveles 3 a 6")
    abajo.scatter(x[..., 0], E[..., 0], s=18, color=AZUL, lw=0, label="nivel 1")
    abajo.scatter(x[..., 1], E[..., 1], s=18, color=NARANJA, lw=0, label="nivel 2")
    abajo.set_ylim(-0.012, 0.42)
    abajo.set_xlabel("nivel del tramo con puerta (meV bajo el tope de la banda)")
ejes[0, 0].set_ylabel("gap de la cinta infinita (Δ)")
ejes[1, 0].set_ylabel("niveles de la cinta de 221 nm (Δ)")
fig.legend(*ejes[1, 0].get_legend_handles_labels(), frameon=False, loc="upper center", ncols=3,
           labelcolor=TINTA)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(sys.argv[1], dpi=170, facecolor="white")
